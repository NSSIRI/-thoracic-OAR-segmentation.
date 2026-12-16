"""Kaggle cell - phase 8, forgetting on the diagnostic MRI (D115) of the SegResNet adapted to MR-Linac images.

Question : after fine-tuning on MR-Linac images (phase 8), how much does the model lose on the diagnostic MRI it was
first trained on ?
Protocol, fixed on 26/11/2026 before any result :
  models     fold j = 0..4 : "adapted"  = ft_ls_s42_fold<j>/best.pt (final weights of phase 8, output of the private
             notebook kaggle_account/mrlinac-ft-ft5, mounted as kernel source) ; "start" = opt_ls_s42_fold<j>__best.pt of
             phase 6 (datasets kaggle_account/seg6-weights-base-opt[-b,-c]), the checkpoint that fold j was fine-tuned from ;
  patients   the 23 D115 patients of internal validation fold j (KFold(5, shuffle, seed 42) on the 115 sorted patients,
             as in phase 6) : never in the training set of the start model j, never seen by the fine-tuning (MR-Linac
             cases only) ; they did serve to select the start checkpoint (best.pt = best validation DSC) ;
  evaluation phase3_ablation/eval_ablation.py BYTE-IDENTICAL to the one that produced the phase-6 D115 metrics
             (native grid of the label ; grid 1.5 x 1.5 x 3 mm, sliding window 128 x 128 x 64, overlap 0.5, Gaussian
             weighting), run on the same data6/ tree (D187 images + 6-OAR labels, built as in train_opt_kaggle.py),
             same torch 2.10.0 (cu128) / MONAI 1.5.2 ; both models of every fold in the same session ;
  version    the best_val_dsc of the status.json of each adapted model must equal the value of the local copy of the
             phase-8 output (EXPECTED_FT_BEST_VAL_DSC, section TO ADJUST) : checked at step 1b, before installation
             and evaluation ; analyse_oubli.py also checks status.json and the sha256 of the start checkpoints ;
  control    the start model re-evaluated here ("start_reeval") must reproduce the phase-6 metrics (|diff| < 1e-6,
             checked locally by analyse_oubli.py ; rule if it fails : README_OUBLI.md).
Only change to the evaluation bookkeeping : the run_meta.json of each adapted model is staged with
val_patients = the D115 validation patients of fold j (the MR-Linac list is kept under mrlinac_val_patients), so that
eval_ablation.py accepts it ; its architecture fields are unchanged (strict loading, parameter count checked).
Outputs (/kaggle/working) : metrics_long_oubli.csv (model, fold, patient_id, organ, space, metrics), run_info.json,
oubli_eval/ (metrics_long.csv, runs_summary.csv, splits.json, env.json, predictions.zip), runs_oubli/*/run_meta.json.
The cell is filled by phase8_mrlinac/oubli_d115/launch_oubli.py (section TO ADJUST). No secret is read or needed.
"""

import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# =====================================================================
# TO ADJUST (filled by launch_oubli.py)
# =====================================================================
REPO_COMMIT = "e3f1ee7"
WORK_DIR = Path("/kaggle/working")
INPUT_ROOT = Path("/kaggle/input")
KAGGLE_INPUT_DATASET = "/kaggle/input/datasets/abdelhalimnssiri/mrgrt-oar-thorax-clean-v2"
LABELS_6OAR = "/kaggle/input/datasets/kaggle_account/mrgrt-6oar-labels-d115"
IMAGE_NAME = "image.nii"           # D187 images as mounted by Kaggle (decompressed) ; image.nii.gz in the local test
INSTALL = True
REQUIRE_GPU = True
DEVICE = "auto"                    # P2_DEVICE of eval_ablation.py
MONAI_VERSION = "1.5.2"
TORCH_VERSION = "2.10.0"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
BASE_TAG = "opt_ls_s42"
FT_TAG = "ft_ls_s42"
N_PARAMS = 18_796_167
ORGANS6 = "poumon_g,poumon_d,coeur,oesophage,moelle,aorte"
N_PATIENTS = 115
FOLDS = [0, 1, 2, 3, 4]
MAX_PATIENTS = None                # None = the 23 patients of each fold
# best_val_dsc of status.json of each adapted model (version guard of the mrlinac-ft-ft5 output) : written by
# launch_oubli.py from the local copies results/phase8_mrlinac/mrlinac-ft-ft5/runs/ft_ls_s42_fold<j>/status.json ;
# None = not filled : the notebook stops before any evaluation
EXPECTED_FT_BEST_VAL_DSC = None
# =====================================================================

REPO_DIR = WORK_DIR / "mrgrt-seg"
EVAL = WORK_DIR / "eval_ablation.py"
STAGE = WORK_DIR / "runs_oubli"
OUT = WORK_DIR / "oubli_eval"
MODEL_OF_VARIANT = {"segresnet_6oar_opt_ls": "start_reeval", "segresnet_6oar_ft_ls": "adapted"}
T0 = time.time()


def link(src: Path, dst: Path):
    """Symbolic link (Kaggle) ; hard link, then copy, where symbolic links are not allowed (local test, Windows)."""
    if dst.exists() or dst.is_symlink():
        return
    try:
        dst.symlink_to(src)
    except OSError:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def one(paths, what):
    paths = sorted(set(paths))
    if len(paths) != 1:
        raise RuntimeError(f"{what} : {len(paths)} files instead of 1 : {[str(p) for p in paths]}")
    return paths[0]


def find_start(j: int, root: Path):
    """Phase-6 start checkpoint of fold j (same file and same checks as phase8_mrlinac/ft_mrlinac_kaggle.py)."""
    ck = one(root.rglob(f"{BASE_TAG}_fold{j}__best.pt"), f"start model of fold {j}")
    mp = one(root.rglob(f"{BASE_TAG}_fold{j}__run_meta.json"), f"run_meta of the start of fold {j}")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    if meta["model"] != "segresnet" or meta["n_params"] != N_PARAMS or int(meta["fold"]) != j \
            or (meta.get("arm") or {}).get("name") != "ls" or int(meta.get("split_seed", -1)) != 42 \
            or meta.get("tag") != BASE_TAG or len(meta.get("val_patients") or []) != N_PATIENTS // 5:
        raise RuntimeError(f"unexpected start model of fold {j} : {mp}")
    return ck, meta


def check_version(j: int, st: dict, expected=None):
    """Version guard : the mounted output of mrlinac-ft-ft5 must be the one analysed in phase 8 (best_val_dsc of the
    status.json of fold j equal to the local copy, written in the TO ADJUST section). Raises before any evaluation."""
    expected = EXPECTED_FT_BEST_VAL_DSC if expected is None else expected
    if not expected or j not in expected:
        raise RuntimeError(f"adapted model of fold {j} : expected best_val_dsc missing from the cell (version guard)")
    got = float(st.get("best_val_dsc", float("nan")))
    if got != float(expected[j]):
        raise RuntimeError(f"adapted model of fold {j} : version of the mrlinac-ft-ft5 output different from phase 8 "
                           f"(best_val_dsc {got!r} instead of {float(expected[j])!r})")


def find_adapted(j: int, root: Path, start_meta: dict, load_checkpoint=True, expected=None):
    """Adapted model of fold j (output of mrlinac-ft-ft5) : final weights, fine-tuned from the start model of fold j,
    same version as the phase-8 output (check_version)."""
    ck = one((p for p in root.rglob("best.pt") if p.parent.name == f"{FT_TAG}_fold{j}"), f"adapted model of fold {j}")
    meta = json.loads((ck.parent / "run_meta.json").read_text(encoding="utf-8"))
    st = json.loads((ck.parent / "status.json").read_text(encoding="utf-8"))
    mr = meta.get("val_patients") or []
    if meta["model"] != "segresnet" or meta["n_params"] != N_PARAMS or int(meta["fold"]) != j \
            or meta.get("tag") != FT_TAG or Path(meta.get("init_checkpoint", "")).name != f"{BASE_TAG}_fold{j}__best.pt":
        raise RuntimeError(f"unexpected adapted model of fold {j} (model, parameters, fold or starting point) : {ck}")
    for k in ("features", "segresnet_kwargs", "in_channels", "out_channels", "spacing", "patch_size"):
        if meta.get(k) != start_meta.get(k):
            raise RuntimeError(f"adapted model of fold {j} : {k} different from the start model")
    if st.get("status") != "complete" or not (int(st["best_epoch"]) == int(st["last_epoch"]) == int(st["epochs"])):
        raise RuntimeError(f"adapted model of fold {j} : best.pt is not the final model ({st})")
    check_version(j, st, expected)
    if not mr or not all(c.startswith("1THB") for c in mr) or set(mr) & set(start_meta["val_patients"]):
        raise RuntimeError(f"adapted model of fold {j} : unexpected held-out cases {mr}")
    if load_checkpoint:
        import torch
        ep = torch.load(ck, map_location="cpu", weights_only=False).get("epoch")
        if int(ep) != int(st["best_epoch"]):
            raise RuntimeError(f"adapted model of fold {j} : checkpoint epoch {ep} != {st['best_epoch']}")
    return ck, meta, st


def stage(j: int, root: Path, stage_dir: Path, load_checkpoint=True, expected=None) -> dict:
    """runs_oubli/<tag>_fold<j>/{best.pt, run_meta.json} for the two models of fold j, read by eval_ablation.py."""
    ck0, m0 = find_start(j, root)
    ck1, m1, st1 = find_adapted(j, root, m0, load_checkpoint, expected)
    d0, d1 = stage_dir / f"{BASE_TAG}_fold{j}", stage_dir / f"{FT_TAG}_fold{j}"
    for d in (d0, d1):
        d.mkdir(parents=True, exist_ok=True)
    link(ck0, d0 / "best.pt")
    (d0 / "run_meta.json").write_text(json.dumps(m0, indent=2), encoding="utf-8")          # unchanged
    m1s = {**m1, "val_patients": list(m0["val_patients"]), "mrlinac_val_patients": m1["val_patients"],
           "oubli_note": "val_patients = patients D115 du pli interne j (evaluation de l'oubli) ; "
                         "mrlinac_val_patients = cas MR-Linac tenus a l'ecart pendant le reglage fin"}
    link(ck1, d1 / "best.pt")
    (d1 / "run_meta.json").write_text(json.dumps(m1s, indent=2), encoding="utf-8")
    return {"fold": j, "start_ckpt": str(ck0), "adapted_ckpt": str(ck1), "d115_val": list(m0["val_patients"]),
            "mrlinac_held_out": m1["val_patients"], "adapted_status": st1,
            "start_variant": Path(m0["config"]).stem, "adapted_variant": Path(m1["config"]).stem}


def build_data6(d187: Path, labels: Path, repo: Path, image_name: str) -> int:
    """data6/PATIENT_sXXXX/{image, label.nii.gz} : same tree as phase6_segresnet_opt/train_opt_kaggle.py (step 3)."""
    import nibabel as nib
    import numpy as np
    n187 = sum(1 for _ in d187.glob("PATIENT_s*"))
    if n187 != 187:
        raise RuntimeError(f"{n187} patients instead of 187 in {d187}")
    root6 = labels
    if not root6.exists():   # different mount path : the dataset folder is searched by its name
        cands = [p for p in INPUT_ROOT.rglob(root6.name) if p.is_dir()]
        if not cands:
            raise RuntimeError(f"6-OAR labels dataset not mounted : {labels}")
        root6 = cands[0]
    src_lab = sorted(set(root6.rglob("PATIENT_s*_label.nii.gz")) | set(root6.rglob("PATIENT_s*_label.nii")))
    data6 = repo / "data6"
    data6.mkdir(exist_ok=True)
    for lab in src_lab:
        pid = lab.name.split("_label.nii")[0]
        img = d187 / pid / image_name
        hi, hl = nib.load(str(img)), nib.load(str(lab))
        if hi.shape[:3] != hl.shape[:3] or not np.allclose(hi.affine, hl.affine, atol=1e-3):
            raise RuntimeError(f"{pid} : grid of the 6-OAR label different from the image")
        (data6 / pid).mkdir(exist_ok=True)
        link(img, data6 / pid / image_name)
        dst = data6 / pid / "label.nii.gz"
        if not dst.exists():
            if lab.name.endswith(".gz"):
                link(lab, dst)
            else:                                     # label decompressed by Kaggle : recompressed locally
                with open(lab, "rb") as fi, gzip.open(dst, "wb", compresslevel=1) as fo:
                    fo.write(fi.read())
    n = len({p.name for p in data6.iterdir() if p.is_dir()})
    if n != N_PATIENTS:
        raise RuntimeError(f"data6 : {n} patients instead of {N_PATIENTS}")
    return n


def to_long(metrics_csv: Path, out_csv: Path) -> list:
    """metrics_long.csv of eval_ablation.py -> metrics_long_oubli.csv (model column first, values unchanged)."""
    with open(metrics_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError("metrics_long.csv empty")
    unknown = {r["variant"] for r in rows} - set(MODEL_OF_VARIANT)
    if unknown:
        raise RuntimeError(f"unexpected variants : {unknown}")
    fields = ["model"] + list(rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({"model": MODEL_OF_VARIANT[r["variant"]], **r})
    return [{"model": MODEL_OF_VARIANT[r["variant"]], **r} for r in rows]


def check_complete(rows: list, splits: list, folds, max_patients=None) -> list:
    """Each model of fold j evaluated on exactly the D115 validation patients of fold j, 6 OAR, native grid."""
    problems = []
    organs = ORGANS6.split(",")
    for j in folds:
        want = sorted(splits[j]["val"])[:max_patients] if max_patients else sorted(splits[j]["val"])
        for model in ("start_reeval", "adapted"):
            got = [r for r in rows if r["model"] == model and int(r["fold"]) == j and r["space"] == "native"]
            pts = sorted({r["patient_id"] for r in got})
            if pts != want or len(got) != len(want) * len(organs) or {r["organ"] for r in got} != set(organs):
                problems.append(f"fold {j} {model} : {len(pts)} patients, {len(got)} native rows")
    other = {int(r["fold"]) for r in rows} - set(folds)
    if other:
        problems.append(f"unexpected folds : {other}")
    return problems


def main():
    times = {}
    # 1) code (git archive of the commit + eval_ablation.py, written by the first cell)
    print(f"[1] project code : git archive of commit {REPO_COMMIT} (no cloning)", flush=True)
    head = (REPO_DIR / "SOURCE_COMMIT.txt").read_text().strip() if (REPO_DIR / "SOURCE_COMMIT.txt").exists() else ""
    if not (REPO_DIR / "src").exists() or not head.startswith(REPO_COMMIT):
        raise RuntimeError(f"code of commit {REPO_COMMIT} missing from {REPO_DIR}")
    if not EVAL.exists():
        raise RuntimeError(f"{EVAL} missing : the first cell must write it")

    # 1b) models found and checked BEFORE installation and evaluation (no torch : checkpoints not loaded here) :
    #     starting point, final epoch, held-out cases, version guard of the mrlinac-ft-ft5 output (best_val_dsc)
    print(f"\n[1b] version guard (expected best_val_dsc : {EXPECTED_FT_BEST_VAL_DSC})", flush=True)
    for j in FOLDS:
        _, m0 = find_start(j, INPUT_ROOT)
        _, _, st = find_adapted(j, INPUT_ROOT, m0, load_checkpoint=False)
        print(f"   fold {j} : best_val_dsc {st['best_val_dsc']!r} = expected value", flush=True)

    # 2) dependencies (as for the phase-6 trainings whose evaluation is reproduced)
    if INSTALL:
        print(f"\n[2] torch=={TORCH_VERSION} (cu128) + monai=={MONAI_VERSION}", flush=True)
        if "torch" in sys.modules:
            raise RuntimeError("torch already imported in this kernel : impossible to change version")
        for cmd in ([sys.executable, "-m", "pip", "install", "-q", f"torch=={TORCH_VERSION}", "--index-url", TORCH_INDEX],
                    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"monai=={MONAI_VERSION}"],
                    [sys.executable, "-m", "pip", "install", "-q", "nibabel>=5.1", "SimpleITK>=2.3", "einops>=0.7",
                     "pydicom>=2.4", "rt-utils>=1.2"]):
            subprocess.run(cmd, check=True)
    import monai
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print(f"   monai={monai.__version__} | torch={torch.__version__} | GPU : {gpu}", flush=True)
    if INSTALL and (monai.__version__ != MONAI_VERSION or not torch.__version__.startswith(TORCH_VERSION)):
        raise RuntimeError(f"unexpected versions : monai {monai.__version__}, torch {torch.__version__}")
    if REQUIRE_GPU and not torch.cuda.is_available():
        raise RuntimeError("No GPU : choose the GPU T4 accelerator.")
    times["install_s"] = round(time.time() - T0, 1)

    # 3) data6/ (D187 images + 6-OAR labels), as in phase 6
    t = time.time()
    print(f"\n[3] data6 : {KAGGLE_INPUT_DATASET} + {LABELS_6OAR}", flush=True)
    n = build_data6(Path(KAGGLE_INPUT_DATASET), Path(LABELS_6OAR), REPO_DIR, IMAGE_NAME)
    print(f"   data6 : {n} patients (grids checked)", flush=True)
    times["data6_s"] = round(time.time() - t, 1)

    # 4) the two models of every fold
    t = time.time()
    print("\n[4] models (start phase 6, adapted phase 8)", flush=True)
    if STAGE.exists():
        raise RuntimeError(f"{STAGE} already exists : session not fresh")
    staged = []
    for j in FOLDS:
        s = stage(j, INPUT_ROOT, STAGE)
        staged.append(s)
        print(f"   fold {j} : start {s['start_ckpt']}\n           adapted {s['adapted_ckpt']} "
              f"(epoch {s['adapted_status']['best_epoch']}/{s['adapted_status']['epochs']})", flush=True)
    times["staging_s"] = round(time.time() - t, 1)

    # 5) evaluation : eval_ablation.py unchanged, both models of every fold
    t = time.time()
    env = {"P3_RUNS_ROOT": str(STAGE), "P2_OUT": str(OUT), "P2_REPO_DIR": str(REPO_DIR),
           "P3_REPO_COMMIT": REPO_COMMIT, "P2_INPUT_ROOT": str(REPO_DIR / "data6"), "P3_ORGANS": ORGANS6,
           "P3_N_PATIENTS": str(N_PATIENTS), "P2_DEVICE": DEVICE}
    if FOLDS != [0, 1, 2, 3, 4]:
        env["P2_ONLY_FOLDS"] = ",".join(map(str, FOLDS))
    if MAX_PATIENTS:
        env["P2_MAX_PATIENTS"] = str(MAX_PATIENTS)
    if not INSTALL:
        env["P2_SKIP_INSTALL"] = "1"
    print(f"\n[5] evaluation : {EVAL.name} (sha256 {sha256(EVAL)[:12]}) | {env}", flush=True)
    p = subprocess.Popen([sys.executable, "-u", str(EVAL)], cwd=WORK_DIR, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors="replace", env={**os.environ, **env})
    for line in p.stdout:
        print(line, end="", flush=True)
    code = p.wait()
    times["eval_s"] = round(time.time() - t, 1)

    # 6) outputs and checks
    problems = [] if code == 0 else [f"eval_ablation.py : code {code}"]
    if (OUT / "errors.log").exists():
        problems.append("errors.log : " + (OUT / "errors.log").read_text(encoding="utf-8")[-1500:])
    rows = to_long(OUT / "metrics_long.csv", WORK_DIR / "metrics_long_oubli.csv") if (OUT / "metrics_long.csv").exists() else []
    splits = json.loads((OUT / "splits.json").read_text(encoding="utf-8")) if (OUT / "splits.json").exists() else []
    if splits:
        for s in staged:
            if sorted(splits[s["fold"]]["val"]) != sorted(s["d115_val"]):
                problems.append(f"fold {s['fold']} : splits.json different from the run_meta of the start model")
        problems += check_complete(rows, splits, FOLDS, MAX_PATIENTS)
    else:
        problems.append("splits.json missing")
    summ = []
    if (OUT / "runs_summary.csv").exists():
        with open(OUT / "runs_summary.csv", newline="", encoding="utf-8") as f:
            summ = list(csv.DictReader(f))
        bad = [r for r in summ if r["selected"] == "True" and r["status"] != "ok"]
        if bad or sum(r["selected"] == "True" for r in summ) != 2 * len(FOLDS):
            problems.append(f"runs_summary : {len(summ)} runs, statuses {[r['status'] for r in summ]}")
    env_eval = json.loads((OUT / "env.json").read_text(encoding="utf-8")) if (OUT / "env.json").exists() else {}
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except Exception as e:  # no GPU (local test)
        smi = f"indisponible : {e}"
    info = {"protocol": "oubli D115, plis 0-4, depart opt_ls_s42 (phase 6) contre adapte ft_ls_s42 (phase 8)",
            "repo_commit": head, "eval_ablation_sha256": sha256(EVAL), "folds": FOLDS, "max_patients": MAX_PATIENTS,
            "python": sys.version.split()[0], "torch": torch.__version__, "monai": monai.__version__,
            "eval_env": env_eval, "gpu": gpu, "nvidia_smi": smi, "durations_s": {**times, "total_s": round(time.time() - T0, 1)},
            "runs": [{k: r.get(k) for k in ("variant", "tag", "fold", "status", "n_params", "best_epoch",
                                             "n_patients_evaluated", "run_minutes", "path")} for r in summ],
            "staged": [{**s, "start_sha256": sha256(Path(s["start_ckpt"])), "adapted_sha256": sha256(Path(s["adapted_ckpt"]))}
                       for s in staged],
            "expected_ft_best_val_dsc": EXPECTED_FT_BEST_VAL_DSC,
            "n_rows": len(rows), "problems": problems,
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    (WORK_DIR / "run_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("=" * 60)
    print(f"{len(rows)} rows -> metrics_long_oubli.csv | duration {(time.time() - T0) / 60:.1f} min | {times}")
    if problems:
        raise RuntimeError("evaluation incomplete : " + " | ".join(problems))
    print("FORGETTING D115 : evaluation complete (control against phase 6 : analyse_oubli.py, locally)")


if __name__ == "__main__":
    main()
