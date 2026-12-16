"""Kaggle cell - experiment C : learning curve on the MR-Linac cases (protocol PROTOCOLE_COURBE.md, fixed on 29/11/2026
before any result). Derived from phase8_mrlinac/scratch_mrlinac/scratch_mrlinac_kaggle.py.

One notebook = one fold j and one arm :
  pt   pre-trained : starts from the phase-6 SegResNet of internal fold j (opt_ls_s42_fold<j>, best.pt) ;
  sc   from scratch : random initial weights (no --init).
Each training of the list TRAININGS uses a nested subset (4, 8 or 16 cases) of the MR-Linac training cases of fold j,
drawn by the launcher (rng([20261129, j, draw])) ; phase8_mrlinac/ft_train.py runs UNCHANGED through ft_train_subset.py
(restriction of the training list only ; held-out cases checked). Recipe = launch_ft.FT_ARM (lr 5e-5 -> 5e-7, cosine),
3 200 iterations whatever the size (epochs = 3200 / ceil(n / 2)), one validation at the last epoch, final weights.
Then one inference (phase6_segresnet_opt/doserad/infer_doserad_opt_kaggle.py, unchanged) of all the complete trainings
on the held-out cases of fold j.
The cell is filled by phase8_mrlinac/courbe_mrlinac/launch_courbe.py (section TO ADJUST).
"""

import csv
import gzip
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

# =====================================================================
# TO ADJUST (filled by launch_courbe.py)
# =====================================================================
REPO_COMMIT = "e3f1ee7"
WORK_DIR = Path("/kaggle/working")
INPUT_ROOT = Path("/kaggle/input")
INSTALL = True
REQUIRE_GPU = True
MONAI_VERSION = "1.5.2"
TORCH_VERSION = "2.10.0"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
MAX_TRAIN_HOURS = 8.5
N_CASES = 39
BASE_CONFIG = "configs/phase4/segresnet_6oar.yaml"
BASE_TAG = "opt_ls_s42"
FOLD = 0
ARM_KEY = "sc"
HELD_OUT = []
TRAININGS = []
# =====================================================================

REPO_DIR = WORK_DIR / "mrgrt-seg"
RUNS = WORK_DIR / "runs"
DATA = WORK_DIR / "data_mr"
FT = WORK_DIR / "ft_train.py"
WRAP = WORK_DIR / "ft_train_subset.py"
INFER = WORK_DIR / "infer_doserad.py"
T0 = time.time()


def run(cmd, env=None):
    print("  $ " + " ".join(str(c) for c in cmd)[:400], flush=True)
    p = subprocess.Popen([str(c) for c in cmd], cwd=REPO_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace", env={**os.environ, **(env or {})})
    for line in p.stdout:
        if "Loading dataset" not in line:
            print(line, end="", flush=True)
    return p.wait()


# 0) parameters of the notebook
if ARM_KEY not in ("pt", "sc") or not TRAININGS or not HELD_OUT:
    raise RuntimeError(f"cell not filled : ARM_KEY {ARM_KEY!r}, {len(TRAININGS)} trainings")
for t in TRAININGS:
    if t["fold"] != FOLD or t["init"] != (ARM_KEY == "pt") or sorted(t["held_out"]) != sorted(HELD_OUT) \
            or len(t["train_cases"]) != t["n"] or set(t["train_cases"]) & set(HELD_OUT):
        raise RuntimeError(f"training {t['tag']} inconsistent with the notebook")

# 1) code
print(f"[1] project code : git archive of commit {REPO_COMMIT} (no cloning)", flush=True)
head = (REPO_DIR / "SOURCE_COMMIT.txt").read_text().strip() if (REPO_DIR / "SOURCE_COMMIT.txt").exists() else ""
if not (REPO_DIR / "src").exists() or not head.startswith(REPO_COMMIT):
    raise RuntimeError(f"code of commit {REPO_COMMIT} missing from {REPO_DIR}")
for f in (FT, WRAP, INFER, REPO_DIR / BASE_CONFIG):
    if not f.exists():
        raise RuntimeError(f"{f} missing : the first cell must write it")

# 2) dependencies (as for every training of phases 3-8)
if INSTALL:
    print(f"\n[2] torch=={TORCH_VERSION} (cu128) + monai=={MONAI_VERSION}", flush=True)
    if "torch" in sys.modules:
        raise RuntimeError("torch already imported in this kernel : impossible to change version")
    for cmd in ([sys.executable, "-m", "pip", "install", "-q", f"torch=={TORCH_VERSION}", "--index-url", TORCH_INDEX],
                [sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"monai=={MONAI_VERSION}"],
                [sys.executable, "-m", "pip", "install", "-q", "nibabel>=5.1", "SimpleITK>=2.3", "einops>=0.7",
                 "pydicom>=2.4", "rt-utils>=1.2"]):
        subprocess.run(cmd, check=True)
import monai  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
print(f"   monai={monai.__version__} | torch={torch.__version__} | GPU : {torch.cuda.device_count()}", flush=True)
if INSTALL and (monai.__version__ != MONAI_VERSION or not torch.__version__.startswith(TORCH_VERSION)):
    raise RuntimeError(f"unexpected versions : monai {monai.__version__}, torch {torch.__version__}")
if REQUIRE_GPU and not torch.cuda.is_available():
    raise RuntimeError("No GPU : choose the GPU T4 accelerator.")

# 3) data_mr/<case>/{image.nii.gz, label.nii.gz} : MR-Linac MRI + silver-standard label (same grid checked)
print("\n[3] MR-Linac data", flush=True)
mr = {p.name.split("_mr.nii")[0]: p for p in INPUT_ROOT.rglob("1THB*_mr.nii*")}
lab = {p.name.split("_label6.nii")[0]: p for p in INPUT_ROOT.rglob("1THB*_label6.nii*")}
cases = sorted(set(mr) & set(lab))
if len(cases) != N_CASES or set(mr) != set(lab):
    raise RuntimeError(f"{len(cases)} complete cases (MRI {len(mr)}, labels {len(lab)}) instead of {N_CASES}")


def as_gz(src: Path, dst: Path):
    if dst.exists():
        return
    if src.name.endswith(".gz"):
        try:
            dst.symlink_to(src)
        except OSError:                           # no symbolic link allowed (local test under Windows) : copy
            shutil.copy2(src, dst)
    else:                                         # file decompressed by Kaggle : recompressed locally
        with open(src, "rb") as fi, gzip.open(dst, "wb", compresslevel=1) as fo:
            shutil.copyfileobj(fi, fo)


for c in cases:
    hi, hl = nib.load(str(mr[c])), nib.load(str(lab[c]))
    if hi.shape[:3] != hl.shape[:3] or not np.allclose(hi.affine, hl.affine, atol=1e-3):
        raise RuntimeError(f"{c} : label grid different from the MRI")
    (DATA / c).mkdir(parents=True, exist_ok=True)
    as_gz(mr[c], DATA / c / "image.nii.gz")
    as_gz(lab[c], DATA / c / "label.nii.gz")
print(f"   {len(cases)} cases (identical MRI / label grids)", flush=True)

# 4) starting checkpoint (pre-trained arm only) : phase-6 SegResNet of internal fold FOLD
base = None
if ARM_KEY == "pt":
    ck = [p for p in INPUT_ROOT.rglob(f"{BASE_TAG}_fold{FOLD}__best.pt")]
    mt = [p for p in INPUT_ROOT.rglob(f"{BASE_TAG}_fold{FOLD}__run_meta.json")]
    if len(ck) != 1 or len(mt) != 1:
        raise RuntimeError(f"start checkpoint of fold {FOLD} : {ck} {mt}")
    meta = json.loads(mt[0].read_text(encoding="utf-8"))
    if meta["model"] != "segresnet" or meta["n_params"] != 18_796_167 or int(meta["fold"]) != FOLD \
            or (meta.get("arm") or {}).get("name") != "ls":
        raise RuntimeError(f"unexpected start checkpoint of fold {FOLD} : {meta.get('model')}, {meta.get('n_params')}")
    base = ck[0]
    print(f"   start fold {FOLD} : {base}", flush=True)
else:
    print("\n[4] from-scratch arm : random weights (seed 42), no --init", flush=True)


# 5) GPU memory every 30 s
def gpu_monitor(stop, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "gpu", "mem_used_mib", "util_pct"])
        while not stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                for line in out.strip().splitlines():
                    w.writerow([round(time.time() - T0)] + [x.strip() for x in line.split(",")])
                f.flush()
            except Exception as e:  # the monitor must never stop the training
                print(f"[gpu_monitor] {e}", flush=True)
            stop.wait(30)


# 6) trainings of the list, one after the other, then one inference of the complete ones
RUNS.mkdir(exist_ok=True)
deadline = T0 + MAX_TRAIN_HOURS * 3600
summary = []
for t in TRAININGS:
    if time.time() > deadline:
        print(f"   time limit reached : {t['tag']} not launched", flush=True)
        summary.append({"tag": t["tag"], "fold": FOLD, "n": t["n"], "draw": t["draw"], "arm": ARM_KEY,
                        "train_code": None, "status": "not_started", "hours": 0.0})
        continue
    name = f"{t['tag']}_fold{FOLD}"
    arm_file, sub_file = RUNS / f"{name}_arm.json", RUNS / f"{name}_subset.json"
    arm_file.write_text(json.dumps(t["arm"]), encoding="utf-8")
    sub_file.write_text(json.dumps({k: t[k] for k in ("fold", "n", "draw", "train_cases", "held_out")}), encoding="utf-8")
    stop = threading.Event()
    if REQUIRE_GPU:
        threading.Thread(target=gpu_monitor, args=(stop, RUNS / f"gpu_mem_{name}.csv"), daemon=True).start()
    print(f"\n[6] {t['tag']} : fold {FOLD}, {t['n']} cases (draw {t['draw']}), {t['arm']['epochs']} epochs, "
          f"{'pre-trained' if base else 'from scratch'}", flush=True)
    t_job = time.time()
    cmd = [sys.executable, "-u", WRAP, "--subset-file", sub_file, "--ft-train", FT,
           "--repo", REPO_DIR, "--config", BASE_CONFIG, "--arm", arm_file, "--fold", FOLD, "--seed", 42,
           "--tag", t["tag"], "--variant", t["variant"], "--out", RUNS, "--data-root", DATA,
           "--image-filename", "image.nii.gz", "--deadline", f"{deadline:.0f}", "--resume"]
    if base is not None:
        cmd += ["--init", base]
    code = run(cmd)
    stop.set()
    st = json.loads((RUNS / name / "status.json").read_text()) if (RUNS / name / "status.json").exists() else {}
    meta = json.loads((RUNS / name / "run_meta.json").read_text()) if (RUNS / name / "run_meta.json").exists() else {}
    rec = {"tag": t["tag"], "fold": FOLD, "n": t["n"], "draw": t["draw"], "arm": ARM_KEY, "train_code": code,
           "status": st.get("status"), "hours": round((time.time() - t_job) / 3600, 3), "n_train": meta.get("n_train"),
           "held_out": meta.get("val_patients", []), "median_train_s": st.get("median_train_s")}
    print(f"   {t['tag']} : code {code}, status {st.get('status')}, {rec['hours']:.2f} h, n_train {rec['n_train']}",
          flush=True)
    summary.append(rec)

done = [r for r in summary if r["train_code"] == 0 and r["status"] == "complete"
        and sorted(r["held_out"]) == sorted(HELD_OUT)]
infer_code = None
if done:
    print(f"\n[7] inference of {len(done)} model(s) on the {len(HELD_OUT)} held-out cases of fold {FOLD}", flush=True)
    infer_code = run([sys.executable, "-u", INFER], env={
        "DO_INPUT_ROOT": str(INPUT_ROOT), "DO_CKPT_ROOT": str(RUNS),
        "DO_OUT": str(WORK_DIR / "doserad_courbe" / f"fold{FOLD}"), "DO_REPO_DIR": str(REPO_DIR),
        "DO_SKIP_INSTALL": "1", "DO_VARIANTS": ",".join(r["tag"].rsplit("_s", 1)[0] for r in done),
        "DO_CASES": ",".join(HELD_OUT)})
for r in summary:
    r["infer_code"] = infer_code if r in done else None
(WORK_DIR / "courbe_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("=" * 60)
for r in summary:
    print({k: v for k, v in r.items() if k != "held_out"})
print(f"Total : {(time.time() - T0) / 3600:.2f} h")
if len(done) != len(TRAININGS) or infer_code:
    raise RuntimeError("at least one training or the inference failed, or was not launched")
