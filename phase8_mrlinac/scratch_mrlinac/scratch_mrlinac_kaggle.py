"""Kaggle cell - phase 8, control arm : SegResNet trained FROM SCRATCH on the MR-Linac cases only.

Derived from phase8_mrlinac/ft_mrlinac_kaggle.py ; full protocol in phase8_mrlinac/scratch_mrlinac/PROTOCOLE_SCRATCH.md
(fixed on 28/11/2026 before any result). Question : does the pre-training on 115 diagnostic MRIs help ?
  data       same 39 DoseRAD2026 cases and same silver-standard reference as phase 8 ;
  folds      same as phase 8 : KFold(5, shuffle, seed 42) on the sorted case list (checked by the launcher) ;
  fold j     a SegResNet with RANDOM initial weights (no --init, training seed 42) is trained on the MR-Linac cases of
             the 4 other folds, then predicts the held-out cases of fold j ;
  recipe     the 500-epoch recipe of phase 6, arm ls, as is (lr 1e-4 with cosine decay to 1e-6, same augmentations,
             grid, patch, sampler, batch Dice), except one validation only, at the last epoch ;
  checkpoint the final weights (best.pt = final model) : no checkpoint is selected on the held-out cases ;
  session    MAX_TRAIN_HOURS = training deadline of the session (9 h session bound taken as the prudent limit) ;
             a run stopped by the deadline is resumed in a new session from last.pt (--resume, cell added by the
             launcher) ;
  inference  phase6_segresnet_opt/doserad/infer_doserad_opt_kaggle.py, unchanged.
The cell is filled by phase8_mrlinac/scratch_mrlinac/launch_scratch.py (section TO ADJUST).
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
# TO ADJUST (filled by launch_ft.py)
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
TAG = "scratch_ls_s42"
VARIANT = "segresnet_6oar_scratch_ls"
BASE_CONFIG = "configs/phase4/segresnet_6oar.yaml"
FOLDS = [0, 1, 2, 3, 4]
ARM = {"name": "scratch"}
MAX_TRAIN = None
MAX_VAL = None
# =====================================================================

REPO_DIR = WORK_DIR / "mrgrt-seg"
RUNS = WORK_DIR / "runs"
DATA = WORK_DIR / "data_mr"
FT = WORK_DIR / "ft_train.py"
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


# 1) code
print(f"[1] project code : git archive of commit {REPO_COMMIT} (no cloning)", flush=True)
head = (REPO_DIR / "SOURCE_COMMIT.txt").read_text().strip() if (REPO_DIR / "SOURCE_COMMIT.txt").exists() else ""
if not (REPO_DIR / "src").exists() or not head.startswith(REPO_COMMIT):
    raise RuntimeError(f"code of commit {REPO_COMMIT} missing from {REPO_DIR}")
for f in (FT, INFER, REPO_DIR / BASE_CONFIG):
    if not f.exists():
        raise RuntimeError(f"{f} missing : the first cell must write it")

# 2) dependencies (as for every training of phases 3-7)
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

# 4) no starting checkpoint : random initial weights (training seed 42), no --init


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


# 6) training from scratch then inference on the held-out cases, fold after fold
RUNS.mkdir(exist_ok=True)
deadline = T0 + MAX_TRAIN_HOURS * 3600
summary = []
for j in FOLDS:
    name = f"{TAG}_fold{j}"
    arm_file = RUNS / f"{name}_arm.json"
    arm_file.write_text(json.dumps(ARM), encoding="utf-8")
    stop = threading.Event()
    if REQUIRE_GPU:
        threading.Thread(target=gpu_monitor, args=(stop, RUNS / f"gpu_mem_{name}.csv"), daemon=True).start()
    print(f"\n[6] fold {j} : training from scratch (random weights)", flush=True)
    t_job = time.time()
    cmd = [sys.executable, "-u", FT, "--repo", REPO_DIR, "--config", BASE_CONFIG, "--arm", arm_file, "--fold", j,
           "--seed", 42, "--tag", TAG, "--variant", VARIANT, "--out", RUNS, "--data-root", DATA,
           "--image-filename", "image.nii.gz", "--deadline", f"{deadline:.0f}", "--resume"]
    for k, v in (("--max-train", MAX_TRAIN), ("--max-val", MAX_VAL)):
        if v:
            cmd += [k, v]
    code = run(cmd)
    stop.set()
    st = json.loads((RUNS / name / "status.json").read_text()) if (RUNS / name / "status.json").exists() else {}
    meta = json.loads((RUNS / name / "run_meta.json").read_text()) if (RUNS / name / "run_meta.json").exists() else {}
    held_out = meta.get("val_patients", [])
    print(f"   fold {j} : code {code}, status {st.get('status')}, {(time.time() - t_job) / 3600:.2f} h, "
          f"{len(held_out)} held-out cases", flush=True)
    rec = {"fold": j, "train_code": code, "status": st.get("status"), "hours": round((time.time() - t_job) / 3600, 3),
           "held_out": held_out, "n_train": meta.get("n_train")}
    if code == 0 and st.get("status") == "complete" and held_out:
        print(f"[6] fold {j} : inference on {len(held_out)} held-out cases", flush=True)
        rec["infer_code"] = run([sys.executable, "-u", INFER], env={
            "DO_INPUT_ROOT": str(INPUT_ROOT), "DO_CKPT_ROOT": str(RUNS / name), "DO_OUT": str(WORK_DIR / "doserad_scratch" / f"fold{j}"),
            "DO_REPO_DIR": str(REPO_DIR), "DO_SKIP_INSTALL": "1", "DO_VARIANTS": TAG.rsplit("_s", 1)[0],
            "DO_CASES": ",".join(held_out)})
    summary.append(rec)
    if time.time() > deadline:
        print("   time limit reached : next folds not launched", flush=True)
        break
(WORK_DIR / "scratch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("=" * 60)
for r in summary:
    print(r)
print(f"Total : {(time.time() - T0) / 3600:.2f} h")
if any(r["train_code"] or r.get("infer_code") for r in summary) or len(summary) != len(FOLDS):
    raise RuntimeError("at least one fold failed or was not launched")
