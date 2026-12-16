"""Kaggle cell - phase 6 (optimised 6-OAR SegResNet). Derived from phase3_ablation/train_ablation_kaggle.py (unchanged).

Filled by phase6_segresnet_opt/launch_opt.py (section TO ADJUST). One session:
  1) checks the project code (src/ and configs/ of a fixed commit) that the previous notebook cell extracted from a
     `git archive` : the GitHub repository is private since November 2026, so nothing is cloned ;
  2) installs torch 2.10.0 (cu128) and monai 1.5.2, as for every training of phases 3-4 ;
  3) links data/ and builds data6/ (images of D187 + 6-OAR labels), exactly as in phase 4 ;
  4) runs the jobs of JOBS one after the other with /kaggle/working/opt_train.py (written by the previous notebook
     cell from phase6_segresnet_opt/opt_train.py) ; GPU memory logged every 30 s ;
  5) the next notebook cell(s) evaluate each run with phase3_ablation/eval_ablation.py.
No secret is read or needed.
"""

import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# =====================================================================
# TO ADJUST (filled in by launch_opt.py)
# =====================================================================
GITHUB_USER = "NSSIRI"
GITHUB_REPO_NAME = "mrgrt-seg"
GITHUB_BRANCH = "ablation-18m"
REPO_COMMIT = "e3f1ee7"
KAGGLE_INPUT_DATASET = "/kaggle/input/datasets/abdelhalimnssiri/mrgrt-oar-thorax-clean-v2"
MONAI_VERSION = "1.5.2"
TORCH_VERSION = "2.10.0"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
MAX_TRAIN_HOURS = 10.3            # clean stop before the Kaggle session limit (status time_limit, still evaluated)
LABELS_6OAR = None
BASE_CONFIG = "configs/phase4/segresnet_6oar.yaml"
OPT_TRAIN = "/kaggle/working/opt_train.py"
JOBS = [
    {"arm": {"name": "l"}, "fold": 0, "seed": 42, "tag": "opt_l_s42", "variant": "segresnet_6oar_opt_l"},
]
# =====================================================================

WORK_DIR = Path("/kaggle/working")
REPO_DIR = WORK_DIR / GITHUB_REPO_NAME
RUNS_DIR = WORK_DIR / "runs"
T0 = time.time()


def run(cmd, cwd=None, check=True):
    print("  $ " + " ".join(str(c) for c in cmd) + (f"   (cwd={cwd})" if cwd else ""), flush=True)
    return subprocess.run([str(c) for c in cmd], cwd=cwd, check=check)


# 1) Code : tree src/ + configs/ of commit REPO_COMMIT, extracted by the first cell (private GitHub repository)
print(f"[1] project code : git archive of commit {REPO_COMMIT} (no cloning)")
marker = REPO_DIR / "SOURCE_COMMIT.txt"
head = marker.read_text().strip() if marker.exists() else ""
print(f"   commit = {head}")
if not (REPO_DIR / "src").exists() or not head.startswith(REPO_COMMIT):
    raise RuntimeError(f"code of commit {REPO_COMMIT} missing from {REPO_DIR} : the first cell must extract it")
if not Path(OPT_TRAIN).exists():
    raise RuntimeError(f"{OPT_TRAIN} missing : the first notebook cell must write it")

# 2) Dependencies : torch and MONAI pinned (torch installed BEFORE any import of torch in this kernel)
print(f"\n[2] torch=={TORCH_VERSION} (cu128) + monai=={MONAI_VERSION} (pinned) + dependencies")
if "torch" in sys.modules:
    raise RuntimeError("torch already imported in this kernel : impossible to change version")
run([sys.executable, "-m", "pip", "install", "-q", f"torch=={TORCH_VERSION}", "--index-url", TORCH_INDEX])
run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"monai=={MONAI_VERSION}"])
run([sys.executable, "-m", "pip", "install", "-q", "nibabel>=5.1", "SimpleITK>=2.3", "einops>=0.7",
     "pydicom>=2.4", "rt-utils>=1.2"])
import monai  # noqa: E402
import torch  # noqa: E402
print(f"   monai={monai.__version__} | torch={torch.__version__} | GPU : "
      + ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
      + f" | CPU : {os.cpu_count()}")
if monai.__version__ != MONAI_VERSION:
    raise RuntimeError(f"MONAI {monai.__version__} != {MONAI_VERSION}")
if not torch.__version__.startswith(TORCH_VERSION):
    raise RuntimeError(f"torch {torch.__version__} != {TORCH_VERSION}")
if not torch.cuda.is_available():
    raise RuntimeError("No GPU : choose the GPU T4 x2 accelerator.")

# 3) data/ and runs/
print(f"\n[3] data/ -> {KAGGLE_INPUT_DATASET}")
if not Path(KAGGLE_INPUT_DATASET).exists():
    raise RuntimeError(f"Dataset not mounted : {KAGGLE_INPUT_DATASET}")
for link, target in [(REPO_DIR / "data", Path(KAGGLE_INPUT_DATASET)), (REPO_DIR / "runs", RUNS_DIR)]:
    target.mkdir(parents=True, exist_ok=True) if target == RUNS_DIR else None
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        raise RuntimeError(f"{link} already exists (folder) : it is not deleted")
    link.symlink_to(target)
n_patients = sum(1 for _ in Path(KAGGLE_INPUT_DATASET).glob("PATIENT_s*"))
print(f"   {n_patients} patients")
if n_patients != 187:
    raise RuntimeError(f"{n_patients} patients instead of 187 : the folds would not match")

# data6/PATIENT_sXXXX/{image.nii -> dataset D187, label.nii.gz -> 6-OAR label dataset} (as in phase 4)
if not LABELS_6OAR:
    raise RuntimeError("LABELS_6OAR not set")
import gzip  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
root6 = Path(LABELS_6OAR)
if not root6.exists():   # different mount path : the dataset folder is searched by its name
    cands = [p for p in Path("/kaggle/input").rglob(root6.name) if p.is_dir()]
    if not cands:
        raise RuntimeError(f"6-OAR label dataset not mounted : {LABELS_6OAR}")
    root6 = cands[0]
src_lab = sorted(set(root6.rglob("PATIENT_s*_label.nii.gz")) | set(root6.rglob("PATIENT_s*_label.nii")))
if not src_lab:
    raise RuntimeError(f"no 6-OAR label under {root6}")
data6 = REPO_DIR / "data6"
data6.mkdir(exist_ok=True)
for lab in src_lab:
    pid = lab.name.split("_label.nii")[0]
    img = Path(KAGGLE_INPUT_DATASET) / pid / "image.nii"
    hi, hl = nib.load(str(img)), nib.load(str(lab))
    if hi.shape[:3] != hl.shape[:3] or not np.allclose(hi.affine, hl.affine, atol=1e-3):
        raise RuntimeError(f"{pid} : grid of the 6-OAR label different from the image")
    (data6 / pid).mkdir(exist_ok=True)
    if not (data6 / pid / "image.nii").exists():
        (data6 / pid / "image.nii").symlink_to(img)
    dst = data6 / pid / "label.nii.gz"            # name expected by configs/phase4 (label_filename)
    if not dst.exists():
        if lab.name.endswith(".gz"):
            dst.symlink_to(lab)
        else:                                     # label decompressed by Kaggle : recompressed locally
            with open(lab, "rb") as fi, gzip.open(dst, "wb", compresslevel=1) as fo:
                fo.write(fi.read())
if len({p.name for p in data6.iterdir() if p.is_dir()}) != 115:
    raise RuntimeError("data6 : number of patients different from 115")
print(f"   data6 : {len(src_lab)} patients (6-OAR labels, grids checked)")


# 4) GPU memory (nvidia-smi every 30 s)
def gpu_monitor(stop, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "gpu", "mem_used_mib", "mem_total_mib", "util_pct", "ram_used_gib"])
        while not stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                with open("/proc/meminfo") as m:
                    mi = {l.split(":")[0]: int(l.split()[1]) for l in m}
                ram = (mi["MemTotal"] - mi["MemAvailable"]) / 2**20
                for line in out.strip().splitlines():
                    i, used, tot, util = [x.strip() for x in line.split(",")]
                    w.writerow([round(time.time() - T0), i, used, tot, util, round(ram, 2)])
                f.flush()
            except Exception as e:  # the monitoring must never stop the training
                print(f"[gpu_monitor] {e}", flush=True)
            stop.wait(30)


# 5) Training : the jobs one after the other (each uses every visible GPU)
deadline = T0 + MAX_TRAIN_HOURS * 3600
codes = []
for job in JOBS:
    name = f"{job['tag']}_fold{job['fold']}"
    arm_file = RUNS_DIR / f"{name}_arm.json"
    arm_file.write_text(json.dumps(job["arm"]), encoding="utf-8")
    stop = threading.Event()
    threading.Thread(target=gpu_monitor, args=(stop, RUNS_DIR / f"gpu_mem_{job['tag']}_f{job['fold']}.csv"),
                     daemon=True).start()
    cmd = [sys.executable, "-u", OPT_TRAIN, "--repo", REPO_DIR, "--config", BASE_CONFIG, "--arm", arm_file,
           "--fold", job["fold"], "--seed", job["seed"], "--tag", job["tag"], "--variant", job["variant"],
           "--out", RUNS_DIR, "--deadline", f"{deadline:.0f}", "--resume"]
    for k in ("max_train", "max_val"):
        if job.get(k):
            cmd += [f"--{k.replace('_', '-')}", job[k]]
    print(f"\n[5] {name}", flush=True)
    t_job = time.time()
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.Popen([str(c) for c in cmd], cwd=REPO_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace")
    for line in proc.stdout:                      # the training log goes to the notebook output
        if "Loading dataset" not in line:
            print(line, end="", flush=True)
    codes.append(proc.wait())
    stop.set()
    st_path = RUNS_DIR / name / "status.json"
    st = json.loads(st_path.read_text()) if st_path.exists() else {"status": "absent"}
    print(f"   {name} : code {codes[-1]}, status {st.get('status')}, {(time.time() - t_job) / 3600:.2f} h", flush=True)
    if st.get("status") == "time_limit":
        (RUNS_DIR / "TIME_LIMIT").write_text(f"{name} : stopped at epoch {st.get('last_epoch')}/{st.get('epochs')}\n")
print("=" * 60)
for job, code in zip(JOBS, codes):
    rdir = RUNS_DIR / f"{job['tag']}_fold{job['fold']}"
    files = ", ".join(f"{f.name} ({f.stat().st_size / 2**20:.1f} MB)" for f in sorted(rdir.glob("*")))
    print(f"{job['tag']} fold {job['fold']} : code {code} | {files}")
print(f"Training : {(time.time() - T0) / 3600:.2f} h")
if any(codes):
    raise RuntimeError(f"opt_train.py failed : codes {codes}")
