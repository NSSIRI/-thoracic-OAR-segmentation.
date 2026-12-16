"""Single script to paste into a Kaggle notebook cell.

This script:
  1) Gets the GitHub token from Kaggle Secrets (for a private repo)
  2) Clones (or updates) the GitHub repo mrgrt-seg in /kaggle/working/
  3) Installs the missing Python dependencies
  4) Points the data/ folder to the Kaggle dataset mounted as input
  5) If a last.pt from a previous session is available (via "notebook output
     as input"), it is copied into runs/<model>_fold<fold>/last.pt
  6) Launches the training with --resume auto (and --epochs if EPOCHS != None)

Adjust the variables below before the first run.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

# =====================================================================
# TO ADJUST
# =====================================================================
# --- GitHub repo ---
GITHUB_USER = "<TON_USER_GITHUB>"   # your GitHub username
GITHUB_REPO_NAME = "mrgrt-seg"      # repo name
GITHUB_BRANCH = "main"
# For a PRIVATE repo: create a Kaggle secret named GITHUB_TOKEN in
# Add-ons -> Secrets (see README). The script reads this secret automatically.
# For a PUBLIC repo: leave GITHUB_TOKEN_SECRET_NAME = None.
GITHUB_TOKEN_SECRET_NAME = "GITHUB_TOKEN"

# --- Kaggle dataset ---
KAGGLE_INPUT_DATASET = "/kaggle/input/mrgrt-oar-thorax"

# --- Training ---
MODEL = "unet"        # "unet" or "segresnet"
FOLD = 0              # 0..4
CONFIG = "configs/default.yaml"
# Override the number of epochs (useful for a SANITY-RUN).
# Set 5 to validate that everything runs on GPU (~30 min).
# Set None to use cfg.train.epochs (300 by default, real training).
EPOCHS = 5

# --- Resume (Plan B if Kaggle cuts) ---
# If you resume a session: add your previous notebook as Input and
# put its path here (e.g. "/kaggle/input/mrgrt-train-unet-fold0").
# Otherwise: None.
PREVIOUS_NOTEBOOK_INPUT = None
# =====================================================================

WORK_DIR = Path("/kaggle/working")
REPO_DIR = WORK_DIR / GITHUB_REPO_NAME
RUNS_DIR = WORK_DIR / "runs"
_token = None


def run(cmd, cwd=None, check=True):
    printable = " ".join(cmd) if isinstance(cmd, list) else cmd
    if _token:
        printable = printable.replace(_token, "***")
    print(f"  $ {printable}" + (f"   (cwd={cwd})" if cwd else ""))
    return subprocess.run(
        cmd, cwd=cwd, check=check, shell=isinstance(cmd, str),
        stdout=sys.stdout, stderr=sys.stderr,
    )


# 0) GitHub token
if GITHUB_TOKEN_SECRET_NAME:
    try:
        from kaggle_secrets import UserSecretsClient
        _token = UserSecretsClient().get_secret(GITHUB_TOKEN_SECRET_NAME)
        print(f"[0] GitHub token read from the secret '{GITHUB_TOKEN_SECRET_NAME}' (length={len(_token)})")
    except Exception as e:
        raise RuntimeError(
            f"Failed to read the Kaggle secret '{GITHUB_TOKEN_SECRET_NAME}'. "
            f"Check that it exists: Add-ons -> Secrets. Error: {e}"
        )

if _token:
    repo_url = f"https://{GITHUB_USER}:{_token}@github.com/{GITHUB_USER}/{GITHUB_REPO_NAME}.git"
else:
    repo_url = f"https://github.com/{GITHUB_USER}/{GITHUB_REPO_NAME}.git"

# 1) Clone / pull
print(f"\n[1] Repo: github.com/{GITHUB_USER}/{GITHUB_REPO_NAME} (branch {GITHUB_BRANCH})")
if REPO_DIR.exists():
    print(f"   Repo already present at {REPO_DIR}, pulling.")
    subprocess.run(["git", "remote", "set-url", "origin", repo_url],
                   cwd=REPO_DIR, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    run(["git", "fetch", "origin"], cwd=REPO_DIR)
    run(["git", "checkout", GITHUB_BRANCH], cwd=REPO_DIR)
    run(["git", "reset", "--hard", f"origin/{GITHUB_BRANCH}"], cwd=REPO_DIR)
else:
    run(["git", "clone", "--branch", GITHUB_BRANCH, repo_url, str(REPO_DIR)])

# 2) Dependencies
print("\n[2] Installing the dependencies (MONAI, nibabel, etc.)")
deps = ["monai>=1.3", "nibabel>=5.1", "SimpleITK>=2.3", "einops>=0.7",
        "pydicom>=2.4", "rt-utils>=1.2"]
run([sys.executable, "-m", "pip", "install", "-q", *deps])

import torch
print(f"   torch={torch.__version__} | CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
else:
    raise RuntimeError("No GPU detected! Enable 'GPU T4 x2' in Settings.")

# 3) Symlink data
print(f"\n[3] Link data/ -> {KAGGLE_INPUT_DATASET}")
if not Path(KAGGLE_INPUT_DATASET).exists():
    raise RuntimeError(f"Dataset not mounted: {KAGGLE_INPUT_DATASET}. Add it in Settings -> Add Input.")
data_link = REPO_DIR / "data"
if data_link.exists() or data_link.is_symlink():
    if data_link.is_symlink():
        data_link.unlink()
    else:
        shutil.rmtree(data_link)
data_link.symlink_to(KAGGLE_INPUT_DATASET)
n_patients = sum(1 for _ in Path(KAGGLE_INPUT_DATASET).glob("PATIENT_s*"))
print(f"   {n_patients} patients visible via {data_link}")

# 4) runs/ links and resume if any
RUNS_DIR.mkdir(parents=True, exist_ok=True)
run_subdir = RUNS_DIR / f"{MODEL}_fold{FOLD}"
run_subdir.mkdir(parents=True, exist_ok=True)
runs_in_repo = REPO_DIR / "runs"
if runs_in_repo.exists() or runs_in_repo.is_symlink():
    if runs_in_repo.is_symlink():
        runs_in_repo.unlink()
    else:
        shutil.rmtree(runs_in_repo)
runs_in_repo.symlink_to(RUNS_DIR)

print(f"\n[4] Looking for a previous checkpoint...")
if PREVIOUS_NOTEBOOK_INPUT and Path(PREVIOUS_NOTEBOOK_INPUT).exists():
    candidates = list(Path(PREVIOUS_NOTEBOOK_INPUT).rglob(f"{MODEL}_fold{FOLD}/last.pt"))
    if candidates:
        src = candidates[0]
        dst = run_subdir / "last.pt"
        shutil.copy2(src, dst)
        print(f"   Checkpoint recovered: {src} -> {dst}")
        best_src = src.parent / "best.pt"
        if best_src.exists():
            shutil.copy2(best_src, run_subdir / "best.pt")
            print(f"   best.pt also recovered.")
    else:
        print(f"   No {MODEL}_fold{FOLD}/last.pt found in {PREVIOUS_NOTEBOOK_INPUT} (Run from scratch).")
else:
    print("   No previous notebook provided. Run from scratch.")

# 5) Training
train_cmd = [sys.executable, "scripts/train.py",
             "--model", MODEL, "--fold", str(FOLD),
             "--config", CONFIG, "--resume", "auto"]
if EPOCHS is not None:
    train_cmd += ["--epochs", str(EPOCHS)]

print(f"\n[5] Training: {' '.join(train_cmd)}")
print("=" * 60)
sys.stdout.flush()
ret = subprocess.run(train_cmd, cwd=REPO_DIR, check=False)
print("=" * 60)
print(f"\nExit code train.py: {ret.returncode}")

# 6) Recap
print(f"\n[6] Files written in /kaggle/working/runs/{MODEL}_fold{FOLD}/:")
for f in sorted(run_subdir.glob("*")):
    size_mb = f.stat().st_size / 1024**2
    print(f"   {f.name:<20} {size_mb:>8.1f} MB")

print("\nTo resume in a new session:")
print("  1) Save Version (commit).")
print("  2) Settings -> Add Input -> Notebook Output -> this notebook.")
print(f"  3) Set PREVIOUS_NOTEBOOK_INPUT = '/kaggle/input/<slug-of-this-notebook>'")
print("  4) Save & Run All.")
