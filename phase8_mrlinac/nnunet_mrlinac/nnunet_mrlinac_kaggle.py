# -*- coding: utf-8 -*-
"""Kaggle cell - experiment N : nnU-Net trained from scratch on the MR-Linac cases (protocol PROTOCOLE_NNUNET.md, fixed
on 05/12/2026 before any result). One notebook = one fold j of phase 8.

The nnU-Net dataset of the notebook contains ONLY the training cases of fold j (31 or 32) : planning, preprocessing and
training never see the held-out cases. Training uses nnU-Net's "all" mode (every case of the dataset, no internal
validation split), configuration 3d_fullres, default plans, trainer TRAINER ; the final weights (checkpoint_final) then
predict the 7 or 8 held-out cases, which are written on the MRI grid with the project's labels (1 left lung, 2 right
lung, 3 heart, 4 oesophagus, 5 spinal cord, 6 aorta). No checkpoint is chosen on the held-out cases.

Outputs (WORK_DIR / nnunet_out) : preds/<case>_pred_nnunet.nii.gz, nnunet_summary.json, meta/ (plans.json,
dataset.json, training log, progress.png). Filled by launch_nnunet.py (section TO ADJUST).

Two sessions per fold (protocol, rule of 05/12/2026, written before any full run : 250 epochs do not fit in one Kaggle
session). PART = 1 : training stopped right after nnU-Net has written its regular checkpoint of epoch STOP_EPOCH (line
"Epoch <STOP_EPOCH>" of the log) ; WORK_DIR/resume keeps checkpoint_latest.pth, the logs, plans.json and the dataset
fingerprint ; nothing is predicted. PART = 2 : the output of part 1 is a kernel source ; dataset rebuilt and
preprocessed again, plans required identical to part 1, training resumed with nnU-Net's own --c up to
the last epoch, then prediction with the final weights. PART = 0 : single session (smoke job).
Data licence : CC BY-NC 4.0 (Xiao et al., DoseRAD2026, doi:10.5281/zenodo.19347848).
"""
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# =====================================================================
# TO ADJUST (filled in by launch_nnunet.py)
# =====================================================================
WORK_DIR = Path("/kaggle/working")
INPUT_ROOT = Path("/kaggle/input")
NNUNET_VERSION = "2.8.1"
INSTALL = True
REQUIRE_GPU = True
N_CASES = 39
FOLD = 0
TRAINER = ""
CONFIG = "3d_fullres"
TRAIN = []
HELD_OUT = []
PART = 0
STOP_EPOCH = 0
# =====================================================================

FAKE = os.environ.get("NN_FAKE") == "1"            # CPU test only : nnU-Net commands replaced (tests/test_nnunet.py)
T0 = time.time()
DS_ID = 600 + FOLD
DS = f"Dataset{DS_ID:03d}_MRLinacF{FOLD}"
RAW, PRE, RES = WORK_DIR / "nnUNet_raw", WORK_DIR / "nnUNet_preprocessed", WORK_DIR / "nnUNet_results"
OUT = WORK_DIR / "nnunet_out"
LABELS = {"background": 0, "poumon_g": 1, "poumon_d": 2, "coeur": 3, "oesophage": 4, "moelle": 5, "aorte": 6}
ENV = {**os.environ, "nnUNet_raw": str(RAW), "nnUNet_preprocessed": str(PRE), "nnUNet_results": str(RES),
       "nnUNet_n_proc_DA": str(max(2, (os.cpu_count() or 4))), "PYTHONUNBUFFERED": "1"}

# 0) parameters of the notebook
if not TRAINER or not TRAIN or not HELD_OUT:
    raise RuntimeError(f"cell not filled in : TRAINER {TRAINER!r}, {len(TRAIN)} training cases")
if set(TRAIN) & set(HELD_OUT) or len(set(TRAIN)) != len(TRAIN) or len(TRAIN) + len(HELD_OUT) != N_CASES:
    raise RuntimeError(f"inconsistent lists : {len(TRAIN)} + {len(HELD_OUT)} cases for {N_CASES}")
if PART not in (0, 1, 2) or (PART > 0) != (STOP_EPOCH > 0):
    raise RuntimeError(f"PART {PART} / STOP_EPOCH {STOP_EPOCH} inconsistent")
KEEP = WORK_DIR / "resume"                         # part 1 : what part 2 needs (outside nnunet_out : large file)
prev = None
if PART == 2:                                      # output of part 1, mounted as a kernel source
    hits = sorted(INPUT_ROOT.rglob("resume/resume_meta.json"))
    if len(hits) != 1:
        raise RuntimeError(f"output of part 1 : {len(hits)} found under {INPUT_ROOT}")
    prev = hits[0].parent
    pm = json.loads(hits[0].read_text(encoding="utf-8"))
    want = {"fold": FOLD, "trainer": TRAINER, "config": CONFIG, "epoch": STOP_EPOCH, "train_cases": sorted(TRAIN),
            "held_out": sorted(HELD_OUT), "nnunetv2": NNUNET_VERSION}
    bad = [k for k, v in want.items() if pm.get(k) != v]
    if bad or not (prev / "checkpoint_latest.pth").exists():
        raise RuntimeError(f"inconsistent output of part 1 : {bad}")


def sh(cmd, log=None, stop_epoch=None):
    """Runs a command. stop_epoch : the process group is stopped as soon as the line "Epoch <stop_epoch>" appears, i.e.
    right after nnU-Net has saved checkpoint_latest at the end of epoch stop_epoch - 1 ; returns True in that case."""
    print("  $ " + " ".join(str(c) for c in cmd)[:300], flush=True)
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         errors="replace", env=ENV, start_new_session=stop_epoch is not None)
    stopped = False
    with open(log, "w", encoding="utf-8") if log else open(os.devnull, "w") as f:
        for line in p.stdout:
            f.write(line)
            if not re.search(r"^\s*$|it/s\]|s/it\]", line):
                print(line, end="", flush=True)
            if stop_epoch is not None and re.search(rf": Epoch {stop_epoch}\s*$", line):
                import signal
                stopped = True
                print(f"   planned stop : checkpoint of epoch {stop_epoch} written", flush=True)
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                break
    if p.wait() and not stopped:
        raise RuntimeError(f"failure (code {p.returncode}) : {cmd[0]}")
    return stopped


# 1) nnU-Net
if INSTALL and not FAKE:
    print(f"[1] nnunetv2=={NNUNET_VERSION} (torch of the Kaggle image, not reinstalled)", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"nnunetv2=={NNUNET_VERSION}"], check=True)
import nibabel as nib     # noqa: E402
import numpy as np        # noqa: E402
versions = {"python": sys.version.split()[0]}
if not FAKE:
    import importlib.metadata as md   # noqa: E402
    import torch                      # noqa: E402
    versions.update(nnunetv2=md.version("nnunetv2"), torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    if versions["nnunetv2"] != NNUNET_VERSION:
        raise RuntimeError(f"nnunetv2 {versions['nnunetv2']} instead of {NNUNET_VERSION}")
    if REQUIRE_GPU and not torch.cuda.is_available():
        raise RuntimeError("No GPU : choose the GPU T4 accelerator.")
    import nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs as _x   # noqa: E402
    import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as _t                                   # noqa: E402
    if not (hasattr(_x, TRAINER) or TRAINER == "nnUNetTrainer" and hasattr(_t, TRAINER)):
        raise RuntimeError(f"trainer {TRAINER} absent from nnunetv2 {NNUNET_VERSION} : "
                           f"{sorted(n for n in dir(_x) if n.startswith('nnUNetTrainer_'))}")
print(f"   {versions}", flush=True)

# 2) data : MR-Linac MRI + silver-standard label (same grid checked)
mr = {p.name.split("_mr.nii")[0]: p for p in INPUT_ROOT.rglob("1THB*_mr.nii*")}
lab = {p.name.split("_label6.nii")[0]: p for p in INPUT_ROOT.rglob("1THB*_label6.nii*")}
if set(mr) != set(lab) or len(mr) != N_CASES or set(mr) != set(TRAIN) | set(HELD_OUT):
    raise RuntimeError(f"cases found : MRI {len(mr)}, labels {len(lab)} ; expected {N_CASES}, those of the lists")


def as_gz(src: Path, dst: Path):
    if src.name.endswith(".gz"):
        shutil.copyfile(src, dst)
    else:                                         # file decompressed by Kaggle : recompressed locally
        with open(src, "rb") as fi, gzip.open(dst, "wb", compresslevel=1) as fo:
            shutil.copyfileobj(fi, fo)


root = RAW / DS
for d in ("imagesTr", "labelsTr", "imagesTs"):
    (root / d).mkdir(parents=True, exist_ok=True)
for c in sorted(mr):
    hi, hl = nib.load(str(mr[c])), nib.load(str(lab[c]))
    if hi.shape[:3] != hl.shape[:3] or not np.allclose(hi.affine, hl.affine, atol=1e-3):
        raise RuntimeError(f"{c} : grid of the label different from the MRI")
    if c in TRAIN:
        as_gz(mr[c], root / "imagesTr" / f"{c}_0000.nii.gz")
        as_gz(lab[c], root / "labelsTr" / f"{c}.nii.gz")
    else:
        as_gz(mr[c], root / "imagesTs" / f"{c}_0000.nii.gz")     # image only : the label of a held-out case is not copied
(root / "dataset.json").write_text(json.dumps({"channel_names": {"0": "MRI"}, "labels": LABELS,
                                              "numTraining": len(TRAIN), "file_ending": ".nii.gz", "name": DS}, indent=2))
assert len(list((root / "labelsTr").glob("*.nii.gz"))) == len(TRAIN) and not any(
    (root / "labelsTr" / f"{c}.nii.gz").exists() for c in HELD_OUT)
print(f"[2] {DS} : {len(TRAIN)} training cases, {len(HELD_OUT)} held-out cases (images only)", flush=True)

# 3) plan + preprocess, 4) training (mode "all"), 5) prediction of the held-out cases with the final weights
tdir = RES / DS / f"{TRAINER}__nnUNetPlans__{CONFIG}" / "fold_all"
praw = WORK_DIR / "preds_raw"
t = {}
if FAKE:
    tdir.mkdir(parents=True, exist_ok=True)
    praw.mkdir(parents=True, exist_ok=True)
    if PART == 2:
        for f in prev.glob("training_log_*.txt"):
            shutil.copy2(f, tdir / f.name)
    (tdir / f"training_log_fake{PART}.txt").write_text("Epoch 0\nEpoch time: 1.5 s\nEpoch 1\nEpoch time: 2.5 s\n")
    (tdir / ("checkpoint_latest.pth" if PART == 1 else "checkpoint_final.pth")).write_text("fake")
    (tdir.parent / "plans.json").write_text("{}")
    (PRE / DS).mkdir(parents=True, exist_ok=True)
    (PRE / DS / "dataset_fingerprint.json").write_text("{}")
    for c in HELD_OUT:                             # fake prediction : label of the first training case, on the MRI grid
        im = nib.load(str(root / "imagesTs" / f"{c}_0000.nii.gz"))
        nib.save(nib.Nifti1Image(np.ones(im.shape[:3], np.uint8), im.affine), str(praw / f"{c}.nii.gz"))
    t = {"preprocess_s": 0.0, "train_s": 0.0, "predict_s": 0.0}
else:
    t1 = time.time()
    sh(["nnUNetv2_plan_and_preprocess", "-d", DS_ID, "-c", CONFIG, "--verify_dataset_integrity"],
       WORK_DIR / "log_preprocess.txt")
    t["preprocess_s"] = round(time.time() - t1, 1)
    t1 = time.time()
    cmd = ["nnUNetv2_train", DS_ID, CONFIG, "all", "-tr", TRAINER]
    if PART == 2:                                  # same plans as part 1 (they hold the intensity statistics), then --c
        if json.loads((PRE / DS / "nnUNetPlans.json").read_text()) != json.loads((prev / "nnUNetPlans.json").read_text()):
            raise RuntimeError("nnUNetPlans.json different from that of part 1 : no resume")
        tdir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(prev / "checkpoint_latest.pth", tdir / "checkpoint_latest.pth")
        for f in prev.glob("training_log_*.txt"):
            shutil.copy2(f, tdir / f.name)
        cmd.append("--c")
    stopped = sh(cmd, WORK_DIR / "log_train.txt", stop_epoch=STOP_EPOCH if PART == 1 else None)
    t["train_s"] = round(time.time() - t1, 1)
    if PART == 1:
        ck = torch.load(str(tdir / "checkpoint_latest.pth"), map_location="cpu", weights_only=False)
        if not stopped or ck.get("current_epoch") != STOP_EPOCH or (tdir / "checkpoint_final.pth").exists():
            raise RuntimeError(f"part 1 : stop {stopped}, epoch of the checkpoint {ck.get('current_epoch')}")
        del ck
    elif not (tdir / "checkpoint_final.pth").exists():
        raise RuntimeError("checkpoint_final.pth missing : training incomplete")
    t1 = time.time()
    if PART != 1:
        sh(["nnUNetv2_predict", "-i", root / "imagesTs", "-o", praw, "-d", DS_ID, "-c", CONFIG, "-f", "all", "-tr", TRAINER,
            "-chk", "checkpoint_final.pth"], WORK_DIR / "log_predict.txt")
    t["predict_s"] = round(time.time() - t1, 1)

# 6) export : predictions on the MRI grid, summary, small files of the run
(OUT / "preds").mkdir(parents=True, exist_ok=True)
(OUT / "meta").mkdir(parents=True, exist_ok=True)
vols = {}
for c in (HELD_OUT if PART != 1 else []):
    p, im = nib.load(str(praw / f"{c}.nii.gz")), nib.load(str(root / "imagesTs" / f"{c}_0000.nii.gz"))
    a = np.asarray(p.dataobj).astype(np.uint8)
    if a.shape != im.shape[:3] or not np.allclose(p.affine, im.affine, atol=1e-3) or a.max() > 6:
        raise RuntimeError(f"{c} : prediction outside the grid of the MRI or unexpected label")
    nib.save(nib.Nifti1Image(a, im.affine), str(OUT / "preds" / f"{c}_pred_nnunet.nii.gz"))
    vols[c] = [int((a == k).sum()) for k in range(1, 7)]
if PART == 1:                                      # what part 2 needs
    KEEP.mkdir(parents=True, exist_ok=True)
    for f in [tdir / "checkpoint_latest.pth", PRE / DS / "nnUNetPlans.json", PRE / DS / "dataset_fingerprint.json",
              *tdir.glob("training_log_*.txt")]:
        if f.exists() or not FAKE:
            shutil.copy2(f, KEEP / f.name)
    (KEEP / "resume_meta.json").write_text(json.dumps({
        "fold": FOLD, "trainer": TRAINER, "config": CONFIG, "epoch": STOP_EPOCH, "train_cases": sorted(TRAIN),
        "held_out": sorted(HELD_OUT), "nnunetv2": NNUNET_VERSION}, indent=2), encoding="utf-8")
logs = sorted(tdir.glob("training_log_*.txt"))
txt = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in logs)
ep = [float(x) for x in re.findall(r"Epoch time: ([\d.]+) s", txt)]
for f in list(logs) + [tdir / "progress.png", tdir / "debug.json", tdir.parent / "plans.json", tdir.parent / "dataset.json",
                       tdir.parent / "dataset_fingerprint.json"]:
    if f.exists():
        shutil.copy2(f, OUT / "meta" / f.name)
summary = {"fold": FOLD, "trainer": TRAINER, "config": CONFIG, "dataset": DS, "mode": "all", "part": PART, "stop_epoch": STOP_EPOCH,
           "checkpoint": "latest" if PART == 1 else "final",
           "versions": versions, "n_train": len(TRAIN), "train_cases": sorted(TRAIN), "held_out": sorted(HELD_OUT),
           "n_preds": len(vols), "epochs_done": len(ep), "epoch_s_median": float(np.median(ep)) if ep else None,
           "epoch_s_max": max(ep) if ep else None, **t, "total_s": round(time.time() - T0, 1),
           "empty_organs": {c: [k + 1 for k, v in enumerate(vv) if v == 0] for c, vv in vols.items() if 0 in vv},
           "status": ("part1_complete" if PART == 1 else "complete" if len(vols) == len(HELD_OUT) else "incomplete"),
           "fake": FAKE}
(OUT / "nnunet_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
for d in (RAW, PRE, praw, RES):                    # large folders : not kept in the notebook output
    shutil.rmtree(d, ignore_errors=True)
print({k: v for k, v in summary.items() if k not in ("train_cases", "held_out")}, flush=True)
print(f"DONE in {(time.time() - T0) / 3600:.2f} h", flush=True)
