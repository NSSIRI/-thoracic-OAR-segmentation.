# -*- coding: utf-8 -*-
"""Public TotalSegmentator MRI model (task "total_mr") applied as is to the 39 DoseRAD2026 thoracic MR-Linac MRIs.

Control experiment of PROTOCOLE_TOTALSEG_MR.md (01/12/2026). No training. For each <case>_mr.nii(.gz) : TotalSegmentator
2.18.0, task total_mr, default resolution, GPU ; the six structures are merged into the project's labels (1 left lung,
2 right lung, 3 heart, 4 oesophagus, 5 spinal cord, 6 aorta ; first label wins on overlaps), on the MRI grid.
The run stops before any prediction if one of the six classes is missing from total_mr.

Outputs (OUT) : preds/<case>_pred_totalmr.nii.gz, volumes.csv, run_info.json, errors.log.
Data licence : CC BY-NC 4.0 (Xiao et al., DoseRAD2026, doi:10.5281/zenodo.19347848).
"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

INPUT_ROOT = Path(os.environ.get("TS_INPUT_ROOT", "/kaggle/input"))
OUT = Path(os.environ.get("TS_OUT", "/kaggle/working/totalseg_mr"))
TS_VERSION = os.environ.get("TS_VERSION", "2.18.0")       # version that produced the CT-derived reference
MAX_CASES = int(os.environ["TS_MAX_CASES"]) if os.environ.get("TS_MAX_CASES") else None
TASK = "total_mr"
GROUPS = {1: ["lung_left"], 2: ["lung_right"], 3: ["heart"], 4: ["esophagus"], 5: ["spinal_cord"], 6: ["aorta"]}
NAMES = {1: "poumon_g", 2: "poumon_d", 3: "coeur", 4: "oesophage", 5: "moelle", 6: "aorte"}
ROI = [s for v in GROUPS.values() for s in v]
(OUT / "preds").mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log_error(msg):
    print(f"[ERROR] {msg}", flush=True)
    with open(OUT / "errors.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


print("[1] Installation TotalSegmentator", TS_VERSION, flush=True)
if subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"TotalSegmentator=={TS_VERSION}"]).returncode != 0:
    raise SystemExit("TotalSegmentator installation impossible (Internet enabled ?)")
import nibabel as nib     # noqa: E402
import numpy as np        # noqa: E402
import torch              # noqa: E402
from totalsegmentator.map_to_binary import class_map      # noqa: E402
from totalsegmentator.python_api import totalsegmentator   # noqa: E402

available = set(class_map[TASK].values())
missing = [s for s in ROI if s not in available]
if missing:
    log_error(f"classes missing from {TASK} : {missing} ; available classes : {sorted(available)}")
    raise SystemExit("missing class : stop before any prediction (protocol)")
DEVICE = "gpu" if torch.cuda.is_available() else "cpu"
print(f"[2] {DEVICE} {torch.cuda.get_device_name(0) if DEVICE == 'gpu' else ''} | torch {torch.__version__} | "
      f"{len(available)} classes in {TASK}", flush=True)

cases = {}
for p in INPUT_ROOT.rglob("1THB*_mr.nii*"):
    m = re.fullmatch(r"(1THB\d{3})_mr\.nii(\.gz)?", p.name)
    if m:
        cases.setdefault(m.group(1), p)
cases = sorted(cases.items())[:MAX_CASES] if MAX_CASES else sorted(cases.items())
print(f"[3] {len(cases)} MRIs", flush=True)
if not cases:
    raise SystemExit("no <case>_mr.nii(.gz) : add the dataset doserad2026-thorax-mr")


def run(img, tmp, subset):
    kw = {"roi_subset": ROI} if subset else {}
    totalsegmentator(img, str(tmp), task=TASK, device=DEVICE, quiet=True, **kw)


# one mode for all cases : roi_subset if total_mr accepts it, else the full model (written in run_info.json)
SUBSET, first_error = True, None
try:
    run(nib.load(str(cases[0][1])), OUT / "tmp" / "_probe", True)
except Exception as e:                                   # noqa: BLE001
    SUBSET, first_error = False, f"{type(e).__name__}: {e}"
    log_error(f"roi_subset refused for {TASK} ({first_error}) : full model for all cases")
shutil.rmtree(OUT / "tmp" / "_probe", ignore_errors=True)
print(f"[4] mode : {'roi_subset' if SUBSET else 'full model'}", flush=True)

rows, times = [], {}
for i, (cid, path) in enumerate(cases, 1):
    t = time.time()
    try:
        tmp = OUT / "tmp" / cid
        img = nib.load(str(path))
        run(img, tmp, SUBSET)
        lab = np.zeros(img.shape[:3], np.uint8)
        overl = {}
        for k, structs in GROUPS.items():
            m = np.zeros(img.shape[:3], bool)
            for s in structs:
                f = tmp / f"{s}.nii.gz"
                if not f.exists():
                    raise FileNotFoundError(f"{s} absent")
                sm = nib.load(str(f))
                assert sm.shape[:3] == img.shape[:3] and np.allclose(sm.affine, img.affine, atol=1e-3), s
                m |= np.asarray(sm.dataobj) > 0
            overl[NAMES[k]] = int((m & (lab > 0)).sum())
            lab[m & (lab == 0)] = k
        nib.save(nib.Nifti1Image(lab, img.affine), str(OUT / "preds" / f"{cid}_pred_totalmr.nii.gz"))
        vox_ml = abs(np.linalg.det(img.affine[:3, :3])) / 1000
        for k, n in NAMES.items():
            rows.append({"case": cid, "organ": n, "volume_ml": float((lab == k).sum() * vox_ml),
                         "empty": int(not (lab == k).any()), "overlap_voxels_lost": overl[n]})
        shutil.rmtree(tmp, ignore_errors=True)
        times[cid] = round(time.time() - t, 1)
        print(f"  [{i}/{len(cases)}] {cid} {times[cid]} s", flush=True)
    except Exception as e:                               # noqa: BLE001
        log_error(f"{cid} : {e}\n{traceback.format_exc()}")

with open(OUT / "volumes.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["case", "organ", "volume_ml", "empty", "overlap_voxels_lost"])
    w.writeheader()
    w.writerows(rows)
import importlib.metadata as md   # noqa: E402
(OUT / "run_info.json").write_text(json.dumps({
    "totalsegmentator": md.version("TotalSegmentator"), "nnunetv2": md.version("nnunetv2"), "torch": torch.__version__,
    "device": DEVICE, "gpu": torch.cuda.get_device_name(0) if DEVICE == "gpu" else None, "task": TASK,
    "roi_subset_used": SUBSET, "roi_subset_error": first_error, "roi_subset": ROI,
    "groups": {NAMES[k]: v for k, v in GROUPS.items()}, "n_cases": len(cases),
    "n_preds_written": len(list((OUT / "preds").glob("*_pred_totalmr.nii.gz"))), "seconds_per_case": times,
    "total_seconds": round(time.time() - T0, 1)}, indent=2), encoding="utf-8")
shutil.rmtree(OUT / "tmp", ignore_errors=True)
print(f"DONE in {(time.time() - T0) / 60:.1f} min -> {OUT}", flush=True)
