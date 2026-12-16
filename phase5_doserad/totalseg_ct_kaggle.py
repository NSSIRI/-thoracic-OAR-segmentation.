# -*- coding: utf-8 -*-
"""Silver-standard 6-OAR reference for the DoseRAD2026 thoracic MR-Linac MRIs, from the registered planning CTs.

For each <case>_ct.nii(.gz) (CT deformably registered to the 0.35 T MRI by the DoseRAD organisers, same 2 mm grid):
TotalSegmentator (task "total", CT, GPU, --roi_subset of the 9 needed structures), then merge into the project's labels:
1 left lung (upper + lower lobes), 2 right lung (upper + middle + lower), 3 heart, 4 oesophagus, 5 spinal cord, 6 aorta.
A voxel claimed by several structures keeps the first label in this order (overlaps are counted and reported).
The label is written on the CT grid (= MRI grid): <case>_label6.nii.gz. This is a SILVER standard (automatic CT
segmentation + CT-to-MRI registration error), not manual ground truth.

Outputs (OUT): labels/<case>_label6.nii.gz, volumes.csv (mL per OAR, overlaps), run_info.json (versions, timings).
Data licence: CC BY-NC 4.0 (Xiao et al., DoseRAD2026, doi:10.5281/zenodo.19347848).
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
OUT = Path(os.environ.get("TS_OUT", "/kaggle/working/totalseg_ct"))
TS_VERSION = os.environ.get("TS_VERSION", "2.18.0")       # same version as the local test
MAX_CASES = int(os.environ["TS_MAX_CASES"]) if os.environ.get("TS_MAX_CASES") else None
GROUPS = {1: ["lung_upper_lobe_left", "lung_lower_lobe_left"],
          2: ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"],
          3: ["heart"], 4: ["esophagus"], 5: ["spinal_cord"], 6: ["aorta"]}
NAMES = {1: "poumon_g", 2: "poumon_d", 3: "coeur", 4: "oesophage", 5: "moelle", 6: "aorte"}
ROI = [s for v in GROUPS.values() for s in v]
(OUT / "labels").mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log_error(msg):
    print(f"[ERROR] {msg}", flush=True)
    with open(OUT / "errors.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


print("[1] Installing TotalSegmentator", TS_VERSION, flush=True)
if subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"TotalSegmentator=={TS_VERSION}"]).returncode != 0:
    raise SystemExit("TotalSegmentator installation impossible (Internet enabled?)")
import nibabel as nib     # noqa: E402
import numpy as np        # noqa: E402
import torch              # noqa: E402
from totalsegmentator.python_api import totalsegmentator   # noqa: E402

DEVICE = "gpu" if torch.cuda.is_available() else "cpu"
print(f"[2] {DEVICE} {torch.cuda.get_device_name(0) if DEVICE == 'gpu' else ''} | torch {torch.__version__}", flush=True)

cases = {}
for p in INPUT_ROOT.rglob("1THB*_ct.nii*"):
    m = re.fullmatch(r"(1THB\d{3})_ct\.nii(\.gz)?", p.name)
    if m:
        cases.setdefault(m.group(1), p)
cases = sorted(cases.items())[:MAX_CASES] if MAX_CASES else sorted(cases.items())
print(f"[3] {len(cases)} CT scans", flush=True)
if not cases:
    raise SystemExit("no <case>_ct.nii(.gz): add the dataset doserad2026-thorax-ct")

rows, times = [], {}
for i, (cid, path) in enumerate(cases, 1):
    t = time.time()
    try:
        tmp = OUT / "tmp" / cid
        img = nib.load(str(path))
        totalsegmentator(img, str(tmp), task="total", roi_subset=ROI, device=DEVICE, quiet=True)
        lab = np.zeros(img.shape[:3], np.uint8)
        overl = {}
        for k, structs in GROUPS.items():
            m = np.zeros(img.shape[:3], bool)
            for s in structs:
                f = tmp / f"{s}.nii.gz"
                if not f.exists():
                    raise FileNotFoundError(f"{s} missing")
                sm = nib.load(str(f))
                assert sm.shape[:3] == img.shape[:3] and np.allclose(sm.affine, img.affine, atol=1e-3), s
                m |= np.asarray(sm.dataobj) > 0
            overl[NAMES[k]] = int((m & (lab > 0)).sum())
            lab[m & (lab == 0)] = k
        nib.save(nib.Nifti1Image(lab, img.affine), str(OUT / "labels" / f"{cid}_label6.nii.gz"))
        vox_ml = abs(np.linalg.det(img.affine[:3, :3])) / 1000
        for k, n in NAMES.items():
            rows.append({"case": cid, "organ": n, "volume_ml": float((lab == k).sum() * vox_ml),
                         "empty": int(not (lab == k).any()), "overlap_voxels_lost": overl[n]})
        shutil.rmtree(tmp, ignore_errors=True)
        times[cid] = round(time.time() - t, 1)
        print(f"  [{i}/{len(cases)}] {cid} {times[cid]} s", flush=True)
    except Exception as e:
        log_error(f"{cid} : {e}\n{traceback.format_exc()}")

with open(OUT / "volumes.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["case", "organ", "volume_ml", "empty", "overlap_voxels_lost"])
    w.writeheader()
    w.writerows(rows)
import importlib.metadata as md   # noqa: E402
(OUT / "run_info.json").write_text(json.dumps({
    "totalsegmentator": md.version("TotalSegmentator"), "nnunetv2": md.version("nnunetv2"), "torch": torch.__version__,
    "device": DEVICE, "gpu": torch.cuda.get_device_name(0) if DEVICE == "gpu" else None, "task": "total",
    "roi_subset": ROI, "groups": {NAMES[k]: v for k, v in GROUPS.items()}, "n_cases": len(cases),
    "n_labels_written": len(list((OUT / "labels").glob("*_label6.nii.gz"))), "seconds_per_case": times,
    "total_seconds": round(time.time() - T0, 1)}, indent=2), encoding="utf-8")
print(f"DONE in {(time.time() - T0) / 60:.1f} min -> {OUT}", flush=True)
