# -*- coding: utf-8 -*-
"""Which diagnostic MRI examinations show the whole lungs ? (01/12/2026)

For each of the 115 patients : does a lung label touch a face of the image volume, and what is the cranio-caudal extent
of the lungs. Output : tables/lung_coverage_v5_per_case.csv (per-case file, not versioned) and a printed summary.
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
rows = []
for d in sorted((ROOT / "data_6oar").iterdir()):
    f = d / "label.nii.gz"
    if not f.exists():
        continue
    lab = nib.as_closest_canonical(nib.load(str(f)))
    L = np.asarray(lab.dataobj).astype(np.uint8)
    zooms = lab.header.get_zooms()[:3]
    lungs = (L == 1) | (L == 2)
    if not lungs.any():
        continue
    idx = np.nonzero(lungs)
    touch = {ax: bool(idx[k].min() == 0 or idx[k].max() == L.shape[k] - 1) for k, ax in enumerate("xyz")}
    rows.append({"patient_id": d.name, "touch_x": touch["x"], "touch_y": touch["y"], "touch_z": touch["z"],
                 "lungs_complete": not any(touch.values()),
                 "lung_height_mm": float((idx[2].max() - idx[2].min() + 1) * zooms[2]),
                 "fov_z_mm": float(L.shape[2] * zooms[2]), "slice_mm": float(zooms[2])})
t = pd.DataFrame(rows)
(HERE / "tables").mkdir(exist_ok=True)
t.to_csv(HERE / "tables" / "lung_coverage_v5_per_case.csv", index=False)
print("patients :", len(t), "| lungs entirely inside the image :", int(t.lungs_complete.sum()),
      "| touching in x, y, z :", int(t.touch_x.sum()), int(t.touch_y.sum()), int(t.touch_z.sum()))
print("lung height (mm), all :", t.lung_height_mm.describe().round(0).to_dict())
print("lung height (mm), complete lungs :", t[t.lungs_complete].lung_height_mm.round(0).tolist())
print("not touching in z (cranio-caudal) :", int((~t.touch_z).sum()), "| height >= 200 mm :", int((t.lung_height_mm >= 200).sum()))
