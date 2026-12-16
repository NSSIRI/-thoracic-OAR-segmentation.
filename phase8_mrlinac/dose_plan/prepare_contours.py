# -*- coding: utf-8 -*-
"""Experiment P - contours of the adapted and not-adapted models on the grid of the reference label, for the private
Kaggle dataset read by dose_plan_kaggle.py. Same files and same resampling (nearest neighbour) as
dose_oar/analyse_dose_oar.py. Writes _contours_dataset/<case>_adapted.nii.gz and <case>_notadapted.nii.gz (git-ignored :
DoseRAD2026, CC BY-NC 4.0) and dataset-metadata.json (private dataset). Nothing is uploaded here.

    .venv\Scripts\python.exe phase8_mrlinac/dose_plan/prepare_contours.py
"""
import gzip
import json
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REFD = ROOT / "results/phase5_doserad/totalseg_ct/totalseg_ct/labels"
ZNA = ROOT / "results/phase6_segresnet_opt/doserad_full5/doserad_opt/predictions.zip"
ZAD = ROOT / "results/phase8_mrlinac/mrlinac-ft-ft5/predictions_all_folds.zip"
FOLD = pd.read_csv(ROOT / "phase8_mrlinac/scratch_mrlinac/b1/tables/scratch_four_predictions_long_per_case.csv"
                   ).drop_duplicates("case").set_index("case").mr_fold
DST = HERE / "_contours_dataset"
OWNER, SLUG = "kaggle_account", "doserad2026-thorax-contours-plan"


def from_zip(zp, name, ref):
    with zipfile.ZipFile(zp) as z:
        q = nib.Nifti1Image.from_bytes(gzip.decompress(z.read(name)))
    return np.asarray(resample_from_to(q, (ref.shape[:3], ref.affine), order=0, cval=0).dataobj).astype(np.uint8)


DST.mkdir(exist_ok=True)
cases = sorted(p.name.split("_label6")[0] for p in REFD.glob("1THB*_label6.nii.gz"))
assert len(cases) == 39, len(cases)
for c in cases:
    ref = nib.load(str(REFD / f"{c}_label6.nii.gz"))
    for suffix, a in (("adapted", from_zip(ZAD, f"cases/{c}/pred_ft_ls_ensall.nii.gz", ref)),
                      ("notadapted", from_zip(ZNA, f"cases/{c}/pred_opt_ls_fold{int(FOLD[c])}.nii.gz", ref))):
        assert a.max() <= 6 and a.shape == ref.shape[:3]
        nib.save(nib.Nifti1Image(a, ref.affine), str(DST / f"{c}_{suffix}.nii.gz"))
(DST / "dataset-metadata.json").write_text(json.dumps({
    "title": SLUG, "id": f"{OWNER}/{SLUG}", "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")
n = sum(f.stat().st_size for f in DST.glob("*.nii.gz"))
print(f"{len(list(DST.glob('*.nii.gz')))} files, {n / 1e6:.1f} MB, in {DST}")
