# -*- coding: utf-8 -*-
"""Converts the 39 DoseRAD2026 thoracic MRIs (data_doserad2026/thorax/<case>/mr.mha) to NIfTI for a PRIVATE Kaggle
dataset (no upload here). Geometry kept by SimpleITK (MetaImage LPS -> NIfTI). Checks: file sizes against the sizes
listed by Hugging Face (data_doserad2026/expected_sizes.txt), round-trip of voxels and geometry.

    .venv\\Scripts\\python.exe -I phase5_doserad/prepare_dataset.py <owner>
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data_doserad2026" / "thorax"
OWNER = sys.argv[1] if len(sys.argv) > 1 else "kaggle_account"
SLUG = "doserad2026-thorax-mr"
DST = Path(__file__).resolve().parent / f"_dataset_{OWNER}"
DST.mkdir(exist_ok=True)
exp = dict(line.split() for line in (ROOT / "data_doserad2026" / "expected_sizes.txt").read_text().split("\n") if line.strip())
cases = sorted(p.name for p in SRC.iterdir() if p.is_dir())
assert len(cases) == 39 and all(c.startswith("1THB") for c in cases), cases
for c in cases:
    f = SRC / c / "mr.mha"
    assert f.stat().st_size == int(exp[c]), (c, f.stat().st_size, exp[c])
    im = sitk.ReadImage(str(f))
    out = DST / f"{c}_mr.nii.gz"          # flat files (Kaggle datasets: no subfolders)
    if not out.exists():
        sitk.WriteImage(im, str(out), useCompression=True)
    back = sitk.ReadImage(str(out))
    assert np.array_equal(sitk.GetArrayViewFromImage(im), sitk.GetArrayViewFromImage(back)), c
    assert np.allclose(im.GetDirection(), back.GetDirection(), atol=1e-6) and np.allclose(im.GetOrigin(), back.GetOrigin(), atol=1e-3)
    assert np.allclose(im.GetSpacing(), back.GetSpacing(), atol=1e-6)
(DST / "dataset-metadata.json").write_text(json.dumps({
    "title": SLUG, "id": f"{OWNER}/{SLUG}", "licenses": [{"name": "CC-BY-NC-4.0"}],
    "description": "39 thoracic planning MRIs (0.35 T MR-Linac, bSSFP; photon subset resampled to 2 mm) from the public "
                   "training set of the DoseRAD2026 Grand Challenge dataset, converted from .mha to .nii.gz. Source: Xiao F, "
                   "Delopoulos N, Wahl N, et al. DoseRAD2026 Grand Challenge dataset (v1.0). Zenodo, 2026. "
                   "doi:10.5281/zenodo.19347848 (https://huggingface.co/datasets/LMUK-RADONC-PHYS-RES/DoseRAD2026). "
                   "Licence CC BY-NC 4.0. Private copy for non-commercial research (qualitative segmentation test)."},
    indent=2), encoding="utf-8")
print(f"{len(cases)} cases -> {DST}")
