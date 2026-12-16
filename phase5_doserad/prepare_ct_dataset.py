# -*- coding: utf-8 -*-
"""Converts the 39 DoseRAD2026 thoracic CTs (deformably registered to the MRI by the challenge organisers, same grid as
mr.mha) to flat NIfTI files <case>_ct.nii.gz for a PRIVATE Kaggle dataset (no upload here).
Checks: sizes against Hugging Face (data_doserad2026/expected_sizes_ct.txt), CT grid == MRI grid, voxel round-trip.

    .venv\\Scripts\\python.exe -I phase5_doserad/prepare_ct_dataset.py <owner>
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data_doserad2026" / "thorax"
OWNER = sys.argv[1] if len(sys.argv) > 1 else "abdelhalimnssiri"
SLUG = "doserad2026-thorax-ct"
DST = Path(__file__).resolve().parent / f"_dataset_ct_{OWNER}"
DST.mkdir(exist_ok=True)
exp = dict(l.split() for l in (ROOT / "data_doserad2026" / "expected_sizes_ct.txt").read_text().splitlines() if l.strip())
cases = sorted(p.name for p in SRC.iterdir() if p.is_dir())
assert len(cases) == 39 and len(exp) == 39
for c in cases:
    f = SRC / c / "ct.mha"
    assert f.stat().st_size == int(exp[c]), (c, f.stat().st_size, exp[c])
    ct, mr = sitk.ReadImage(str(f)), sitk.ReadImage(str(SRC / c / "mr.mha"))
    assert ct.GetSize() == mr.GetSize() and np.allclose(ct.GetSpacing(), mr.GetSpacing()) \
        and np.allclose(ct.GetOrigin(), mr.GetOrigin(), atol=1e-3) and np.allclose(ct.GetDirection(), mr.GetDirection()), c
    out = DST / f"{c}_ct.nii.gz"
    if not out.exists():
        sitk.WriteImage(ct, str(out), useCompression=True)
    back = sitk.ReadImage(str(out))
    assert np.array_equal(sitk.GetArrayViewFromImage(ct), sitk.GetArrayViewFromImage(back)), c
(DST / "dataset-metadata.json").write_text(json.dumps({
    "title": SLUG, "id": f"{OWNER}/{SLUG}", "licenses": [{"name": "CC-BY-NC-4.0"}],
    "description": "39 thoracic planning CTs, deformably registered to the 0.35 T MR-Linac MRI (same 2 mm grid), from the "
                   "public training set of the DoseRAD2026 Grand Challenge dataset, converted from .mha to .nii.gz. Source: "
                   "Xiao F, Delopoulos N, Wahl N, et al. DoseRAD2026 Grand Challenge dataset (v1.0). Zenodo, 2026. "
                   "doi:10.5281/zenodo.19347848. Licence CC BY-NC 4.0. Private copy for non-commercial research "
                   "(silver-standard organ reference with TotalSegmentator CT)."}, indent=2), encoding="utf-8")
print(f"{len(cases)} CT scans -> {DST}")
