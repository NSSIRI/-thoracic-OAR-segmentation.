# -*- coding: utf-8 -*-
"""Diagnostic of the errors of the converged SegResNet (phase 6, five-model ensemble) on the 39 MR-Linac cases, against
the silver reference of phase 5, before any MR-Linac adaptation (no GPU, nothing is trained).

For each case and OAR, the reference is cut into three equal parts along its cranio-caudal extent (superior / middle /
inferior third, world coordinates) ; in each third : reference and predicted volumes inside the third, recall (part of
the reference covered by the prediction) and precision (part of the prediction inside the reference). Predictions are
resampled to the reference grid by nearest neighbour, as in phase6_segresnet_opt/doserad/eval_doserad_opt.py.
Also : cranio-caudal extent of the reference and of the prediction (mm), and the same reference volumes in the training
cohort (TotalSegmentator MRI labels, 115 patients) for comparison of coverage.

Writes phase8_mrlinac/tables/D1_per_case_third.csv (per case : DoseRAD-derived, local only) and D2_summary.csv.

    .venv\\Scripts\\python.exe phase8_mrlinac/diagnostic_mrlinac.py
"""
import gzip
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
from nibabel.processing import resample_from_to

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
REF = ROOT / "results/phase5_doserad/totalseg_ct/totalseg_ct/labels"
ZIP = ROOT / "results/phase6_segresnet_opt/doserad_full5/doserad_opt/predictions.zip"
ORGANS = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]


def main():
    rows = []
    with zipfile.ZipFile(ZIP) as z:
        cases = sorted({n.split("/")[1] for n in z.namelist() if n.endswith("pred_opt_ls_ensall.nii.gz")})
        for c in cases:
            ref = nib.load(str(REF / f"{c}_label6.nii.gz"))
            G = np.asarray(ref.dataobj).astype(np.uint8)
            p = nib.Nifti1Image.from_bytes(gzip.decompress(z.read(f"cases/{c}/pred_opt_ls_ensall.nii.gz")))
            P = np.asarray(resample_from_to(p, (G.shape, ref.affine), order=0, cval=0).dataobj).astype(np.uint8)
            A = ref.affine
            cc = int(np.argmax(np.abs(A[2, :3]) / np.linalg.norm(A[:3, :3], axis=0)))   # voxel axis ~ world z
            zmm = A[2, cc] * np.arange(G.shape[cc])                                        # world z (RAS : + = superior)
            vox_ml = abs(np.linalg.det(A[:3, :3])) / 1000
            for k, o in enumerate(ORGANS, start=1):
                g, q = np.moveaxis(G == k, cc, -1), np.moveaxis(P == k, cc, -1)
                gz, qz = g.any((0, 1)), q.any((0, 1))
                if not gz.any():
                    continue
                zg = zmm[gz]
                lo, hi = zg.min(), zg.max()
                edges = np.linspace(lo, hi, 4)
                row = {"case": c, "organ": o, "ref_extent_mm": hi - lo + abs(A[2, cc]),
                       "pred_extent_mm": (zmm[qz].max() - zmm[qz].min() + abs(A[2, cc])) if qz.any() else 0.0}
                for name, (a, b) in zip(("inferior", "middle", "superior"), zip(edges[:-1], edges[1:])):
                    sl = (zmm >= a - 1e-6) & (zmm <= b + 1e-6)
                    gs, qs = g[..., sl], q[..., sl]
                    tp = np.logical_and(gs, qs).sum()
                    row.update({f"ref_ml_{name}": gs.sum() * vox_ml, f"pred_ml_{name}": qs.sum() * vox_ml,
                                f"recall_{name}": tp / gs.sum() if gs.sum() else np.nan,
                                f"precision_{name}": tp / qs.sum() if qs.sum() else np.nan})
                # prediction above / below the reference extent
                row["pred_ml_above_ref"] = q[..., zmm > hi + 1e-6].sum() * vox_ml
                row["pred_ml_below_ref"] = q[..., zmm < lo - 1e-6].sum() * vox_ml
                # boundary-offset test (EXPLORATORY, computed on the test cases : never a method) : DSC of the
                # prediction dilated / eroded by one voxel (2 mm on the MR-Linac grid), 6-connectivity
                gg, qq = G == k, P == k
                for name, arr in (("dsc", qq), ("dsc_dilate1", ndi.binary_dilation(qq)),
                                  ("dsc_erode1", ndi.binary_erosion(qq))):
                    s = gg.sum() + arr.sum()
                    row[name] = 2 * np.logical_and(gg, arr).sum() / s if s else np.nan
                rows.append(row)
            print(c, flush=True)
    d = pd.DataFrame(rows)
    (HERE / "tables").mkdir(exist_ok=True)
    d.to_csv(HERE / "tables" / "D1_per_case_third.csv", index=False)
    med = d.groupby("organ").median(numeric_only=True).loc[ORGANS]
    cols = ["ref_extent_mm", "pred_extent_mm"] + [f"{m}_{t}" for m in ("recall", "precision") for t in
                                                  ("superior", "middle", "inferior")] + \
        ["pred_ml_above_ref", "pred_ml_below_ref", "dsc", "dsc_dilate1", "dsc_erode1"]
    med[cols].round(3).to_csv(HERE / "tables" / "D2_summary.csv")
    pd.set_option("display.width", 250)
    print(med[cols].round(3).to_string())


if __name__ == "__main__":
    main()
