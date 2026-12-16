# -*- coding: utf-8 -*-
"""OAR dose metrics with automatic versus reference contours (PROTOCOLE_DOSE_OAR.md). Written while the summing notebook
was running, before any dose map was read.

Dose : central arc (isocentre of the plan), sum of its 180 segments with equal weights, in % of its maximum ; sensitivity :
sum of the three arcs. Contours : CT-derived reference, adapted model, starting model without adaptation, public
TotalSegmentator MRI model, all on the native 2 mm grid of the reference (predictions resampled by nearest neighbour, as in
the evaluation). Metrics per OAR : mean dose (Dmean) and near-maximum dose (D2%).
Difference : automatic contour minus reference contour, in percentage points of the maximum dose.
Outputs : tables/D_summary.json, tables/D_per_oar.csv (aggregates) ; tables/dose_metrics_per_case.csv (not versioned).

    .venv\\Scripts\\python.exe phase8_mrlinac/dose_oar/analyse_dose_oar.py
"""
import gzip
import json
import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from nibabel.processing import resample_from_to

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase6_segresnet_opt" / "doserad"))
import stats_doserad_opt as s6  # noqa: E402

SUMS = HERE / "kaggle_outputs" / "dose_oar" / "sums"
INFO = pd.read_csv(HERE / "kaggle_outputs" / "dose_oar" / "dose_info.csv", dtype={"central_beam": str})
REFD = ROOT / "results/phase5_doserad/totalseg_ct/totalseg_ct/labels"
ZNA = ROOT / "results/phase6_segresnet_opt/doserad_full5/doserad_opt/predictions.zip"
ZAD = ROOT / "results/phase8_mrlinac/mrlinac-ft-ft5/predictions_all_folds.zip"
PUB = ROOT / "phase8_mrlinac/totalseg_mr/kaggle_outputs/totalseg_mr/preds"
FOLD = pd.read_csv(ROOT / "phase8_mrlinac/scratch_mrlinac/b1/tables/scratch_four_predictions_long_per_case.csv").drop_duplicates("case").set_index("case").mr_fold
ORG = s6.ORG                                                   # label k = ORG[k - 1]
MODELS = ["adapted", "not adapted, same start", "public TotalSegmentator MRI"]


def dose_on(ref, path):
    """Dose map (MetaImage, LPS) brought to the grid of the reference label (NIfTI, RAS) in world coordinates."""
    img = sitk.ReadImage(str(path))
    a = np.transpose(sitk.GetArrayFromImage(img).astype(np.float32), (2, 1, 0))
    aff = np.eye(4)
    aff[:3, :3] = np.array(img.GetDirection()).reshape(3, 3) * np.array(img.GetSpacing())
    aff[:3, 3] = img.GetOrigin()
    aff[:2] *= -1                                               # LPS -> RAS
    d = nib.Nifti1Image(a, aff)
    same = a.shape == ref.shape[:3] and np.allclose(aff, ref.affine, atol=1e-2)
    out = a if same else np.asarray(resample_from_to(d, (ref.shape[:3], ref.affine), order=1, cval=0).dataobj)
    return out.astype(np.float64), bool(same)


def from_zip(zp, name, ref):
    with zipfile.ZipFile(zp) as z:
        q = nib.Nifti1Image.from_bytes(gzip.decompress(z.read(name)))
    return np.asarray(resample_from_to(q, (ref.shape[:3], ref.affine), order=0, cval=0).dataobj).astype(np.uint8)


def metrics(D, mask):
    v = D[mask]
    return (float(v.mean()), float(np.percentile(v, 98))) if v.size else (np.nan, np.nan)


rows, same_grid = [], []
assert len(INFO) == 39 and (INFO.n_segments == 540).all() and INFO.central_beam.notna().all(), INFO[["case", "n_segments", "central_beam"]]
for _, r in INFO.iterrows():
    case = r.case
    ref = nib.load(str(REFD / f"{case}_label6.nii.gz"))
    G = np.asarray(ref.dataobj).astype(np.uint8)
    pub = nib.load(str(PUB / f"{case}_pred_totalmr.nii.gz"))
    labels = {"reference": G, "adapted": from_zip(ZAD, f"cases/{case}/pred_ft_ls_ensall.nii.gz", ref),
              "not adapted, same start": from_zip(ZNA, f"cases/{case}/pred_opt_ls_fold{int(FOLD[case])}.nii.gz", ref),
              "public TotalSegmentator MRI": np.asarray(resample_from_to(pub, (ref.shape[:3], ref.affine), order=0, cval=0).dataobj).astype(np.uint8)}
    for dose_name, f in (("central arc", SUMS / f"{case}_dose_B{r.central_beam}.mha"), ("three arcs", SUMS / f"{case}_dose_total.mha")):
        D, same = dose_on(ref, f)
        same_grid.append(same)
        assert D.max() > 0, (case, dose_name)
        D = 100.0 * D / D.max()
        for k, org in enumerate(ORG, start=1):
            for model, L in labels.items():
                dm, d2 = metrics(D, L == k)
                rows.append({"case": case, "dose": dose_name, "organ": org, "contour": model, "dmean": dm, "d2": d2, "voxels": int((L == k).sum())})
d = pd.DataFrame(rows)
(HERE / "tables").mkdir(exist_ok=True)
d.to_csv(HERE / "tables" / "dose_metrics_per_case.csv", index=False)

w = d.pivot_table(index=["dose", "case", "organ"], columns="contour", values=["dmean", "d2"])
out, per_oar = {"n_cases": 39, "dose_on_reference_grid_without_resampling": f"{sum(same_grid)}/{len(same_grid)}", "weights": "equal",
                "empty_contours": {m: int(d[(d.contour == m) & (d.voxels == 0) & (d.dose == "central arc")].shape[0]) for m in MODELS}}, []
for dose_name in ("central arc", "three arcs"):
    x = w.loc[dose_name]
    err = {m: (x["dmean"][m] - x["dmean"]["reference"]).abs() for m in MODELS}
    pc = {m: err[m].groupby("case").mean() for m in MODELS}                                  # mean over the six OAR (empty ones skipped)
    diff = (pc["adapted"] - pc["not adapted, same start"]).values
    lo, hi = s6.boot_ci(diff, np.mean)
    p, meth = s6.wil(diff)
    out[dose_name] = {"mean_abs_dmean_error_pp": {m: float(pc[m].mean()) for m in MODELS},
                      "adapted_minus_not_adapted": {"mean": float(diff.mean()), "ci95_lo": lo, "ci95_hi": hi, "p_wilcoxon": p, "p_method": meth,
                                                    "n_smaller_error": int((diff < -1e-9).sum()), "n_larger_error": int((diff > 1e-9).sum())}}
    for org in ORG:
        o = x.xs(org, level="organ")
        refd = o["dmean"]["reference"]
        for m in MODELS:
            for metric in ("dmean", "d2"):
                e = (o[metric][m] - o[metric]["reference"]).abs().dropna()
                e5 = e[refd.loc[e.index] >= 5]
                per_oar.append({"dose": dose_name, "organ": org, "contour": m, "metric": metric, "n": int(len(e)),
                                "reference_median": float(o[metric]["reference"].median()), "abs_diff_median": float(e.median()),
                                "abs_diff_q1": float(e.quantile(0.25)), "abs_diff_q3": float(e.quantile(0.75)), "abs_diff_p95": float(e.quantile(0.95)),
                                "share_within_1pp": float((e <= 1).mean()), "share_within_2pp": float((e <= 2).mean()),
                                "n_ref_dmean_ge_5": int(len(e5)), "abs_diff_median_ref_ge_5": float(e5.median()) if len(e5) else np.nan})
pd.DataFrame(per_oar).to_csv(HERE / "tables" / "D_per_oar.csv", index=False)
(HERE / "tables" / "D_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
t = pd.DataFrame(per_oar)
print(t[(t.dose == "central arc") & (t.metric == "dmean")][["organ", "contour", "reference_median", "abs_diff_median", "abs_diff_p95",
                                                             "share_within_1pp", "n_ref_dmean_ge_5"]].round(3).to_string())
