# -*- coding: utf-8 -*-
"""Evaluation and statistics of the public TotalSegmentator MRI model on the 39 MR-Linac cases (PROTOCOLE_TOTALSEG_MR.md).

Written while the notebook was running, before any result was seen. Steps :
  1. packs kaggle_outputs/totalseg_mr/preds/<case>_pred_totalmr.nii.gz into the layout read by the shared evaluation
     (cases/<case>/pred_totalmr_ensall.nii.gz) ; a case without output becomes an empty prediction (protocol) ;
  2. runs phase6_segresnet_opt/doserad/eval_doserad_opt.py unchanged (same reference, resampling and metrics as every
     other MR-Linac evaluation) -> tables/totalmr_metrics_long_per_case.csv ;
  3. primary : patient-level mean DSC, public model minus non-adapted five-model ensemble ; secondary : minus adapted
     model ; per-OAR median paired differences with Holm correction ; failures. Same functions as the other analyses
     (stats_doserad_opt.py : boot_ci, wil, holm).
Outputs : tables/TS_summary.json, tables/TS_paired.csv (aggregates) ; per-case files are not versioned.

    .venv\\Scripts\\python.exe phase8_mrlinac/totalseg_mr/analyse_totalseg_mr.py [n_proc]
"""
import gzip
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase6_segresnet_opt" / "doserad"))      # importable by the worker processes
import eval_doserad_opt as ev  # noqa: E402
import stats_doserad_opt as s6  # noqa: E402

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PREDS = HERE / "kaggle_outputs" / "totalseg_mr" / "preds"
OTHERS = ROOT / "phase8_mrlinac" / "scratch_mrlinac" / "b1" / "tables" / "scratch_four_predictions_long_per_case.csv"
ORG = s6.ORG
PUB = "public TotalSegmentator MRI"


def pack():
    refs = sorted(p.name[:7] for p in ev.REF.glob("1THB*_label6.nii.gz"))
    assert len(refs) == 39, len(refs)
    z = HERE / "kaggle_outputs" / "predictions_totalmr.zip"
    missing = []
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zo:
        for cid in refs:
            p = PREDS / f"{cid}_pred_totalmr.nii.gz"
            if p.exists():
                zo.write(p, f"cases/{cid}/pred_totalmr_ensall.nii.gz")
            else:
                missing.append(cid)
                ref = nib.load(str(ev.REF / f"{cid}_label6.nii.gz"))
                empty = nib.Nifti1Image(np.zeros(ref.shape[:3], np.uint8), ref.affine)
                zo.writestr(f"cases/{cid}/pred_totalmr_ensall.nii.gz", gzip.compress(empty.to_bytes()))
    return z, missing


def fails(d):
    thr = d.organ.map(lambda o: 0.5 if o == "oesophage" else 0.7)
    return int(d[(d.dsc < thr) | (d.empty_pred == 1)].case.nunique())


def main():
    nproc = sys.argv[1] if len(sys.argv) > 1 else "4"
    z, missing = pack()
    ev.HERE = HERE
    sys.argv = ["eval", str(z), "totalmr", nproc]
    ev.main()
    src = HERE / "tables" / "totalmr_metrics_long.csv"
    long = HERE / "tables" / "totalmr_metrics_long_per_case.csv"
    src.replace(long)
    new = pd.read_csv(long).assign(model=PUB)
    old = pd.read_csv(OTHERS)
    old = old[old.model != "from scratch"]
    assert set(new.case) == set(old.case) and len(new) == 39 * 6
    info = json.loads((HERE / "kaggle_outputs" / "totalseg_mr" / "run_info.json").read_text(encoding="utf-8"))
    comps = {"primary: minus non-adapted five-model ensemble": "not adapted, 5-model ensemble",
             "secondary: minus adapted": "adapted", "descriptive: minus non-adapted same start": "not adapted, same start"}
    pm_new = new.groupby("case").dsc.mean()
    rows, summary = [], {"n_cases": 39, "cases_without_output": len(missing), "run_info": {k: info[k] for k in
                         ("totalsegmentator", "task", "roi_subset_used", "gpu", "n_preds_written", "total_seconds")},
                         "patient_mean_dsc": {PUB: {"mean": float(pm_new.mean()), "sd": float(pm_new.std(ddof=1)), "median": float(pm_new.median())}},
                         "median_dsc_per_oar": {PUB: new.groupby("organ").dsc.median().reindex(ORG).round(4).to_dict()},
                         "cases_with_failure": {PUB: fails(new)}, "comparisons": {}}
    for label, model in comps.items():
        o = old[old.model == model]
        pm_old = o.groupby("case").dsc.mean().loc[pm_new.index]
        d = (pm_new - pm_old).values
        lo, hi = s6.boot_ci(d, np.mean)
        p, meth = s6.wil(d)
        summary["patient_mean_dsc"][model] = {"mean": float(pm_old.mean())}
        summary["cases_with_failure"][model] = fails(o)
        summary["comparisons"][label] = {"mean_diff": float(d.mean()), "ci95_lo": lo, "ci95_hi": hi, "p_wilcoxon": p, "p_method": meth,
                                         "n_better": int((d > 1e-9).sum()), "n_worse": int((d < -1e-9).sum())}
        per, ps = [], []
        for org in ORG:
            a = new[new.organ == org].set_index("case").dsc
            b = o[o.organ == org].set_index("case").dsc.loc[a.index]
            dd = (a - b).values
            l2, h2 = s6.boot_ci(dd, np.median)
            pv, _ = s6.wil(dd)
            ps.append(pv)
            per.append({"comparison": label, "organ": org, "median_public": float(a.median()), "median_other": float(b.median()),
                        "median_diff": float(np.median(dd)), "ci95_lo": l2, "ci95_hi": h2, "p_wilcoxon": pv,
                        "n_better": int((dd > 1e-9).sum()), "n_worse": int((dd < -1e-9).sum())})
        for r, ph in zip(per, s6.holm(ps)):
            r["p_holm"] = float(ph)
        rows += per
    pd.DataFrame(rows).to_csv(HERE / "tables" / "TS_paired.csv", index=False)
    (HERE / "tables" / "TS_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(pd.DataFrame(rows)[["comparison", "organ", "median_public", "median_other", "median_diff", "ci95_lo", "ci95_hi", "p_holm"]].round(4).to_string())


if __name__ == "__main__":
    main()
