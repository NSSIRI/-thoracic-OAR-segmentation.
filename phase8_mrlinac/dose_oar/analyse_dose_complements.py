# -*- coding: utf-8 -*-
"""Post hoc complements of the OAR dose comparison (COMPLEMENT_POSTHOC_DOSE_20261202.md, written before this was run).
Reads tables/dose_metrics_per_case.csv only. Outputs (aggregates) : tables/E_complements.json, tables/E_signed_relative_per_oar.csv.

    .venv\\Scripts\\python.exe phase8_mrlinac/dose_oar/analyse_dose_complements.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase6_segresnet_opt" / "doserad"))
import stats_doserad_opt as s6  # noqa: E402

AD, NA, PUB = "adapted", "not adapted, same start", "public TotalSegmentator MRI"
MODELS = [AD, NA, PUB]
d = pd.read_csv(HERE / "tables" / "dose_metrics_per_case.csv")
assert d.case.nunique() == 39 and (d.voxels > 0).all()
w = d.pivot_table(index=["dose", "case", "organ"], columns="contour", values=["dmean", "d2"])


def paired(a, b):
    """a minus b on the cases present in both ; mean, bootstrap CI, Wilcoxon (no test below 10 cases)."""
    idx = a.dropna().index.intersection(b.dropna().index)
    diff = (a.loc[idx] - b.loc[idx]).values
    r = {"n_cases": int(len(diff)), "mean_a": float(a.loc[idx].mean()), "mean_b": float(b.loc[idx].mean()), "mean_diff": float(diff.mean()),
         "n_a_smaller": int((diff < -1e-9).sum()), "n_a_larger": int((diff > 1e-9).sum())}
    if len(diff) >= 10:
        lo, hi = s6.boot_ci(diff, np.mean)
        p, meth = s6.wil(diff)
        r.update({"ci95_lo": float(lo), "ci95_hi": float(hi), "p_wilcoxon": float(p), "p_method": meth})
    return r


out, rows = {"status": "post hoc", "n_cases": 39}, []
for dose_name in ("central arc", "three arcs"):
    x = w.loc[dose_name]
    refd = x["dmean"]["reference"]
    o = out[dose_name] = {}
    for metric in ("dmean", "d2"):
        for thr in (0, 5, 20):
            if metric == "d2" and thr:
                continue
            keep = refd >= thr
            pc = {m: (x[metric][m] - x[metric]["reference"]).abs()[keep].groupby("case").mean() for m in MODELS}
            o[f"{metric}_ref_dmean_ge_{thr}"] = {"n_oar_kept": int(keep.sum()), "adapted_vs_not_adapted": paired(pc[AD], pc[NA]),
                                                 "adapted_vs_public": paired(pc[AD], pc[PUB])}
        for org in x.index.get_level_values("organ").unique():
            q = x.xs(org, level="organ")
            ref, rd = q[metric]["reference"], q["dmean"]["reference"]
            for m in MODELS:
                s = q[metric][m] - ref
                rel = 100 * s.abs() / ref.where(ref > 0)
                rel5 = rel[rd >= 5].dropna()
                rows.append({"dose": dose_name, "organ": org, "contour": m, "metric": metric, "n": int(s.notna().sum()),
                             "signed_median": float(s.median()), "signed_q1": float(s.quantile(0.25)), "signed_q3": float(s.quantile(0.75)),
                             "signed_mean": float(s.mean()), "n_positive": int((s > 1e-9).sum()), "n_negative": int((s < -1e-9).sum()),
                             "rel_abs_median_pct": float(rel.median()), "rel_abs_q1_pct": float(rel.quantile(0.25)), "rel_abs_q3_pct": float(rel.quantile(0.75)),
                             "n_ref_dmean_ge_5": int(len(rel5)), "rel_abs_median_pct_ref_ge_5": float(rel5.median()) if len(rel5) else np.nan,
                             "rel_abs_q3_pct_ref_ge_5": float(rel5.quantile(0.75)) if len(rel5) else np.nan})
t = pd.DataFrame(rows)
t.to_csv(HERE / "tables" / "E_signed_relative_per_oar.csv", index=False)
(HERE / "tables" / "E_complements.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out["central arc"], indent=1))
pd.set_option("display.width", 250)
print(t[t.dose == "central arc"].drop(columns=["dose", "signed_mean", "rel_abs_q1_pct", "signed_q1", "signed_q3"]).round(3).to_string())
print("three arcs:", json.dumps({k: {c: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v[c].items()} for c in ("adapted_vs_not_adapted", "adapted_vs_public")}
                                 for k, v in out["three arcs"].items()}, indent=0))
