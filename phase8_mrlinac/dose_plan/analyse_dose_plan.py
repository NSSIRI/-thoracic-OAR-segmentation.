# -*- coding: utf-8 -*-
"""Local analysis of experiment P (PROTOCOLE_DOSE_PLAN.md). Written on 06/12/2026 while the 39-case notebook was running,
before its outputs were fetched, and tested on synthetic tables only.

  primary  (planning effect) : the plans optimised on the adapted / not-adapted contours are compared with the plan
           optimised on the reference contours, all evaluated with the REFERENCE contours ; per case, mean over the six
           OAR of the absolute difference of mean dose (Gy) ; adapted versus not adapted, paired (bootstrap 95 % CI,
           Wilcoxon). Sensitivity : target thresholds 0.7 and 0.9, b x 4.
  secondary (evaluation effect) : plan optimised on the reference ; indices computed with each contour set.
  descriptive : per OAR (Dmean, D2 %), clinical indices, nominal thresholds crossed, target coverage, OAR whose
           reference Dmean is at least 5 Gy.
Outputs : tables/P_summary.json, P_primary.csv, P_per_oar.csv, P_clinical.csv, P_target.csv (aggregates only).

    .venv\\Scripts\\python.exe phase8_mrlinac/dose_plan/analyse_dose_plan.py [--dir DIR] [--out DIR] [--n 39]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase6_segresnet_opt" / "doserad"))
import stats_doserad_opt as s6  # noqa: E402

ORG = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]
AUTO = ["adapted", "not adapted"]
LUNG = "poumons hors cible"
CLIN = [(LUNG, "dmean", 20.0), (LUNG, "v20", 0.35), (LUNG, "v5", None), ("coeur", "dmean", 26.0), ("coeur", "v30", None),
        ("oesophage", "dmean", 34.0), ("oesophage", "d2", None), ("moelle", "d2", 50.0), ("aorte", "d2", None)]


def paired(x, y):
    """x, y : per-case series (same index) ; returns the statistics of x - y."""
    d = (x - y).dropna().values
    lo, hi = s6.boot_ci(d, np.mean)
    p, meth = s6.wil(d)
    return {"n": int(len(d)), "adapted": float(x.mean()), "not_adapted": float(y.mean()), "diff": float(d.mean()),
            "ci95_lo": lo, "ci95_hi": hi, "p_wilcoxon": p, "p_method": meth,
            "n_adapted_closer": int((d < -1e-9).sum()), "n_adapted_farther": int((d > 1e-9).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE / "kaggle_outputs" / "full" / "dose_plan"))
    ap.add_argument("--out", default=str(HERE / "tables"))
    ap.add_argument("--n", type=int, default=39)
    a = ap.parse_args()
    src, out = Path(a.dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info, m = pd.read_csv(src / "plan_info_per_case.csv"), pd.read_csv(src / "plan_metrics_per_case.csv")
    run = json.loads((src / "run_info.json").read_text(encoding="utf-8"))
    assert not (src / "errors.log").exists(), "errors.log present : no analysis"
    assert info.case.nunique() == a.n == run["n_cases_done"] and (info.status == "ok").all(), info.status.value_counts()
    thr0 = run["thresholds"][0]
    sens = f", b x {run['b_sens']:g}"

    def planning(thr, suffix=""):
        """per case : mean over the six OAR of |Dmean(plan on X) - Dmean(plan on reference)|, reference contours."""
        x = m[(m.threshold == thr) & (m.contours == "reference") & m.organ.isin(ORG)]
        w = x.pivot_table(index=["case", "organ"], columns="plan", values="dmean")
        return {s: (w[f"OAR = {s}{suffix}"] - w[f"OAR = reference{suffix}"]).abs() for s in AUTO}, w

    def evaluation(thr):
        x = m[(m.threshold == thr) & (m.plan == "OAR = reference") & m.organ.isin(ORG)]
        w = x.pivot_table(index=["case", "organ"], columns="contours", values="dmean")
        return {s: (w[s] - w["reference"]).abs() for s in AUTO}, w

    rows = []
    for name, (err, _) in [("primary : planning effect", planning(thr0)),
                           *[(f"sensitivity : planning effect, threshold {t:g}", planning(t)) for t in run["thresholds"][1:]],
                           (f"sensitivity : planning effect{sens}", planning(thr0, sens)),
                           ("secondary : evaluation effect", evaluation(thr0))]:
        pc = {s: e.groupby("case").mean() for s, e in err.items()}
        assert all(len(v) == a.n for v in pc.values()), name
        rows.append({"analysis": name, **paired(pc["adapted"], pc["not adapted"])})
    prim = pd.DataFrame(rows)
    prim.to_csv(out / "P_primary.csv", index=False)

    # per OAR, both effects, Dmean and D2 %
    per = []
    ref_plan = m[(m.threshold == thr0) & (m.plan == "OAR = reference") & (m.contours == "reference")].set_index(["case", "organ"])
    for effect in ("planning", "evaluation"):
        for metric in ("dmean", "d2"):
            if effect == "planning":
                x = m[(m.threshold == thr0) & (m.contours == "reference")].pivot_table(index=["case", "organ"], columns="plan", values=metric)
                cols, base = {s: f"OAR = {s}" for s in AUTO}, "OAR = reference"
            else:
                x = m[(m.threshold == thr0) & (m.plan == "OAR = reference")].pivot_table(index=["case", "organ"], columns="contours", values=metric)
                cols, base = {s: s for s in AUTO}, "reference"
            for org in ORG + [LUNG]:
                o = x.xs(org, level="organ")
                refd = ref_plan.xs(org, level="organ").dmean
                for s in AUTO:
                    e = (o[cols[s]] - o[base]).abs().dropna()
                    e5 = e[refd.reindex(e.index) >= 5]
                    per.append({"effect": effect, "metric": metric, "organ": org, "contours": s, "n": int(len(e)),
                                "reference_median_gy": float(o[base].median()), "abs_diff_median": float(e.median()),
                                "abs_diff_p95": float(e.quantile(0.95)), "abs_diff_max": float(e.max()),
                                "n_ref_dmean_ge_5gy": int(len(e5)),
                                "abs_diff_median_ref_ge_5gy": float(e5.median()) if len(e5) else np.nan})
    pd.DataFrame(per).to_csv(out / "P_per_oar.csv", index=False)

    # clinical indices of the three plans, reference contours ; nominal thresholds crossed
    clin = []
    x = m[(m.threshold == thr0) & (m.contours == "reference")]
    for org, metric, limit in CLIN:
        w = x[x.organ == org].pivot_table(index="case", columns="plan", values=metric)
        for s in AUTO:
            d = (w[f"OAR = {s}"] - w["OAR = reference"]).dropna()
            r = {"organ": org, "index": metric, "plan": f"OAR = {s}", "reference_plan_median": float(w["OAR = reference"].median()),
                 "diff_median": float(d.median()), "abs_diff_median": float(d.abs().median()), "abs_diff_p95": float(d.abs().quantile(0.95)),
                 "abs_diff_max": float(d.abs().max()), "nominal_limit": limit}
            if limit is not None:
                r["n_reference_plan_above"] = int((w["OAR = reference"] > limit).sum())
                r["n_side_changed"] = int(((w[f"OAR = {s}"] > limit) != (w["OAR = reference"] > limit)).sum())
            clin.append(r)
    pd.DataFrame(clin).to_csv(out / "P_clinical.csv", index=False)

    i0 = info[info.threshold == thr0].assign(d95_rel=lambda t: t.target_d95 / run["prescription_gy"])
    tgt = i0.groupby("plan").agg(d95_rel_median=("d95_rel", "median"), d95_rel_min=("d95_rel", "min"), hi_median=("target_hi", "median"),
                                 weights_median=("n_weights_positive", "median"), normal_dmean_median=("normal_dmean", "median"))
    tgt.to_csv(out / "P_target.csv")
    one = i0[i0.plan == "OAR = reference"]
    summary = {"n_cases": a.n, "a": run["a"], "b": run["b"], "thresholds": run["thresholds"], "prescription_gy": run["prescription_gy"],
               "target_volume_cc_median": float(one.target_voxels.median() * 0.008), "target_volume_cc_min": float(one.target_voxels.min() * 0.008),
               "target_volume_cc_max": float(one.target_voxels.max() * 0.008),
               "target_share_in_reference_oar_median": float(one.target_in_reference_oar.median()),
               "n_pairs_ref_dmean_ge_5gy": int((ref_plan[ref_plan.index.get_level_values("organ").isin(ORG)].dmean >= 5).sum()),
               "analyses": prim.to_dict("records")}
    (out / "P_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(prim.round(4).to_string(index=False))
    print(tgt.round(3).to_string())
    t = pd.DataFrame(per)
    print(t[t.metric == "dmean"].round(3).to_string(index=False))
    print(pd.DataFrame(clin).round(3).to_string(index=False))
    print({k: v for k, v in summary.items() if k != "analyses"})


if __name__ == "__main__":
    main()
