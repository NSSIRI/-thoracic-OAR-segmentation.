# -*- coding: utf-8 -*-
"""Local analysis of experiment P2 (PROTOCOLE_DOSE_PLAN_PTV.md). Written on 14/12/2026 while the 39-case notebook was
running, before its outputs were fetched ; checked for execution only on the 3-case pilot (output not displayed).

  primary : as experiment P (planning effect, reference contours, mean over the six OAR of |Dmean difference| in Gy,
            adapted versus not adapted, bootstrap 95 % CI, Wilcoxon), on the cases that have a PTV.
  sensitivity 1 : cases whose reference plan gives D95 >= 0.90 x D50 of the PTV ;  2 : cases with one PTV mask ;  b x 4.
  descriptive : PTV coverage per plan, PTV volume, overlap with the assumed target, per-OAR differences.
Outputs : tables/P2_summary.json, P2_primary.csv, P2_per_oar.csv, P2_target.csv (aggregates only).

    .venv\\Scripts\\python.exe phase8_mrlinac/dose_plan_ptv/analyse_dose_plan_ptv.py [--dir DIR] [--out DIR] [--n 39] [--quiet]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dose_plan"))
import analyse_dose_plan as P  # noqa: E402

ORG, AUTO = P.ORG, P.AUTO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE / "kaggle_outputs" / "full" / "dose_plan_ptv"))
    ap.add_argument("--out", default=str(HERE / "tables"))
    ap.add_argument("--n", type=int, default=39)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    src, out = Path(a.dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info, m = pd.read_csv(src / "plan_info_per_case.csv"), pd.read_csv(src / "plan_metrics_per_case.csv")
    run = json.loads((src / "run_info.json").read_text(encoding="utf-8"))
    assert not (src / "errors.log").exists(), "errors.log present : no analysis"
    assert info.case.nunique() == a.n == run["n_cases_done"], (info.case.nunique(), run)
    no_ptv = sorted(info[info.status == "pas de PTV"].case)
    ok = info[info.status == "ok"]
    assert set(info.status) <= {"ok", "pas de PTV"}, info.status.value_counts()
    cases = sorted(ok.case.unique())
    sens = f", b x {run['b_sens']:g}"
    refp = ok[ok.plan == "OAR = reference"].set_index("case")
    cov = refp.target_d95 / run["prescription_gy"]
    sub1 = sorted(cov[cov >= 0.90].index)
    sub2 = sorted(refp[~refp.ptv_names.str.contains("+", regex=False)].index)

    def planning(keep, suffix=""):
        x = m[(m.contours == "reference") & m.organ.isin(ORG) & m.case.isin(keep)]
        w = x.pivot_table(index=["case", "organ"], columns="plan", values="dmean")
        pc = {s: (w[f"OAR = {s}{suffix}"] - w[f"OAR = reference{suffix}"]).abs().groupby("case").mean() for s in AUTO}
        assert all(len(v) == len(keep) for v in pc.values())
        return P.paired(pc["adapted"], pc["not adapted"])

    rows = [{"analysis": "primary : planning effect, cases with a PTV", **planning(cases)},
            {"analysis": f"sensitivity : planning effect{sens}", **planning(cases, sens)}]
    for name, keep in (("sensitivity 1 : reference plan D95 >= 0.90 x D50", sub1), ("sensitivity 2 : one PTV mask", sub2)):
        rows.append({"analysis": name, **planning(keep)} if len(keep) >= 6 else {"analysis": name, "n": len(keep)})
    prim = pd.DataFrame(rows)
    prim.to_csv(out / "P2_primary.csv", index=False)

    per = []
    x = m[(m.contours == "reference") & m.case.isin(cases)].pivot_table(index=["case", "organ"], columns="plan", values="dmean")
    for org in ORG + [P.LUNG]:
        o = x.xs(org, level="organ")
        for s in AUTO:
            e = (o[f"OAR = {s}"] - o["OAR = reference"]).abs().dropna()
            per.append({"organ": org, "contours": s, "n": int(len(e)), "reference_plan_dmean_median_gy": float(o["OAR = reference"].median()),
                        "abs_diff_median": float(e.median()), "abs_diff_p95": float(e.quantile(0.95)), "abs_diff_max": float(e.max())})
    pd.DataFrame(per).to_csv(out / "P2_per_oar.csv", index=False)

    i0 = ok.assign(d95_rel=lambda t: t.target_d95 / run["prescription_gy"])
    tgt = i0.groupby("plan").agg(n=("case", "nunique"), d95_rel_median=("d95_rel", "median"), d95_rel_min=("d95_rel", "min"),
                                 d95_rel_max=("d95_rel", "max"), hi_median=("target_hi", "median"),
                                 weights_median=("n_weights_positive", "median"), normal_dmean_median=("normal_dmean", "median"))
    tgt.to_csv(out / "P2_target.csv")
    S = {"n_cases": a.n, "n_with_ptv": len(cases), "n_without_ptv": len(no_ptv), "a": run["a"], "b": run["b"],
         "prescription_gy": run["prescription_gy"], "ptv_cc_median": float(refp.target_voxels.median() * 0.008),
         "ptv_cc_range": [float(refp.target_voxels.min() * 0.008), float(refp.target_voxels.max() * 0.008)],
         "ptv_dsc_assumed_median": float(refp.ptv_dsc_assumed.median()),
         "ptv_dsc_assumed_range": [float(refp.ptv_dsc_assumed.min()), float(refp.ptv_dsc_assumed.max())],
         "ptv_share_in_reference_oar_median": float(refp.target_in_reference_oar.median()),
         "reference_plan_d95_rel_median": float(cov.median()), "reference_plan_d95_rel_range": [float(cov.min()), float(cov.max())],
         "n_reference_plan_d95_ge_0.90": len(sub1), "n_one_ptv_mask": len(sub2), "total_seconds": run["total_seconds"],
         "analyses": prim.to_dict("records")}
    (out / "P2_summary.json").write_text(json.dumps(S, indent=1, default=float), encoding="utf-8", newline="\n")
    if not a.quiet:
        pd.set_option("display.width", 250)
        print(prim.round(4).to_string(index=False))
        print(tgt.round(3).to_string())
        print(pd.DataFrame(per).round(3).to_string(index=False))
        print({k: v for k, v in S.items() if k != "analyses"})


if __name__ == "__main__":
    main()
