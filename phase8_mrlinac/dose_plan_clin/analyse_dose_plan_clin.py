# -*- coding: utf-8 -*-
"""Local analysis of experiment P3 (PROTOCOLE_DOSE_PLAN_CLIN.md). Written on 14/12/2026 before the outputs were fetched.

  primary : contours of evaluation = clinical OAR ; per case, mean over the clinical organs present of
            |Dmean(plan optimised on X) - Dmean(plan optimised on the clinical OAR)|, X = adapted / not adapted ;
            adapted versus not adapted, paired (bootstrap 95 % CI, Wilcoxon ; functions of P).
  sensitivity : b x 4 ; aligned cases (experiment C lung DSC >= 0.90) ; clinical plan D95 >= 0.90 x D50.
  descriptive : per organ ; same criterion with the plan optimised on the CT-derived reference as comparator.
Outputs : tables/P3_summary.json, P3_primary.csv, P3_per_oar.csv, P3_target.csv (aggregates only).
    .venv\\Scripts\\python.exe phase8_mrlinac/dose_plan_clin/analyse_dose_plan_clin.py [--dir DIR] [--out DIR] [--n 39] [--quiet]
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
ALIGN = HERE.parent / "contours_cliniques" / "tables" / "C_extra_per_case.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE / "kaggle_outputs" / "full" / "dose_plan_clin"))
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
    assert set(info.status) <= {"ok", "pas de PTV", "pas d'OAR clinique"}, info.status.value_counts()
    excluded = info[info.status != "ok"].groupby("status").case.nunique().to_dict()
    ok = info[info.status == "ok"]
    cases = sorted(ok.case.unique())
    sens = f", b x {run['b_sens']:g}"
    clinp = ok[ok.plan == "OAR = clinical"].set_index("case")
    cov = clinp.target_d95 / run["prescription_gy"]
    present = clinp.clinical_organs.str.split("+")
    ex = pd.read_csv(ALIGN).set_index("case").lungs_dsc_clin_ref
    sub_al = [c for c in cases if ex.get(c, float("nan")) >= 0.90]
    sub_cov = sorted(cov[cov >= 0.90].index)

    def crit(keep, comp="clinical", suffix="", contours="clinical"):
        x = m[(m.contours == contours) & m.case.isin(keep)]
        x = x[[o in present[c] for c, o in zip(x.case, x.organ)]]
        w = x.pivot_table(index=["case", "organ"], columns="plan", values="dmean")
        pc = {s: (w[f"OAR = {s}{suffix}"] - w[f"OAR = {comp}{suffix}"]).abs().groupby("case").mean() for s in AUTO}
        assert all(len(v) == len(keep) for v in pc.values())
        return P.paired(pc["adapted"], pc["not adapted"])

    rows = [{"analysis": "primary : planning effect, clinical OAR, comparator = clinical plan", **crit(cases)},
            {"analysis": f"sensitivity : b x 4", **crit(cases, suffix=sens)}]
    for name, keep in (("sensitivity : aligned cases (lung DSC >= 0.90, experiment C)", sub_al),
                       ("sensitivity : clinical plan D95 >= 0.90 x D50", sub_cov)):
        rows.append({"analysis": name, **crit(keep)} if len(keep) >= 6 else {"analysis": name, "n": len(keep)})
    rows.append({"analysis": "descriptive : comparator = plan on the CT-derived reference, clinical OAR", **crit(cases, comp="reference")})
    rows.append({"analysis": "descriptive : comparator = plan on the CT-derived reference, reference contours (organs restricted)",
                 **crit(cases, comp="reference", contours="reference")})
    prim = pd.DataFrame(rows)
    prim.to_csv(out / "P3_primary.csv", index=False)

    per = []
    x = m[(m.contours == "clinical") & m.case.isin(cases)].pivot_table(index=["case", "organ"], columns="plan", values="dmean")
    for org in ORG:
        o = x.xs(org, level="organ") if org in x.index.get_level_values("organ") else None
        if o is None:
            continue
        o = o.dropna(subset=["OAR = clinical"])
        for s in AUTO:
            e = (o[f"OAR = {s}"] - o["OAR = clinical"]).abs().dropna()
            per.append({"organ": org, "contours": s, "n": int(len(e)), "clinical_plan_dmean_median_gy": float(o["OAR = clinical"].median()),
                        "abs_diff_median": float(e.median()), "abs_diff_p95": float(e.quantile(0.95)), "abs_diff_max": float(e.max())})
    pd.DataFrame(per).to_csv(out / "P3_per_oar.csv", index=False)

    i0 = ok.assign(d95_rel=lambda t: t.target_d95 / run["prescription_gy"])
    tgt = i0.groupby("plan").agg(n=("case", "nunique"), d95_rel_median=("d95_rel", "median"), d95_rel_min=("d95_rel", "min"),
                                 d95_rel_max=("d95_rel", "max"), hi_median=("target_hi", "median"),
                                 normal_dmean_median=("normal_dmean", "median"))
    tgt.to_csv(out / "P3_target.csv")
    S = {"n_cases": a.n, "n_analysed": len(cases), "excluded": excluded, "a": run["a"], "b": run["b"],
         "n_organs_present_median": float(present.str.len().median()),
         "organ_counts": {o: int(sum(o in p for p in present)) for o in ORG},
         "n_aligned": len(sub_al), "n_clinical_plan_d95_ge_0.90": len(sub_cov),
         "clinical_plan_d95_rel_median": float(cov.median()), "total_seconds": run["total_seconds"],
         "analyses": prim.to_dict("records")}
    (out / "P3_summary.json").write_text(json.dumps(S, indent=1, default=float), encoding="utf-8", newline="\n")
    if not a.quiet:
        pd.set_option("display.width", 250)
        print(prim.round(4).to_string(index=False))
        print(tgt.round(3).to_string())
        print(pd.DataFrame(per).round(3).to_string(index=False))
        print({k: v for k, v in S.items() if k != "analyses"})


if __name__ == "__main__":
    main()
