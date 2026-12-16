# -*- coding: utf-8 -*-
"""Summary tables of the audit of the baseline SegResNet 6 OAR (reads tables/audit_*.csv written by audit_seg6.py).

  A0_control.csv              recomputed metrics against metrics_long.csv (native grid)
  A1_postprocessing_lcc.csv   effect of keeping the largest connected component of each organ
  A2_error_budget.csv         precision, sensitivity, FP / FN volumes
  A3_tubular.csv              sensitivity per cranio-caudal third, prediction beyond the reference extent
  A4_resolution_ceiling.csv   DSC of the reference after the round trip native -> training grid -> native
  A5_dsc_by_acquisition.csv   DSC by slice thickness and by thick axis (exploratory, groups defined post hoc)

    .venv\\Scripts\\python.exe phase6_segresnet_opt/audit/audit_summary.py
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T = HERE / "tables"
ORG = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]


def main():
    a = pd.read_csv(T / "audit_metrics.csv")
    c = pd.read_csv(T / "audit_ceiling.csv")
    m = pd.read_csv(T / "audit_meta.csv")
    assert a.patient_id.nunique() == 115 and len(a) == 690 and len(m) == 115

    ref = pd.concat(pd.read_csv(f) for f in glob.glob(
        str(ROOT / "results/phase3_ablation/*/abl18m-seg6-s42-f*/ablation_eval/metrics_long.csv")))
    ref = ref[ref.space == "native"][["patient_id", "organ", "dsc", "hd95_mm", "sdsc_2mm"]]
    j = a.merge(ref, on=["patient_id", "organ"], validate="one_to_one")
    A0 = pd.DataFrame([{"n_rows": len(j), "max_abs_diff_dsc": (j.dsc_base - j.dsc).abs().max(),
                        "max_abs_diff_hd95_mm": (j.hd95_base - j.hd95_mm).abs().max(),
                        "max_abs_diff_sdsc": (j.sdsc_base - j.sdsc_2mm).abs().max()}])
    A0.to_csv(T / "A0_control.csv", index=False)

    rows = []
    for o in ORG:
        s = a[a.organ == o]
        d = s.dsc_lcc - s.dsc_base
        rows.append({"organ": o, "n": len(s), "dsc_median_base": s.dsc_base.median(), "dsc_median_lcc": s.dsc_lcc.median(),
                     "dsc_mean_diff": d.mean(), "n_dsc_up": int((d > 1e-9).sum()), "n_dsc_down": int((d < -1e-9).sum()),
                     "dsc_worst_diff": d.min(), "dsc_best_diff": d.max(),
                     "hd95_median_base": s.hd95_base.median(), "hd95_median_lcc": s.hd95_lcc.median(),
                     "hd95_mean_base": s.hd95_base.mean(), "hd95_mean_lcc": s.hd95_lcc.mean(),
                     "sdsc_median_base": s.sdsc_base.median(), "sdsc_median_lcc": s.sdsc_lcc.median(),
                     "n_patients_several_components": int((s.n_cc > 1).sum()), "n_empty_predictions": int((s.n_cc == 0).sum()),
                     "frac_outside_lcc_p95": s.frac_out_lcc.quantile(0.95)})
    A1 = pd.DataFrame(rows)
    A1.to_csv(T / "A1_postprocessing_lcc.csv", index=False)

    A2 = a.groupby("organ")[["prec_base", "rec_base", "fp_ml", "fn_ml", "vol_gt_ml", "vol_pred_ml"]].median().loc[ORG]
    A2.columns = [f"median_{k}" for k in A2.columns]
    A2.reset_index().to_csv(T / "A2_error_budget.csv", index=False)

    tb = a[a.organ.isin(["oesophage", "moelle", "aorte"])]
    cols = ["rec_cranial", "rec_middle", "rec_caudal", "pred_beyond_frac", "gt_extent_mm", "pred_extent_mm"]
    A3 = pd.concat([tb.groupby("organ")[cols].median().add_prefix("median_"),
                    tb.groupby("organ")[cols[:4]].mean().add_prefix("mean_")], axis=1).loc[["oesophage", "moelle", "aorte"]]
    A3.reset_index().to_csv(T / "A3_tubular.csv", index=False)

    A4 = c.groupby(["spacing", "organ"]).dsc_ceiling.agg(median="median", mean="mean", p05=lambda x: x.quantile(0.05),
                                                         min="min").reset_index()
    A4["organ"] = pd.Categorical(A4.organ, ORG, ordered=True)
    A4.sort_values(["spacing", "organ"]).to_csv(T / "A4_resolution_ceiling.csv", index=False)

    am = a.merge(m, on=["patient_id", "fold"], validate="many_to_one")
    am["thick_mm"] = am[["sp_R", "sp_A", "sp_S"]].max(axis=1)
    am["thickness_group"] = pd.cut(am.thick_mm, [0, 2.9, 3.1, 5, 20], labels=["<3 mm", "3 mm", "3-5 mm", ">5 mm"])
    rows = []
    for name, col in (("slice thickness", "thickness_group"), ("thick axis", "thick_axis")):
        for g, s in am.groupby(col, observed=True):
            r = {"grouping": name, "group": str(g), "n_patients": s.patient_id.nunique()}
            for o in ORG:
                r[f"dsc_median_{o}"] = s[s.organ == o].dsc_base.median()
            r["mean_patient_dsc"] = s.groupby("patient_id").dsc_base.mean().mean()
            rows.append(r)
    r = {"grouping": "all", "group": "all", "n_patients": 115}
    for o in ORG:
        r[f"dsc_median_{o}"] = a[a.organ == o].dsc_base.median()
    r["mean_patient_dsc"] = a.groupby("patient_id").dsc_base.mean().mean()
    A5 = pd.DataFrame([r] + rows)
    A5.to_csv(T / "A5_dsc_by_acquisition.csv", index=False)

    pd.set_option("display.width", 250)
    for name, t in (("A0", A0), ("A1", A1), ("A2", A2.reset_index()), ("A3", A3.reset_index()),
                    ("A4 median", A4.pivot(index="organ", columns="spacing", values="median")), ("A5", A5)):
        print(f"\n== {name}")
        print(t.round(4).to_string())


if __name__ == "__main__":
    main()
