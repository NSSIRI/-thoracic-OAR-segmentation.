# -*- coding: utf-8 -*-
"""Cases of the dose figures P2-P5 (PROTOCOLE_DOSE_PLAN.md, section 11, 06/12/2026).
Start : the three cases of Fig. 2 of the article (25th, 50th, 75th percentile of the adapted patient-mean DSC among the
29 ungraded cases). A case whose heart D2 % with the reference plan (reference contours, threshold 0.8) is >= 20 Gy is
replaced by the ungraded case nearest in rank that is below 20 Gy and not already used (tie : the lower rank).
Output (git-ignored, per case) : figures_cases_per_case.json.

    .venv\Scripts\python.exe phase8_mrlinac/dose_plan/choisir_cas_figures.py
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIMIT = 20.0
picks = json.loads((ROOT / "paper/dlas_6oar_v4/figures/Fig_qualitative_MRLinac_cases_per_case_DoseRAD.json").read_text(encoding="utf-8"))
d3 = pd.read_csv(ROOT / "phase8_mrlinac/tables/ft5_three_predictions_long.csv")
sel = pd.read_csv(ROOT / "results/relecture_mrlinac/selection_39_cas.csv")
na = d3[d3.model == "not adapted, same start"].groupby("case").dsc.mean()
pa = d3[d3.model == "adapted"].groupby("case").dsc.mean().sort_values(kind="mergesort")
pu = pa[~pa.index.isin(set(sel[sel.tire].cas_doserad))]
assert len(pu) == 29 and [pu.index[p["rank_among_29_ungraded"] - 1] for p in picks] == [p["case"] for p in picks]
m = pd.read_csv(HERE / "kaggle_outputs/full/dose_plan/plan_metrics_per_case.csv")
h = m[(m.threshold == 0.8) & (m.plan == "OAR = reference") & (m.contours == "reference") & (m.organ == "coeur")].set_index("case").d2
rank = {c: r for r, c in enumerate(pu.index, start=1)}
used, out = {p["case"] for p in picks}, []
for p in picks:
    q = dict(p, heart_d2_gy=float(h[p["case"]]), replaced=False)
    if h[p["case"]] >= LIMIT:
        cand = sorted((c for c in pu.index if h[c] < LIMIT and c not in used), key=lambda c: (abs(rank[c] - rank[p["case"]]), rank[c]))
        c = cand[0]
        used.add(c)
        q.update(case=c, rank_among_29_ungraded=rank[c], adapted_patient_mean_dsc=round(float(pu[c]), 4), heart_d2_gy=float(h[c]),
                 replaced=True, replaced_rank=p["rank_among_29_ungraded"], row=f"Rank {rank[c]} of 29")
        q["not_adapted_same_start_patient_mean_dsc"] = round(float(na[c]), 4)
        for k in ("mr_fold", "axial_index_RAS", "coronal_index_RAS"):
            q.pop(k, None)
    out.append(q)
(HERE / "figures_cases_per_case.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for q in out:
    print(q["row"], "| rank", q["rank_among_29_ungraded"], "| heart D2", round(q["heart_d2_gy"], 1), "Gy | replaced :", q["replaced"])
