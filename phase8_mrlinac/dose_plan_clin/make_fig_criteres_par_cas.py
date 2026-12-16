# -*- coding: utf-8 -*-
"""Figure (14/12/2026) : primary criterion of experiments P, P2 and P3, one point per case (raw values, no smoothing).
Per case : d = mean |dDmean| of the plan on the adapted contours minus that of the plan on the non-adapted contours
(Gy ; negative = adapted closer to the comparator plan). Mean and 95 % CI are read from P_primary.csv, P2_primary.csv
and P3_primary.csv (not recomputed). Symmetric-log axis (linear within +-0.1 Gy) because of a few large values :
a change of scale only, every case is drawn. No case identifier.
Output : phase8_mrlinac/dose_plan_clin/figures/Fig_criteres_P_P2_P3.png and .pdf ; points per case in
figures/Fig_criteres_P_P2_P3_per_case.csv (git-ignored : per_case).
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
s = importlib.util.spec_from_file_location("mf", ROOT / "paper/dlas_6oar_v4/make_figures_v4.py")
mf = importlib.util.module_from_spec(s); s.loader.exec_module(mf)
plt = mf.plt
ORG = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]
E = ROOT / "phase8_mrlinac"


def per_case(m, contours, comp, info=None):
    x = m[(m.contours == contours) & m.organ.isin(ORG)]
    if info is not None:                                       # P3 : organs present clinically
        pres = info[info.plan == "OAR = clinical"].set_index("case").clinical_organs.str.split("+")
        x = x[[c in pres and o in pres[c] for c, o in zip(x.case, x.organ)]]
    w = x.pivot_table(index=["case", "organ"], columns="plan", values="dmean")
    e = {s: (w[f"OAR = {s}"] - w[f"OAR = {comp}"]).abs().groupby("case").mean() for s in ("adapted", "not adapted")}
    return (e["adapted"] - e["not adapted"]).dropna()


mP = pd.read_csv(E / "dose_plan/kaggle_outputs/full/dose_plan/plan_metrics_per_case.csv")
mP = mP[mP.threshold == 0.8]
m2 = pd.read_csv(E / "dose_plan_ptv/kaggle_outputs/full/dose_plan_ptv/plan_metrics_per_case.csv")
m3 = pd.read_csv(E / "dose_plan_clin/kaggle_outputs/full/dose_plan_clin/plan_metrics_per_case.csv")
i3 = pd.read_csv(E / "dose_plan_clin/kaggle_outputs/full/dose_plan_clin/plan_info_per_case.csv")
EXP = [("P : assumed target\nOAR: CT-derived reference", per_case(mP, "reference", "reference"), E / "dose_plan/tables/P_primary.csv"),
       ("P2 : clinical PTV\nOAR: CT-derived reference", per_case(m2, "reference", "reference"), E / "dose_plan_ptv/tables/P2_primary.csv"),
       ("P3 : clinical PTV\nOAR: clinical structures", per_case(m3, "clinical", "clinical", i3), E / "dose_plan_clin/tables/P3_primary.csv")]
rows, tab = [], []
for name, d, f in EXP:
    pr = pd.read_csv(f).iloc[0]
    assert pr["n"] == len(d) and abs(pr["diff"] - d.mean()) < 1e-9, (name, pr["n"], len(d), pr["diff"], d.mean())
    rows.append((name, d.values, pr))
    tab += [{"experiment": name.split(" :")[0], "d_gy": v} for v in d.values]
fig, ax = plt.subplots(figsize=(5.4, 3.4))
rng = np.random.default_rng(0)                                 # horizontal spread of the points only
for k, (name, d, pr) in enumerate(rows):
    xs = k + rng.uniform(-0.18, 0.18, len(d))
    ax.scatter(xs, d, s=9, color="#4D4D4D", alpha=0.75, linewidths=0, zorder=2)
    ax.errorbar(k + 0.32, pr["diff"], yerr=[[pr["diff"] - pr["ci95_lo"]], [pr["ci95_hi"] - pr["diff"]]], fmt="D",
                color="#D55E00", ms=4, capsize=3, lw=1.2, zorder=3)
    ax.text(k, 1.02, f"n = {int(pr['n'])}\ncloser {int(pr['n_adapted_closer'])} / farther {int(pr['n_adapted_farther'])}",
            transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6)
ax.axhline(0, color="black", lw=0.8)
ax.set_yscale("symlog", linthresh=0.1)
ax.set_ylim(-20, 0.6)                                          # every point inside the axes
ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=6.5)
ax.set_ylabel("Adapted minus non-adapted (Gy)\n< 0 : adapted plan closer", fontsize=7)
ax.tick_params(axis="y", labelsize=6.5)
ax.set_xlim(-0.5, len(rows) - 0.4)
fig.tight_layout()
out = E / "dose_plan_clin/figures/Fig_criteres_P_P2_P3"
fig.savefig(f"{out}.png", dpi=300); fig.savefig(f"{out}.pdf")
pd.DataFrame(tab).to_csv(f"{out}_per_case.csv", index=False)
print([(r[0].split(" :")[0], len(r[1]), round(float(r[2]['diff']), 4)) for r in rows])
