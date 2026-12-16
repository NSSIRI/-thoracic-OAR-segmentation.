# -*- coding: utf-8 -*-
"""Figures of experiment P (PROTOCOLE_DOSE_PLAN.md ; addendum of 06/12/2026 : dose curves and
dose-volume histograms with comparisons). Raw values only : no smoothing, no interpolation, no binning.

Part A (tables of the 39 cases) :
  FigP1_plan_differences : per OAR, one point per case and per contour set. x : index with the plan optimised on the
      reference contours (Gy, log axis) ; y : index with the plan optimised on automatic contours minus that value.
      Both plans are read with the reference contours. Top row : mean dose ; bottom row : near-maximum dose (D2 %).
Part B (full plan doses of the three cases of Fig. 2, job "maps") : see make_fig_dose_plan_maps.py.

    .venv\Scripts\python.exe phase8_mrlinac/dose_plan/make_fig_dose_plan.py
"""
import importlib.util
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("mf", ROOT / "paper" / "dlas_6oar_v4" / "make_figures_v4.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)
plt = mf.plt
ORG = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]
OAR = ["Left lung", "Right lung", "Heart", "Oesophagus", "Spinal cord", "Aorta"]
STYLE = {"adapted": dict(marker="o", color="#0072B2", label="Plan optimised on adapted contours"),
         "not adapted": dict(marker="^", color="#D55E00", label="Plan optimised on non-adapted contours")}

m = pd.read_csv(HERE / "kaggle_outputs" / "full" / "dose_plan" / "plan_metrics_per_case.csv")
m = m[(m.threshold == 0.8) & (m.contours == "reference") & m.organ.isin(ORG)]
assert m.case.nunique() == 39
fig, axes = plt.subplots(2, 6, figsize=(180 / 25.4, 80 / 25.4), sharex="col")
for r, (metric, name) in enumerate((("dmean", "mean dose"), ("d2", "D2%"))):
    w = m.pivot_table(index=["case", "organ"], columns="plan", values=metric)
    for c, (org, title) in enumerate(zip(ORG, OAR)):
        ax, o = axes[r, c], w.xs(org, level="organ")
        for s, st in STYLE.items():
            ax.plot(o["OAR = reference"], o[f"OAR = {s}"] - o["OAR = reference"], ls="none", ms=2.6, mfc="none", mew=0.6, **st)
        ax.axhline(0, color="0.4", lw=0.5, ls="--")
        ax.set_xscale("log")
        ax.tick_params(labelsize=5.5, length=2)
        if r == 0:
            ax.set_title(title, fontsize=7)
        if c == 0:
            ax.set_ylabel(f"Difference in\n{name} (Gy)", fontsize=6.5)
        if r == 1:
            ax.set_xlabel("Reference plan (Gy)", fontsize=6.5)
        ax.text(0.04, 0.93, "abcdefghijkl"[r * 6 + c], transform=ax.transAxes, fontsize=7, fontweight="bold", va="top")
h, lab = axes[0, 0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=6.5)
fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.4, h_pad=0.6)
(HERE / "figures").mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(HERE / "figures" / f"FigP1_plan_differences.{ext}", dpi=300)
print("FigP1_plan_differences : 39 cases, 6 OAR, raw points")
