# -*- coding: utf-8 -*-
"""Figure of the external MR-Linac test (DoseRAD2026, 39 cases) : DSC of the baseline (seg6) against the optimised
model (opt_ls), one point per case, per OAR, for one member (default : ensall = ensemble of the 5 folds).
Raw points ; axis limits from the data, no point hidden ; point counts written next to the figure.

    .venv\\Scripts\\python.exe phase6_segresnet_opt/doserad/fig_doserad_opt.py [tag] [member]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ORG = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]
NAMES = {"poumon_g": "Left lung", "poumon_d": "Right lung", "coeur": "Heart", "oesophage": "Oesophagus",
         "moelle": "Spinal cord", "aorte": "Aorta"}
_ATYP_FILE = HERE.parents[1] / "atypical_cases.txt"      # not distributed : one DoseRAD2026 case name per line (see README)
ATYP = _ATYP_FILE.read_text(encoding="utf-8").split() if _ATYP_FILE.exists() else []


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "full5"
    member = sys.argv[2] if len(sys.argv) > 2 else "ensall"
    d = pd.read_csv(HERE / "tables" / f"{tag}_metrics_long.csv")
    d = d[d.member == member]
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    counts = []
    for ax, o in zip(axs.ravel(), ORG):
        x = d[(d.model == "seg6") & (d.organ == o)].set_index("case").dsc
        y = d[(d.model == "opt_ls") & (d.organ == o)].set_index("case").dsc[x.index]
        lo = max(0.0, min(x.min(), y.min()) - 0.02)
        hi = min(1.0, max(x.max(), y.max()) + 0.02)
        ax.plot([lo, hi], [lo, hi], color="grey", lw=1, ls="--")
        typ = ~x.index.isin(ATYP)
        ax.scatter(x[typ], y[typ], s=22, color="#1f77b4", edgecolor="none", label="case")
        ax.scatter(x[~typ], y[~typ], s=34, color="#d62728", marker="^", edgecolor="none", label="atypical anatomy")
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="DSC, baseline (5-fold ensemble)",
               ylabel="DSC, optimised LS (5-fold ensemble)",
               title=f"{NAMES[o]} : {int((y > x + 1e-9).sum())} above, {int((y < x - 1e-9).sum())} below the diagonal")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
        counts.append({"panel": o, "n_points": len(x), "outside_axes": 0})
    fig.suptitle(f"External test on MR-Linac 0.35 T MRI (DoseRAD2026, n = {d.case.nunique()} cases), silver-standard "
                 "reference from the registered CT : one point per case", fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"D_scatter_per_organ_{tag}_{member}.{ext}", dpi=200)
    pd.DataFrame(counts).to_csv(out / f"D_scatter_per_organ_{tag}_{member}_point_counts.csv", index=False)
    print(pd.DataFrame(counts).to_string(index=False))


if __name__ == "__main__":
    main()
