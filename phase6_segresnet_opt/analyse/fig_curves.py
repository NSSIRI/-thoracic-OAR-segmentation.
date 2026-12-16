# -*- coding: utf-8 -*-
"""Phase 6 - training curves of one fold : baseline SegResNet 6 OAR (150 epochs) and the optimisation arms.

Raw points only : one point per epoch for the training loss, one point per validation for the validation DSC (every
epoch for the baseline, every 10 epochs for the arms) ; no smoothing, no interpolation, no subsampling.
Validation DSC = mean DSC over the 6 OAR on the training grid of each run (criterion used to select best.pt).
Writes figures/P_curves_fold<k>.png|pdf and figures/P_curves_fold<k>_point_counts.csv.

    .venv\\Scripts\\python.exe phase6_segresnet_opt/analyse/fig_curves.py [fold] [arm,arm,...]
"""
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG = HERE / "figures"
ORG = ["Left lung", "Right lung", "Heart", "Oesophagus", "Spinal cord", "Aorta"]
LABEL = {"base": "Baseline (150 epochs)", "l": "L: long schedule", "ls": "LS: + sampling, batch Dice",
         "lsr": "LSR: + 1.2 mm grid", "lsa": "LSA: + strong augmentation", "lsra": "LSRA: + 1.2 mm + strong aug."}
COLOR = {"base": "#444444", "l": "#1f77b4", "ls": "#2ca02c", "lsr": "#d62728", "lsa": "#9467bd", "lsra": "#ff7f0e"}


def main():
    fold = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    arms = sys.argv[2].split(",") if len(sys.argv) > 2 else ["l", "ls", "lsr", "lsa", "lsra"]
    FIG.mkdir(exist_ok=True)
    H = {}
    b = glob.glob(str(ROOT / f"results/phase3_ablation/*/abl18m-seg6-s42-f{fold}/ablation_eval/histories/*_history.csv"))
    assert len(b) == 1, b
    hb = pd.read_csv(b[0]).sort_values("epoch")
    H["base"] = {"epoch": hb.epoch.values, "train_loss": hb.train_loss.values, "val_dsc": hb.val_dsc.values}
    for a in arms:
        f = glob.glob(str(ROOT / f"results/phase6_segresnet_opt/*/seg6opt-{a}-f{fold}/runs/*/history.npz"))
        if len(f) != 1:
            continue
        z = np.load(f[0])
        H[a] = {k: z[k] for k in z.files}
        H[a]["epoch"] = np.arange(1, len(z["train_loss"]) + 1)

    fig, axs = plt.subplots(2, 2, figsize=(15, 10.5))
    ax = axs.ravel()
    counts, zoom_x, zoom_y = [], (150, 505), (0.85, 0.91)
    hidden = 0
    for k, h in H.items():
        v = np.asarray(h["val_dsc"], float)
        ok = ~np.isnan(v)
        ax[0].plot(h["epoch"], h["train_loss"], ".", ms=3, color=COLOR[k], label=LABEL[k])
        ax[1].plot(h["epoch"][ok], v[ok], "o", ms=3.5, color=COLOR[k], label=LABEL[k])
        inx = ok & (h["epoch"] >= zoom_x[0])
        ax[2].plot(h["epoch"][inx], v[inx], "o", ms=4, color=COLOR[k], label=LABEL[k])
        out = int(((v[inx] < zoom_y[0]) | (v[inx] > zoom_y[1])).sum())
        hidden += out
        counts += [{"panel": "A training loss", "series": k, "n_points": int(len(h["train_loss"])), "outside_axes": 0},
                   {"panel": "B validation DSC", "series": k, "n_points": int(ok.sum()), "outside_axes": 0},
                   {"panel": "C validation DSC, epochs >= 150", "series": k, "n_points": int(inx.sum()),
                    "outside_axes": out}]
    ax[0].set(xlabel="Epoch", ylabel="Training loss (Dice + cross-entropy)",
              title="A. Training loss, one point per epoch\n"
                    "(batch Dice in LS, LSR, LSA, LSRA : not comparable with base and L)")
    ax[1].set(xlabel="Epoch", ylabel="Validation DSC, mean of 6 OAR (training grid of each run)",
              title="B. Validation DSC, one point per validation (all points)")
    ax[1].set_ylim(-0.02, 0.95)
    ax[2].set(xlabel="Epoch", ylabel="Validation DSC, mean of 6 OAR (training grid of each run)", xlim=zoom_x, ylim=zoom_y,
              title=f"C. Same as B from epoch 150 ({hidden} point(s) outside the axes)")
    last = [a for a in arms if a in H][-1] if any(a in H for a in arms) else None
    if last:
        h = H[last]
        ok = ~np.isnan(np.asarray(h["val_dsc"], float))
        cmap = plt.get_cmap("tab10")
        for i, o in enumerate(ORG, start=1):
            ax[3].plot(h["epoch"][ok], np.asarray(h[f"val_dsc_c{i}"])[ok], "o", ms=3.5, color=cmap(i - 1), label=o)
            counts.append({"panel": f"D per-organ validation DSC ({last})", "series": o, "n_points": int(ok.sum()),
                           "outside_axes": 0})
        ax[3].set(xlabel="Epoch", ylabel="Validation DSC (training grid)", ylim=(-0.02, 1.0),
                  title=f"D. Per-organ validation DSC, arm {last.upper()} (all points)")
        ax[3].legend(fontsize=9, loc="lower right")
    for a in ax[:3]:
        a.legend(fontsize=9, loc="best")
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(f"SegResNet 6 OAR, fold {fold} : baseline and optimisation arms (raw points)", fontsize=13)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"P_curves_fold{fold}.{ext}", dpi=200)
    pd.DataFrame(counts).to_csv(FIG / f"P_curves_fold{fold}_point_counts.csv", index=False)
    print(pd.DataFrame(counts).to_string(index=False))


if __name__ == "__main__":
    main()
