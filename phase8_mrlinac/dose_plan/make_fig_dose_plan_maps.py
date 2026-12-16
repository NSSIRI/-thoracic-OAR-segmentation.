# -*- coding: utf-8 -*-
"""Figures of experiment P on three MR-Linac cases (PROTOCOLE_DOSE_PLAN.md, sections 10 and 11, 06/12/2026 :
the cases of Fig. 2, one of them replaced by the rule of choisir_cas_figures.py ; first set kept in figures/jeu_fig2).
Input : full plan doses exported by the job "maps" (kaggle_outputs/maps/dose_plan/maps/<case>_plans_per_case.npz).
Control before plotting : the mean dose of every OAR recomputed from the maps equals the value of the 39-case tables.
Raw voxel values only : no smoothing, no interpolation, no binning. No case identifier in the figures.

  FigP2_plan_dose_maps   : MRI in grey, dose of the plan optimised on the reference contours (Gy) as a colour wash above
                           5 Gy, reference contour (solid), adapted contour (dashed), assumed target (white) ; axial,
                           coronal and sagittal planes through the voxel of maximum dose.
  FigP3_dose_profiles    : dose of each voxel along the three axes through that voxel, for the three plans.
  FigP4_dvh_plans        : cumulative dose-volume histograms, reference contours, three plans (planning effect).
  FigP5_dvh_contours     : cumulative dose-volume histograms, reference plan, three contour sets (evaluation effect).

    .venv\\Scripts\\python.exe phase8_mrlinac/dose_plan/make_fig_dose_plan_maps.py
"""
import importlib.util
import json
from pathlib import Path

import matplotlib
import matplotlib.patheffects
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("mf", ROOT / "paper" / "dlas_6oar_v4" / "make_figures_v4.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)
plt = mf.plt
ORG = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]
OAR = ["Left lung", "Right lung", "Heart", "Oesophagus", "Spinal cord", "Aorta"]
COLORS = ["#0072B2", "#009E73", "#D55E00", "#F0E442", "#56B4E9", "#CC79A7"]
STROKE = [matplotlib.patheffects.withStroke(linewidth=1.5, foreground="black")]
PLANS = [("reference", "dose_reference", "solid", "black", "Plan optimised on reference contours"),
         ("adapted", "dose_adapted", "dashed", "#0072B2", "Plan optimised on adapted contours"),
         ("not adapted", "dose_not_adapted", "dotted", "#D55E00", "Plan optimised on non-adapted contours")]
THRESH, VMAX = 5.0, 75.0
MM = 1 / 25.4

picks = json.load(open(HERE / "figures_cases_per_case.json", encoding="utf-8"))      # choisir_cas_figures.py (protocol, section 11)
REFD, MRD = ROOT / "results/phase5_doserad/totalseg_ct/totalseg_ct/labels", ROOT / "phase5_doserad/_dataset_kaggle_account"
MAPS = [HERE / "kaggle_outputs" / j / "dose_plan" / "maps" for j in ("maps", "maps2")]
TAB = pd.read_csv(HERE / "kaggle_outputs" / "full" / "dose_plan" / "plan_metrics_per_case.csv")
TAB = TAB[TAB.threshold == 0.8]

rows = []
for p in picks:
    case = p["case"]
    ref = nib.load(str(REFD / f"{case}_label6.nii.gz"))
    mri = nib.load(str(MRD / f"{case}_mr.nii.gz"))
    assert mri.shape == ref.shape and np.allclose(mri.affine, ref.affine, atol=1e-4)
    L = {"reference": np.asarray(ref.dataobj).astype(np.uint8)}
    for s, suffix in (("adapted", "_adapted"), ("not adapted", "_notadapted")):
        im = nib.load(str(HERE / "_contours_dataset" / f"{case}{suffix}.nii.gz"))
        assert im.shape == ref.shape and np.allclose(im.affine, ref.affine, atol=1e-3)
        L[s] = np.asarray(im.dataobj).astype(np.uint8)
    z = np.load(next(d / f"{case}_plans_per_case.npz" for d in MAPS if (d / f"{case}_plans_per_case.npz").exists()))
    assert np.allclose(z["affine"], ref.affine, atol=1e-3)
    D = {s: z[key].astype(np.float64) for s, key, *_ in PLANS}
    T = z["target"].astype(bool)
    worst = 0.0
    for s in D:                                                  # control : same values as the 39-case tables
        for cs in L:
            t = TAB[(TAB.case == case) & (TAB.plan == f"OAR = {s}") & (TAB.contours == cs)].set_index("organ").dmean
            for v, org in enumerate(ORG, start=1):
                worst = max(worst, abs(D[s][L[cs] == v].mean() - t[org]))
        assert abs(np.median(D[s][T]) - 70) < 1e-2
    assert worst < 5e-3, (case[:0], worst)
    zooms = nib.as_closest_canonical(nib.Nifti1Image(L["reference"], ref.affine)).header.get_zooms()
    c = lambda a, dt: mf.canon(a, ref.affine, dt)                # noqa: E731
    G, A, Tc = c(L["reference"], np.uint8), c(L["adapted"], np.uint8), c(T.astype(np.uint8), np.uint8)
    I = c(np.asarray(mri.dataobj, dtype=np.float32), np.float32)
    Dc = {s: c(D[s], np.float32) for s in D}
    xm, ym, zm = (int(i) for i in np.unravel_index(int(Dc["reference"].argmax()), G.shape))
    box = mf.thorax_box(G, zooms)
    box = [slice(min(b.start, max(0, i - 10)), max(b.stop, min(n, i + 11))) for b, i, n in zip(box, (xm, ym, zm), G.shape)]
    bx, by, bz = box
    lo, hi = np.percentile(I[bx, by, bz], [0.5, 99.5])
    cuts = {"Axial": (lambda V: np.fliplr(V[bx, by, zm].T), zooms[0], zooms[1]),
            "Coronal": (lambda V: np.fliplr(V[bx, ym, bz].T), zooms[0], zooms[2]),
            "Sagittal": (lambda V: np.fliplr(V[xm, by, bz].T), zooms[1], zooms[2])}
    views = {n: {"img": f(I), "ref": f(G), "ad": f(A), "tgt": f(Tc), "dose": f(Dc["reference"]), "zx": zx, "zy": zy}
             for n, (f, zx, zy) in cuts.items()}
    prof = {"Left-right": (np.arange(G.shape[0]) - xm) * zooms[0], "Antero-posterior": (np.arange(G.shape[1]) - ym) * zooms[1],
            "Cranio-caudal": (np.arange(G.shape[2]) - zm) * zooms[2]}
    lines = {s: {"Left-right": Dc[s][:, ym, zm], "Antero-posterior": Dc[s][xm, :, zm], "Cranio-caudal": Dc[s][xm, ym, :]} for s in D}
    dvh_plan = {s: [np.sort(D[s][L["reference"] == v]) for v in range(1, 7)] + [np.sort(D[s][T])] for s in D}
    dvh_cont = {cs: [np.sort(D["reference"][L[cs] == v]) for v in range(1, 7)] for cs in L}
    rows.append({"label": f"{p['row']}\n(mean DSC {p['not_adapted_same_start_patient_mean_dsc']:.3f} → {p['adapted_patient_mean_dsc']:.3f})",
                 "short": p["row"], "views": views, "lo": lo, "hi": hi, "prof": prof, "lines": lines, "dvh_plan": dvh_plan,
                 "dvh_cont": dvh_cont, "check": worst})
print("control maps / tables : maximum deviation of Dmean", f"{max(r['check'] for r in rows):.2e}", "Gy")
(HERE / "figures").mkdir(exist_ok=True)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(HERE / "figures" / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print(name)


# ------------------------------------------------------------------------------------------------------ dose maps
W, LEFT, GAP, TOP, BOT, RIGHT = 180.0, 9.0, 1.5, 7.0, 11.0, 16.0
COLS = ["Axial", "Coronal", "Sagittal"]
ratio = lambda t: (t["img"].shape[1] * t["zx"]) / (t["img"].shape[0] * t["zy"])      # noqa: E731
heights = [(W - LEFT - RIGHT - GAP * 2) / sum(ratio(r["views"][n]) for n in COLS) for r in rows]
H = TOP + sum(heights) + GAP * (len(rows) - 1) + BOT
fig = plt.figure(figsize=(W * MM, H * MM))
cmap, letters, y = matplotlib.colormaps["inferno"], iter("abcdefghi"), H - TOP
for ri, (r, h) in enumerate(zip(rows, heights)):
    y -= h
    x = LEFT
    for n in COLS:
        t = r["views"][n]
        w, asp = h * ratio(t), t["zy"] / t["zx"]
        ax = fig.add_axes([x / W, y / H, w / W, h / H])
        ax.imshow(t["img"], cmap="gray", vmin=r["lo"], vmax=r["hi"], origin="lower", aspect=asp, interpolation="nearest")
        ax.imshow(np.ma.masked_less(t["dose"], THRESH), cmap=cmap, vmin=0, vmax=VMAX, alpha=0.6, origin="lower", aspect=asp,
                  interpolation="nearest")
        for v, col in enumerate(COLORS, start=1):
            for key, ls in (("ref", "solid"), ("ad", "dashed")):
                m = (t[key] == v).astype(float)
                if m.any():
                    ax.contour(m, levels=[0.5], colors=[col], linewidths=0.9, linestyles=ls)
        if t["tgt"].any():
            ax.contour(t["tgt"].astype(float), levels=[0.5], colors=["white"], linewidths=0.9)
        nx = t["img"].shape[1]
        ax.plot([nx - 4 - 50 / t["zx"], nx - 4], [3, 3], color="white", lw=1.4, path_effects=STROKE, solid_capstyle="butt")
        ax.text(nx - 4 - 25 / t["zx"], 5, "50 mm", color="white", fontsize=6, ha="center", va="bottom", path_effects=STROKE)
        ax.text(0.03, 0.95, next(letters), transform=ax.transAxes, color="white", fontsize=8, weight="bold", va="top", path_effects=STROKE)
        ax.set_xlim(-0.5, nx - 0.5), ax.set_ylim(-0.5, t["img"].shape[0] - 0.5), ax.axis("off")
        if ri == 0:
            fig.text((x + w / 2) / W, (H - 3.5) / H, f"{n} plane", ha="center", va="center", fontsize=7)
        x += w + GAP
    fig.text(4.0 / W, (y + h / 2) / H, r["label"], rotation=90, ha="center", va="center", fontsize=7, linespacing=1.3)
    y -= GAP
cax = fig.add_axes([(W - RIGHT + 3.0) / W, (BOT + 0.2 * (H - TOP - BOT)) / H, 3.0 / W, 0.6 * (H - TOP - BOT) / H])
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, VMAX), cmap=cmap), cax=cax)
cb.set_label("Dose (Gy)", fontsize=7)
cb.ax.tick_params(labelsize=6)
hd = [Line2D([], [], color=c_, lw=1.2, label=n_) for c_, n_ in zip(COLORS, OAR)] + [
    Line2D([], [], color="0.3", lw=1.2, ls="solid", label="Reference contour"),
    Line2D([], [], color="0.3", lw=1.2, ls="dashed", label="Adapted contour"),
    Line2D([], [], color="white", lw=1.2, label="Assumed target", path_effects=STROKE)]
fig.legend(handles=hd, loc="lower center", ncol=5, frameon=False, fontsize=6, bbox_to_anchor=(0.48, 0.0))
save(fig, "FigP2_plan_dose_maps")

# --------------------------------------------------------------------------------------------------- dose profiles
fig, axes = plt.subplots(3, 3, figsize=(180 * MM, 130 * MM), sharey=True)
letters = iter("abcdefghi")
for ri, r in enumerate(rows):
    for ci, axis in enumerate(r["prof"]):
        ax = axes[ri, ci]
        for s, _, ls, col, lab in PLANS:
            ax.plot(r["prof"][axis], r["lines"][s][axis], ls=ls, color=col, lw=0.8, marker=".", ms=1.6, label=lab)
        ax.set_xlim(-80, 80), ax.set_xticks(range(-60, 61, 30))
        ax.tick_params(labelsize=6, length=2)
        ax.text(0.03, 0.94, next(letters), transform=ax.transAxes, fontsize=8, fontweight="bold", va="top")
        if ri == 0:
            ax.set_title(f"{axis} axis", fontsize=7)
        if ri == 2:
            ax.set_xlabel("Distance from the maximum-dose voxel (mm)", fontsize=6.5)
        if ci == 0:
            ax.set_ylabel(f"{r['short']}\nDose (Gy)", fontsize=6.5)
h_, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, fontsize=6.5)
fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=0.5, h_pad=0.6)
save(fig, "FigP3_dose_profiles")


# ------------------------------------------------------------------------------------------------------------ DVH
def dvh(ax, v, **kw):
    """Cumulative DVH from every voxel, as a step curve (no binning)."""
    if v.size:
        ax.step(np.concatenate([[0.0], v]), np.concatenate([[100.0], 100.0 * (1 - np.arange(1, v.size + 1) / v.size)]),
                where="post", **kw)


names = OAR + ["Assumed target"]
fig, axes = plt.subplots(3, 7, figsize=(180 * MM, 95 * MM), sharey=True)
letters = iter("abcdefghijklmnopqrstu")
for ri, r in enumerate(rows):
    for ci, name in enumerate(names):
        ax = axes[ri, ci]
        for s, _, ls, col, lab in PLANS:
            dvh(ax, r["dvh_plan"][s][ci], ls=ls, color=col, lw=0.8, label=lab)
        ax.set_xlim(left=0)
        ax.tick_params(labelsize=5.5, length=2)
        ax.text(0.95, 0.93, next(letters), transform=ax.transAxes, fontsize=7, fontweight="bold", va="top", ha="right")
        if ri == 0:
            ax.set_title(name, fontsize=6.5)
        if ri == 2:
            ax.set_xlabel("Dose (Gy)", fontsize=6.5)
        if ci == 0:
            ax.set_ylabel(f"{r['short']}\nVolume (%)", fontsize=6.5)
h_, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, fontsize=6.5)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.3, h_pad=0.5)
save(fig, "FigP4_dvh_plans")

CONT = [("reference", "solid", "black", "Reference contour"), ("adapted", "dashed", "#0072B2", "Adapted contour"),
        ("not adapted", "dotted", "#D55E00", "Non-adapted contour")]
fig, axes = plt.subplots(3, 6, figsize=(180 * MM, 95 * MM), sharey=True)
letters = iter("abcdefghijklmnopqr")
for ri, r in enumerate(rows):
    for ci, name in enumerate(OAR):
        ax = axes[ri, ci]
        for cs, ls, col, lab in CONT:
            dvh(ax, r["dvh_cont"][cs][ci], ls=ls, color=col, lw=0.8, label=lab)
        ax.set_xlim(left=0)
        ax.tick_params(labelsize=5.5, length=2)
        ax.text(0.95, 0.93, next(letters), transform=ax.transAxes, fontsize=7, fontweight="bold", va="top", ha="right")
        if ri == 0:
            ax.set_title(name, fontsize=6.5)
        if ri == 2:
            ax.set_xlabel("Dose (Gy)", fontsize=6.5)
        if ci == 0:
            ax.set_ylabel(f"{r['short']}\nVolume (%)", fontsize=6.5)
h_, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, fontsize=6.5)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.3, h_pad=0.5)
save(fig, "FigP5_dvh_contours")

# ------------------------------------------------- DVH, all OAR in one panel per case (layout of Fig_dose_dvh_v5 of the article)
XLO = 0.01
for name, key, sets in (("FigP6_dvh_all_oar_contours", "dvh_cont", [(cs, ls, lab) for cs, ls, _, lab in CONT]),
                        ("FigP7_dvh_all_oar_plans", "dvh_plan", [(s, ls, lab) for s, _, ls, _, lab in PLANS])):
    fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 68 * MM), sharey=True)
    below = 0
    for ax, r, letter in zip(axes, rows, "abc"):
        for i, c_ in enumerate(COLORS):
            for s, ls, _ in sets:
                v = r[key][s][i]
                if v.size:
                    below += int((v < XLO).sum())
                    ax.step(v, 100.0 * (1.0 - np.arange(v.size) / v.size), where="post", color=c_, linestyle=ls, linewidth=0.9)
        ax.set_xscale("log")
        ax.set_xlim(XLO, 100)
        ax.set_ylim(0, 101)
        ax.set_xlabel("Dose (Gy)", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.grid(alpha=0.3)
        ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
        ax.set_title(letter + "   " + r["short"], loc="left", fontsize=7)
    axes[0].set_ylabel("Volume receiving at least this dose (%)", fontsize=7)
    h1 = [Line2D([], [], color=c_, lw=1.4, label=o) for o, c_ in zip(OAR, COLORS)]
    h2 = [Line2D([], [], color="black", lw=1.0, linestyle=ls, label=lab) for _, ls, lab in sets]
    fig.legend(handles=h1 + h2, loc="lower center", ncol=5, fontsize=6.5, frameon=False, columnspacing=1.4)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.92, bottom=0.30, wspace=0.14)
    save(fig, name)
    print("   voxels below the axis start (", XLO, "Gy ), drawn at the left edge :", below)
