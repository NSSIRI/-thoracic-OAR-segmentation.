# -*- coding: utf-8 -*-
"""Experiment P3 (PROTOCOLE_DOSE_PLAN_CLIN.md, sections 7 and 8) : one figure per case laid out like the dose review
screen of a treatment planning system (15/12/2026 ; generic layout, no vendor interface copied).

  top    : MRI in axial, coronal and sagittal planes through the centre of mass of the clinical PTV, on a black
           background ; isodose lines of the plan optimised on the clinical structures (105, 95, 80, 50, 30, 10 % of
           the nominal 70 Gy) ; clinical OAR (solid), clinical PTV (white) and GTV (cyan, dashed).
  bottom : cumulative dose-volume histograms of the clinical PTV, GTV and OAR (clinical structures) for the three plans
           optimised on the clinical structures (solid), the adapted (dashed) and the non-adapted (dotted) contours ;
           table of dose statistics of the three plans.

Doses : the 180 Monte Carlo segment doses of the provider (DoseRAD2026), weighted by the P3 optimisation ; exported by
the P3 jobs maps / maps-best. Not the clinical plan (its weights and monitor units are not released).
Raw voxel values : an isodose line is the outline of the voxels at or above the level ; the histograms use every voxel,
no binning, no smoothing. Control : the mean dose of every clinical OAR recomputed from the maps equals the 39-case
table of P3 (|difference| < 5e-3 Gy) and the median dose of the PTV is 70 Gy. No case identifier in the figure.

    .venv\\Scripts\\python.exe phase8_mrlinac/dose_plan_clin/make_fig_tps_ecran.py [--best]
Outputs : figures/Fig_tps_ecran[_mieux_alignes]_cas{1,2,3}.png / .pdf and Fig_tps_ecran[...]_statistiques.csv
"""
import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib.patheffects as pe
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "phase8_mrlinac" / "dose_plan_clin"


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


mf = load("mf", ROOT / "paper/dlas_6oar_v4/make_figures_v4.py")
C = load("C", ROOT / "phase8_mrlinac/contours_cliniques/analyse_contours_cliniques.py")
plt = mf.plt
ap = argparse.ArgumentParser()
ap.add_argument("--best", action="store_true")
args = ap.parse_args()

ORG = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]
OAR = ["Left lung", "Right lung", "Heart", "Oesophagus", "Spinal cord", "Aorta"]
CLIN = ["LUNG_LEFT", "LUNG_RIGHT", "HEART", "ESOPHAGUS", "SPINAL_CORD", "AORTA"]
COLORS = ["#0072B2", "#009E73", "#D55E00", "#F0E442", "#56B4E9", "#CC79A7"]
PRESC = 70.0
ISO = [(105, "#A50021"), (95, "#FF2D2D"), (80, "#FF9A1F"), (50, "#FFF200"), (30, "#35E000"), (10, "#B455FF")]
PLANS = [("clinical", "dose_clinical", "solid", "Plan on the clinical structures"),
         ("adapted", "dose_adapted", (0, (5, 2)), "Plan on the adapted contours"),
         ("not adapted", "dose_not_adapted", (0, (1, 1.3)), "Plan on the non-adapted contours")]
STROKE = [pe.withStroke(linewidth=1.6, foreground="black")]
REFD, MRD = ROOT / "results/phase5_doserad/totalseg_ct/totalseg_ct/labels", ROOT / "phase5_doserad/_dataset_kaggle_account"
MAPS = [HERE / "kaggle_outputs" / j / "dose_plan_clin" / "maps" for j in ("maps", "maps-best")]
TAB = pd.read_csv(HERE / "kaggle_outputs/full/dose_plan_clin/plan_metrics_per_case.csv")

if args.best:
    al = pd.read_csv(ROOT / "phase8_mrlinac/contours_cliniques/tables/C_extra_per_case.csv").set_index("case").lungs_dsc_clin_ref
    ids = json.load(open(HERE / "figures/cas_mieux_alignes_per_case.json", encoding="utf-8"))
    picks = [{"case": c, "title": f"Best-aligned case {i} (lung DSC clinical vs reference {al[c]:.3f})"} for i, c in enumerate(ids.values(), 1)]
    tag = "_mieux_alignes"
else:
    picks = [{"case": p["case"], "title": p["row"]} for p in
             json.load(open(ROOT / "phase8_mrlinac/dose_plan/figures_cases_per_case.json", encoding="utf-8"))]
    tag = ""


def outline(ax, mask, color, lw, ls="solid", casing=None):
    if mask.any():
        cs = ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=lw, linestyles=[ls])
        if casing:
            cs.set_path_effects(casing)


def stats(d, m, kind):
    v = d[m]
    if v.size == 0:
        return np.nan
    return {"Dmean": v.mean(), "D95": np.percentile(v, 5), "D2": np.percentile(v, 98), "D98": np.percentile(v, 2),
            "V20": 100 * (v >= 20).mean(), "V5": 100 * (v >= 5).mean()}[kind]


stat_rows = []
for ci, p in enumerate(picks, 1):
    case = p["case"]
    ref = nib.load(str(REFD / f"{case}_label6.nii.gz"))
    mri = nib.load(str(MRD / f"{case}_mr.nii.gz"))
    assert mri.shape == ref.shape and np.allclose(mri.affine, ref.affine, atol=1e-4)
    clin = np.zeros(ref.shape[:3], np.uint8)
    for k, nm in enumerate(CLIN, start=1):                      # same rule as the notebook
        m = C.clin_mask(case, [nm], ref)
        if m is not None:
            clin[(clin == 0) & m] = k
    ptv, gtv = C.clin_mask(case, C.PTV, ref), C.clin_mask(case, C.GTV, ref)
    z = np.load(next(d / f"{case}_plans_per_case.npz" for d in MAPS if (d / f"{case}_plans_per_case.npz").exists()))
    assert np.allclose(z["affine"], ref.affine, atol=1e-3) and (z["target"].astype(bool) == ptv).all()
    D = {s: z[key].astype(np.float64) for s, key, *_ in PLANS}
    worst = 0.0                                                  # control against the 39-case table (clinical contours)
    for s in D:
        t = TAB[(TAB.case == case) & (TAB.plan == f"OAR = {s}") & (TAB.contours == "clinical")].set_index("organ").dmean
        for k, org in enumerate(ORG, start=1):
            if (clin == k).any():
                worst = max(worst, abs(D[s][clin == k].mean() - t[org]))
        assert abs(np.median(D[s][ptv]) - PRESC) < 1e-2
    assert worst < 5e-3, worst
    # ---- structures for histograms and statistics
    lungs = ((clin == 1) | (clin == 2)) & ~ptv
    S = [("PTV", ptv, "black", "solid")] + ([("GTV", gtv, "#00B8D9", "solid")] if gtv is not None and gtv.any() else []) + \
        [(OAR[k - 1], clin == k, COLORS[k - 1], None) for k in range(1, 7) if (clin == k).any()]
    for s, *_ in PLANS:
        d = D[s]
        row = {"case": ci, "plan": s,
               "PTV D95 (Gy)": stats(d, ptv, "D95"), "PTV D98 (Gy)": stats(d, ptv, "D98"), "PTV D2 (Gy)": stats(d, ptv, "D2"),
               "GTV Dmean (Gy)": stats(d, gtv, "Dmean") if gtv is not None else np.nan,
               "Lungs-PTV Dmean (Gy)": stats(d, lungs, "Dmean"), "Lungs-PTV V20 (%)": stats(d, lungs, "V20"),
               "Lungs-PTV V5 (%)": stats(d, lungs, "V5"), "Heart Dmean (Gy)": stats(d, clin == 3, "Dmean"),
               "Oesophagus D2 (Gy)": stats(d, clin == 4, "D2"), "Spinal cord D2 (Gy)": stats(d, clin == 5, "D2"),
               "Aorta D2 (Gy)": stats(d, clin == 6, "D2")}
        stat_rows.append(row)
    # ---- planes through the centre of mass of the PTV, canonical orientation
    zooms = nib.as_closest_canonical(nib.Nifti1Image(clin, ref.affine)).header.get_zooms()
    c = lambda a, dt: mf.canon(a, ref.affine, dt)                # noqa: E731
    Cc, Pc = c(clin, np.uint8), c(ptv.astype(np.uint8), np.uint8)
    Gc = c(gtv.astype(np.uint8), np.uint8) if gtv is not None else np.zeros_like(Pc)
    I, Dc = c(np.asarray(mri.dataobj, dtype=np.float32), np.float32), c(D["clinical"], np.float32)
    xm, ym, zm = (int(round(v)) for v in np.argwhere(Pc > 0).mean(0))
    bx, by, bz = mf.thorax_box(Cc, zooms)
    lo, hi = np.percentile(I[bx, by, bz], [0.5, 99.5])
    cuts = {"Axial": (lambda V: np.fliplr(V[bx, by, zm].T), zooms[0], zooms[1], ("R", "L")),
            "Coronal": (lambda V: np.fliplr(V[bx, ym, bz].T), zooms[0], zooms[2], ("R", "L")),
            "Sagittal": (lambda V: np.fliplr(V[xm, by, bz].T), zooms[1], zooms[2], ("A", "P"))}

    # ---- figure
    W, H = 7.1, 7.3
    fig = plt.figure(figsize=(W, H), facecolor="white")
    widths = []
    for n, (f, zx, zy, _) in cuts.items():
        a_ = f(I)
        widths.append(a_.shape[1] * zx / (a_.shape[0] * zy))
    top_h = 0.40
    wsum, x0, gap = sum(widths), 0.01, 0.006
    scale = (0.98 - gap * 2) / wsum
    hh = min(top_h, scale * W / H)
    x = x0
    for (n, (f, zx, zy, lr)), wr in zip(cuts.items(), widths):
        w = hh * wr * H / W
        ax = fig.add_axes([x, 0.97 - hh, w, hh], facecolor="black")
        img, dose = f(I), f(Dc)
        asp = zy / zx
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="lower", aspect=asp, interpolation="nearest")
        for k, col in enumerate(COLORS, start=1):
            outline(ax, f(Cc) == k, col, 0.7)
        for pct, col in reversed(ISO):                           # low levels first
            outline(ax, dose >= PRESC * pct / 100, col, 0.95, casing=[pe.withStroke(linewidth=1.8, foreground="black")])
        outline(ax, f(Gc) > 0, "#00E5FF", 1.0, ls=(0, (3, 1.5)))
        outline(ax, f(Pc) > 0, "white", 1.2, casing=[pe.withStroke(linewidth=2.3, foreground="black")])
        nx = img.shape[1]
        ax.plot([nx - 4 - 50 / zx, nx - 4], [3, 3], color="white", lw=1.4, path_effects=STROKE, solid_capstyle="butt")
        ax.text(nx - 4 - 25 / zx, 5, "50 mm", color="white", fontsize=5.5, ha="center", va="bottom", path_effects=STROKE)
        ax.text(0.02, 0.5, lr[0], transform=ax.transAxes, color="white", fontsize=6.5, weight="bold", va="center", path_effects=STROKE)
        ax.text(0.98, 0.5, lr[1], transform=ax.transAxes, color="white", fontsize=6.5, weight="bold", va="center", ha="right", path_effects=STROKE)
        ax.text(0.02, 0.97, n, transform=ax.transAxes, color="white", fontsize=6.5, va="top", path_effects=STROKE)
        ax.set_xlim(-0.5, nx - 0.5), ax.set_ylim(-0.5, img.shape[0] - 0.5)
        ax.set_xticks([]), ax.set_yticks([])
        x += w + gap
    fig.text(0.5, 0.995, p["title"], ha="center", va="top", fontsize=7.5)
    # legend of the images
    h_iso = [Line2D([], [], color=col, lw=1.3, path_effects=[pe.withStroke(linewidth=2.2, foreground="black")],
                    label=f"{PRESC * pct / 100:g} Gy ({pct}%)") for pct, col in ISO]
    h_str = [Line2D([], [], color="white", lw=1.3, path_effects=[pe.withStroke(linewidth=2.3, foreground="black")], label="PTV"),
             Line2D([], [], color="#00B8D9", lw=1.2, ls=(0, (3, 1.5)), label="GTV")] + \
            [Line2D([], [], color=col, lw=1.2, label=o) for o, col in zip(OAR, COLORS)]
    yl = 0.97 - hh - 0.012
    fig.legend(handles=h_iso, loc="upper center", ncol=6, fontsize=5.6, frameon=False, bbox_to_anchor=(0.5, yl),
               title="Isodose lines, plan optimised on the clinical structures (% of the nominal 70 Gy)", title_fontsize=5.8)
    # ---- dose-volume histogram
    ax = fig.add_axes([0.075, 0.065, 0.47, yl - 0.15])
    for s, _, ls, _ in PLANS:
        for name, m, col, _ in S:
            v = np.sort(D[s][m])
            ax.step(np.concatenate([[0.0], v]), np.concatenate([[100.0], 100.0 * (1 - np.arange(1, v.size + 1) / v.size)]),
                    where="post", color=col, linestyle=ls, linewidth=1.0 if s == "clinical" else 0.9)
    ax.set_xlim(0, 80), ax.set_ylim(0, 102)
    ax.set_xticks(range(0, 81, 10)), ax.set_yticks(range(0, 101, 10))
    ax.grid(color="0.88", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6, length=2, pad=1.5)
    ax.set_xlabel("Dose (Gy)", fontsize=6.5), ax.set_ylabel("Volume (%)", fontsize=6.5)
    ax.set_title("Cumulative dose-volume histogram", fontsize=7)
    hd = [Line2D([], [], color=col, lw=1.2, label=name) for name, _, col, _ in S] + \
         [Line2D([], [], color="0.3", lw=1.0, ls=ls, label=lab) for _, _, ls, lab in PLANS]
    # ---- statistics table
    st = pd.DataFrame([r for r in stat_rows if r["case"] == ci]).set_index("plan").drop(columns="case").T
    st = st.dropna(how="all")
    ax2 = fig.add_axes([0.575, 0.03, 0.415, yl - 0.115])
    ax2.axis("off")
    cell = [[i] + [f"{v:.1f}" if np.isfinite(v) else "–" for v in st.loc[i]] for i in st.index]
    tb = ax2.table(cellText=cell, colLabels=["", "Clinical", "Adapted", "Non-adapted"], colWidths=[0.40, 0.20, 0.20, 0.20],
                   loc="upper center", cellLoc="center", bbox=[0.0, 0.40, 1.0, 0.53])
    for r_ in range(1, len(cell) + 1):
        tb[r_, 0].set_text_props(ha="left")
        tb[r_, 0]._loc = "left"
    tb.auto_set_font_size(False), tb.set_fontsize(5.6)
    for (r_, c_), cl in tb.get_celld().items():
        cl.set_linewidth(0.4)
        if r_ == 0:
            cl.set_text_props(weight="bold")
    ax2.set_title("Dose statistics of the three plans\n(evaluated with the clinical structures)", fontsize=7)
    hd[0] = Line2D([], [], color="black", lw=1.2, label="PTV (white in images)")
    if any(n_ == "GTV" for n_, *_ in S):
        hd[1] = Line2D([], [], color="#00B8D9", lw=1.2, label="GTV (cyan, dashed)")
    ax2.legend(handles=hd, fontsize=5.4, loc="lower center", ncol=2, frameon=False, handlelength=2.4,
               bbox_to_anchor=(0.5, 0.0), title="Dose-volume histogram", title_fontsize=6, columnspacing=1.0)
    out = HERE / "figures" / f"Fig_tps_ecran{tag}_cas{ci}"
    fig.savefig(f"{out}.png", dpi=300), fig.savefig(f"{out}.pdf")
    plt.close(fig)
    print(f"case {ci} : Dmean control, max deviation {worst:.1e} Gy ; structures {[s_[0] for s_ in S]}")
pd.DataFrame(stat_rows).round(3).to_csv(HERE / "figures" / f"Fig_tps_ecran{tag}_statistiques.csv", index=False)
