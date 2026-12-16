# -*- coding: utf-8 -*-
"""Experiment P3 (PROTOCOLE_DOSE_PLAN_CLIN.md, sections 7 and 8) : colour-wash dose display in the layout usual in
plan-comparison articles (15/12/2026) : one block per case, one column per
plan (optimised on the clinical structures, on the adapted contours, on the non-adapted contours) ; in each column the
axial plane on top and the coronal and sagittal planes below, through the centre of mass of the clinical PTV.

Colour wash : dose of each voxel on a rainbow scale (the convention of planning systems), drawn only where the dose is
at least 10 % of the nominal 70 Gy, half transparent over the MRI ; one colour bar in Gy. Clinical PTV in white.
Raw voxel values (nearest neighbour, no interpolation, no smoothing). Doses : the provider's 180 Monte Carlo segment
doses weighted by the P3 optimisation (jobs maps / maps-best) ; not the clinical plan. Control : mean dose of every
clinical OAR recomputed from the maps equals the P3 39-case table ; median PTV dose 70 Gy. No case identifier.

    .venv\\Scripts\\python.exe phase8_mrlinac/dose_plan_clin/make_fig_colorwash.py [--best]
Output : figures/Fig_colorwash[_mieux_alignes].png / .pdf
"""
import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib.patheffects as pe
import nibabel as nib
import numpy as np
import pandas as pd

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
import matplotlib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--best", action="store_true")
args = ap.parse_args()
ORG = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]
CLIN = ["LUNG_LEFT", "LUNG_RIGHT", "HEART", "ESOPHAGUS", "SPINAL_CORD", "AORTA"]
PRESC, VMAX, THR, ALPHA = 70.0, 80.0, 7.0, 0.55
PLANS = [("clinical", "dose_clinical", "Plan on the clinical structures"),
         ("adapted", "dose_adapted", "Plan on the adapted contours"),
         ("not adapted", "dose_not_adapted", "Plan on the non-adapted contours")]
REFD, MRD = ROOT / "results/phase5_doserad/totalseg_ct/totalseg_ct/labels", ROOT / "phase5_doserad/_dataset_kaggle_account"
MAPS = [HERE / "kaggle_outputs" / j / "dose_plan_clin" / "maps" for j in ("maps", "maps-best")]
TAB = pd.read_csv(HERE / "kaggle_outputs/full/dose_plan_clin/plan_metrics_per_case.csv")
CMAP = matplotlib.colormaps["jet"]
STROKE = [pe.withStroke(linewidth=1.6, foreground="black")]
if args.best:
    al = pd.read_csv(ROOT / "phase8_mrlinac/contours_cliniques/tables/C_extra_per_case.csv").set_index("case").lungs_dsc_clin_ref
    ids = json.load(open(HERE / "figures/cas_mieux_alignes_per_case.json", encoding="utf-8"))
    picks = [{"case": c, "row": f"Best-aligned case {i}"} for i, c in enumerate(ids.values(), 1)]
    tag = "_mieux_alignes"
else:
    picks = [{"case": p["case"], "row": p["row"]} for p in
             json.load(open(ROOT / "phase8_mrlinac/dose_plan/figures_cases_per_case.json", encoding="utf-8"))]
    tag = ""

blocks = []
for p in picks:
    case = p["case"]
    ref = nib.load(str(REFD / f"{case}_label6.nii.gz"))
    mri = nib.load(str(MRD / f"{case}_mr.nii.gz"))
    assert mri.shape == ref.shape and np.allclose(mri.affine, ref.affine, atol=1e-4)
    clin = np.zeros(ref.shape[:3], np.uint8)
    for k, nm in enumerate(CLIN, start=1):
        m = C.clin_mask(case, [nm], ref)
        if m is not None:
            clin[(clin == 0) & m] = k
    ptv = C.clin_mask(case, C.PTV, ref)
    z = np.load(next(d / f"{case}_plans_per_case.npz" for d in MAPS if (d / f"{case}_plans_per_case.npz").exists()))
    assert np.allclose(z["affine"], ref.affine, atol=1e-3) and (z["target"].astype(bool) == ptv).all()
    D = {s: z[key].astype(np.float64) for s, key, _ in PLANS}
    worst = 0.0
    for s in D:
        t = TAB[(TAB.case == case) & (TAB.plan == f"OAR = {s}") & (TAB.contours == "clinical")].set_index("organ").dmean
        for k, org in enumerate(ORG, start=1):
            if (clin == k).any():
                worst = max(worst, abs(D[s][clin == k].mean() - t[org]))
        assert abs(np.median(D[s][ptv]) - PRESC) < 1e-2
    assert worst < 5e-3, worst
    zooms = nib.as_closest_canonical(nib.Nifti1Image(clin, ref.affine)).header.get_zooms()
    c = lambda a, dt: mf.canon(a, ref.affine, dt)                # noqa: E731
    Cc, Pc = c(clin, np.uint8), c(ptv.astype(np.uint8), np.uint8)
    I = c(np.asarray(mri.dataobj, dtype=np.float32), np.float32)
    Dc = {s: c(D[s], np.float32) for s in D}
    xm, ym, zm = (int(round(v)) for v in np.argwhere(Pc > 0).mean(0))
    bx, by, bz = mf.thorax_box(Cc, zooms)
    lo, hi = np.percentile(I[bx, by, bz], [0.5, 99.5])
    cuts = {"ax": (lambda V: np.fliplr(V[bx, by, zm].T), zooms[0], zooms[1]),
            "co": (lambda V: np.fliplr(V[bx, ym, bz].T), zooms[0], zooms[2]),
            "sa": (lambda V: np.fliplr(V[xm, by, bz].T), zooms[1], zooms[2])}
    blocks.append({"row": p["row"], "lo": lo, "hi": hi, "worst": worst,
                   "v": {n: {"img": f(I), "ptv": f(Pc), "dose": {s: f(Dc[s]) for s in Dc}, "zx": zx, "zy": zy}
                         for n, (f, zx, zy) in cuts.items()}})


def panel(fig, rect, t, s, r, letter=None):
    ax = fig.add_axes(rect, facecolor="black")
    asp = t["zy"] / t["zx"]
    ax.imshow(t["img"], cmap="gray", vmin=r["lo"], vmax=r["hi"], origin="lower", aspect=asp, interpolation="nearest")
    d = t["dose"][s]
    rgba = CMAP(np.clip(d / VMAX, 0, 1))
    rgba[..., 3] = np.where(d >= THR, ALPHA, 0.0)
    ax.imshow(rgba, origin="lower", aspect=asp, interpolation="nearest")
    if t["ptv"].any():
        cs = ax.contour(t["ptv"].astype(float), levels=[0.5], colors=["white"], linewidths=0.9)
        cs.set_path_effects([pe.withStroke(linewidth=1.8, foreground="black")])
    ax.set_xlim(-0.5, t["img"].shape[1] - 0.5), ax.set_ylim(-0.5, t["img"].shape[0] - 0.5)
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("black")
    return ax


# ---- layout : per block, axial (full column width) above coronal + sagittal (side by side)
W = 7.1
LEFT, RIGHT_CB, GAP, COLGAP = 0.30, 0.70, 0.03, 0.06
colw = (W - LEFT - RIGHT_CB - 2 * COLGAP) / 3
heights = []
for r in blocks:
    a, co, sa = r["v"]["ax"], r["v"]["co"], r["v"]["sa"]
    ha = colw * a["img"].shape[0] * a["zy"] / (a["img"].shape[1] * a["zx"])
    rc = co["img"].shape[1] * co["zx"] / (co["img"].shape[0] * co["zy"])
    rs = sa["img"].shape[1] * sa["zx"] / (sa["img"].shape[0] * sa["zy"])
    hb = (colw - GAP) / (rc + rs)
    heights.append((ha, hb, rc, rs))
TOP, BGAP, LAB = 0.30, 0.10, 0.20
H = TOP + sum(ha + GAP + hb + LAB for ha, hb, *_ in heights) + BGAP * (len(blocks) - 1) + 0.05
fig = plt.figure(figsize=(W, H))
y = H - TOP
for bi, (r, (ha, hb, rc, rs)) in enumerate(zip(blocks, heights)):
    for pi, (s, _, lab) in enumerate(PLANS):
        x = LEFT + pi * (colw + COLGAP)
        if bi == 0:
            fig.text((x + colw / 2) / W, (H - 0.12) / H, lab, ha="center", va="center", fontsize=7)
        panel(fig, [x / W, (y - ha) / H, colw / W, ha / H], r["v"]["ax"], s, r)
        yb = y - ha - GAP - hb
        panel(fig, [x / W, yb / H, hb * rc / W, hb / H], r["v"]["co"], s, r)
        panel(fig, [(x + hb * rc + GAP) / W, yb / H, hb * rs / W, hb / H], r["v"]["sa"], s, r)
        fig.text((x + colw / 2) / W, (yb - 0.10) / H, f"({'abcdefghi'[bi * 3 + pi]}) {lab.replace('Plan on the ', '')}",
                 ha="center", va="center", fontsize=6.3)
    fig.text(0.12 / W, (y - (ha + GAP + hb) / 2) / H, r["row"], rotation=90, ha="center", va="center", fontsize=7)
    y -= ha + GAP + hb + LAB + BGAP
cax = fig.add_axes([(W - RIGHT_CB + 0.15) / W, 0.25, 0.10 / W, 0.5])
sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, VMAX), cmap=CMAP)
cb = fig.colorbar(sm, cax=cax)
cb.set_label(f"Dose (Gy), shown from {THR:g} Gy", fontsize=6)
cb.ax.tick_params(labelsize=6)
out = HERE / "figures" / f"Fig_colorwash{tag}"
fig.savefig(f"{out}.png", dpi=300), fig.savefig(f"{out}.pdf")
print("Dmean control, max deviation per case :", [f"{r['worst']:.1e}" for r in blocks], "Gy ;", f"{W:.1f} x {H:.1f} in")
