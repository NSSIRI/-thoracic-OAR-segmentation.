# -*- coding: utf-8 -*-
"""Figure (14/12/2026) : MRI of the three cases of JIIM Fig. 10 with, in four panels, the
CT-derived reference, the adapted and the non-adapted contours and the clinical planning structures (DoseRAD2026-
structures, not aligned with the images : experiment C), each with the clinical PTV (white). Axial and coronal planes
through the centre of mass of the PTV. Raw voxels : contour = outline of the mask (level 0.5), no interpolation,
no smoothing. No case identifier.
Inputs (read only) : figures_cases_per_case.json of dose_plan, reference labels, MRI, contours of the models,
data_doserad2026/structures (masks read with clin_mask of experiment C).
Output : phase8_mrlinac/dose_plan_clin/figures/Fig_contours_cliniques_ptv.png and .pdf
"""
import importlib.util
import json
from pathlib import Path

import matplotlib.patheffects as pe
import nibabel as nib
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "phase8_mrlinac" / "dose_plan"
def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
mf = load("mf", ROOT / "paper/dlas_6oar_v4/make_figures_v4.py")
C = load("C", ROOT / "phase8_mrlinac/contours_cliniques/analyse_contours_cliniques.py")
plt = mf.plt
OAR = ["Left lung", "Right lung", "Heart", "Oesophagus", "Spinal cord", "Aorta"]
COLORS = ["#0072B2", "#009E73", "#D55E00", "#F0E442", "#56B4E9", "#CC79A7"]
CLIN = ["LUNG_LEFT", "LUNG_RIGHT", "HEART", "ESOPHAGUS", "SPINAL_CORD", "AORTA"]
STROKE = [pe.withStroke(linewidth=1.5, foreground="black")]
REFD, MRD = ROOT / "results/phase5_doserad/totalseg_ct/totalseg_ct/labels", ROOT / "phase5_doserad/_dataset_kaggle_account"
import sys
BEST = "--best" in sys.argv                                   # protocol P3, section 8 : best-aligned cases
if BEST:
    import pandas as pd
    al = pd.read_csv(ROOT / "phase8_mrlinac/contours_cliniques/tables/C_extra_per_case.csv").set_index("case").lungs_dsc_clin_ref
    ids = json.load(open(ROOT / "phase8_mrlinac/dose_plan_clin/figures/cas_mieux_alignes_per_case.json", encoding="utf-8"))
    picks = [{"case": c, "row": f"Best-aligned case {i}\n(lung DSC {al[c]:.3f})"} for i, c in enumerate(ids.values(), 1)]
else:
    picks = json.load(open(P / "figures_cases_per_case.json", encoding="utf-8"))
SETS = ["CT-derived reference", "Adapted model", "Non-adapted model", "Clinical structures"]

rows = []
for p in picks:
    case = p["case"]
    ref = nib.load(str(REFD / f"{case}_label6.nii.gz"))
    mri = nib.load(str(MRD / f"{case}_mr.nii.gz"))
    assert mri.shape == ref.shape and np.allclose(mri.affine, ref.affine, atol=1e-4)
    L = [np.asarray(ref.dataobj).astype(np.uint8)]
    for suffix in ("_adapted", "_notadapted"):
        im = nib.load(str(P / "_contours_dataset" / f"{case}{suffix}.nii.gz"))
        assert im.shape == ref.shape and np.allclose(im.affine, ref.affine, atol=1e-3)
        L.append(np.asarray(im.dataobj).astype(np.uint8))
    clin = np.zeros(ref.shape[:3], np.uint8)
    for k, nm in enumerate(CLIN, start=1):
        m = C.clin_mask(case, [nm], ref)
        if m is not None:
            clin[(clin == 0) & m] = k
    L.append(clin)
    ptv = C.clin_mask(case, C.PTV, ref)
    assert ptv is not None and ptv.any()
    zooms = nib.as_closest_canonical(nib.Nifti1Image(L[0], ref.affine)).header.get_zooms()
    c = lambda a, dt: mf.canon(a, ref.affine, dt)                # noqa: E731
    Lc = [c(x, np.uint8) for x in L]
    T = c(ptv.astype(np.uint8), np.uint8)
    I = c(np.asarray(mri.dataobj, dtype=np.float32), np.float32)
    xm, ym, zm = (int(round(v)) for v in np.argwhere(T > 0).mean(0))
    bx, by, bz = mf.thorax_box(Lc[0], zooms)
    lo, hi = np.percentile(I[bx, by, bz], [0.5, 99.5])
    views = {"Axial": (lambda V: np.fliplr(V[bx, by, zm].T), zooms[0], zooms[1]),
             "Coronal": (lambda V: np.fliplr(V[bx, ym, bz].T), zooms[0], zooms[2])}
    rows.append({"row": p["row"], "lo": lo, "hi": hi, "present": [k for k in range(1, 7) if (clin == k).any()],
                 "v": {n: {"img": f(I), "L": [f(x) for x in Lc], "T": f(T), "zx": zx, "zy": zy} for n, (f, zx, zy) in views.items()}})

fig, axs = plt.subplots(len(rows) * 2, 4, figsize=(7.1, 1.75 * 2 * len(rows) + 0.5))
for ri, r in enumerate(rows):
    for vi, n in enumerate(("Axial", "Coronal")):
        t = r["v"][n]
        for si in range(4):
            ax = axs[2 * ri + vi, si]
            ax.imshow(t["img"], cmap="gray", vmin=r["lo"], vmax=r["hi"], origin="lower", aspect=t["zy"] / t["zx"], interpolation="nearest")
            for k, col in enumerate(COLORS, start=1):
                msk = t["L"][si] == k
                if msk.any():
                    ax.contour(msk.astype(float), levels=[0.5], colors=[col], linewidths=0.8)
            if t["T"].any():
                cs = ax.contour(t["T"].astype(float), levels=[0.5], colors=["white"], linewidths=1.0)
                cs.set_path_effects([pe.withStroke(linewidth=2.0, foreground="black")])
            ax.axis("off")
            if ri == 0 and vi == 0:
                ax.set_title(SETS[si], fontsize=7)
            if si == 0:
                ax.text(-0.06, 0.5, f"{r['row']}, {n.lower()}", transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=6.5)
handles = [Line2D([], [], color=c_, lw=1.2, label=o) for o, c_ in zip(OAR, COLORS)] + \
          [Line2D([], [], color="white", lw=1.4, path_effects=[pe.withStroke(linewidth=2.4, foreground="black")], label="Clinical PTV")]
fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=6, frameon=False)
fig.subplots_adjust(left=0.05, right=0.995, top=0.965, bottom=0.04, wspace=0.03, hspace=0.04)
out = ROOT / ("phase8_mrlinac/dose_plan_clin/figures/Fig_contours_cliniques_ptv" + ("_mieux_alignes" if BEST else ""))
fig.savefig(f"{out}.png", dpi=300); fig.savefig(f"{out}.pdf")
print("clinical organs present per row :", [[OAR[k - 1] for k in r["present"]] for r in rows])
