# -*- coding: utf-8 -*-
"""Experiment C (post hoc) - automatic contours against the clinical planning structures of DoseRAD2026-structures.
Follows PROTOCOLE_CONTOURS_CLINIQUES.md (written before any comparison). Local, CPU only.
Outputs : tables/C_per_case.csv (per-case, not versioned : CC BY-NC 4.0), tables/C_summary.json, tables/C_per_oar.csv.

    .venv\\Scripts\\python.exe phase8_mrlinac/contours_cliniques/analyse_contours_cliniques.py
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from nibabel.processing import resample_from_to
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase6_segresnet_opt" / "doserad"))
import eval_doserad_opt as ev  # noqa: E402

EV, ORGANS, TOL = ev.EV, ev.ORGANS, ev.TOL
REF = ROOT / "results/phase5_doserad/totalseg_ct/totalseg_ct/labels"
CON = ROOT / "phase8_mrlinac/dose_plan/_contours_dataset"
STR = ROOT / "data_doserad2026/structures"
MAPS = ROOT / "phase8_mrlinac/dose_plan/kaggle_outputs"
CLIN = dict(zip(ORGANS, ["LUNG_LEFT", "LUNG_RIGHT", "HEART", "ESOPHAGUS", "SPINAL_CORD", "AORTA"]))
PTV = ["PTV", "PTV1", "PTV2", "PTV3", "PTV_UNION", "PTVUNION"]
GTV = ["GTV", "GTV1", "GTV2", "GTV3", "GTV4", "GTV_UNION"]
SETS = {"reference": None, "adapted": "_adapted", "not adapted": "_notadapted"}


def clin_mask(case, names, ref):
    out = None
    for n in names:
        p = STR / case / "structures" / f"{n}.nrrd"
        if not p.exists():
            continue
        im = sitk.ReadImage(str(p))
        a = sitk.GetArrayFromImage(im).transpose(2, 1, 0)                      # x, y, z
        D = np.array(im.GetDirection()).reshape(3, 3) * np.array(im.GetSpacing())
        aff = np.eye(4)
        aff[:3, :3], aff[:3, 3] = D, im.GetOrigin()
        aff = np.diag([-1, -1, 1, 1]) @ aff                                    # LPS -> RAS
        m = np.asarray(resample_from_to(nib.Nifti1Image((a > 0).astype(np.uint8), aff),
                                        (ref.shape[:3], ref.affine), order=0, cval=0).dataobj) > 0
        out = m if out is None else out | m
    return out


def one(case):
    ref = nib.load(str(REF / f"{case}_label6.nii.gz"))
    L = {"reference": np.asarray(ref.dataobj).astype(np.uint8)}
    for s, suf in SETS.items():
        if suf:
            L[s] = np.asarray(nib.load(str(CON / f"{case}{suf}.nii.gz")).dataobj).astype(np.uint8)
            assert L[s].shape == L["reference"].shape
    sp, vox = EV["grid_of"](ref.affine)
    A = np.asarray(ref.affine)[:3, :3]
    cc = int(np.argmax(np.abs(A[2, :]) / np.linalg.norm(A, axis=0)))
    rows = []
    for k, o in enumerate(ORGANS, start=1):
        C = clin_mask(case, [CLIN[o]], ref)
        if C is None or not C.any():
            continue
        sl = np.moveaxis(C, cc, -1).any((0, 1))
        for s, lab in L.items():
            P = lab == k
            for scope, (p, c) in {"whole": (P, C), "matched": (np.moveaxis(P, cc, -1)[..., sl],
                                                              np.moveaxis(C, cc, -1)[..., sl])}.items():
                if scope == "matched":
                    spm = tuple(np.array(sp)[[i for i in range(3) if i != cc] + [cc]])
                    st = EV["surface_stats"](p, c, spm, TOL)
                else:
                    st = EV["surface_stats"](p, c, sp, TOL)
                r = {"case": case, "organ": o, "contours": s, "scope": scope, **EV["overlap_stats"](p, c, vox),
                     "hd95_mm": st["hd95"], "assd_mm": st["assd"], "sdsc_2mm": st["sdsc"],
                     "clin_slices": int(sl.sum()), "clin_cm3": float(C.sum() * vox)}
                rows.append(r)
    extra = {"case": case}
    lc = clin_mask(case, ["LUNG_LEFT", "LUNG_RIGHT"], ref)
    lr = (L["reference"] == 1) | (L["reference"] == 2)
    extra["lungs_dsc_clin_ref"] = float(2 * (lc & lr).sum() / (lc.sum() + lr.sum())) if lc is not None else np.nan
    extra["lungs_n_clin"] = sum((STR / case / "structures" / f"{n}.nrrd").exists() for n in ("LUNG_LEFT", "LUNG_RIGHT"))
    canal = clin_mask(case, ["SPINALKANAL"], ref)
    if canal is not None:
        sl = np.moveaxis(canal, cc, -1).any((0, 1))
        for s, lab in L.items():
            m = np.moveaxis(lab == 5, cc, -1)[..., sl]
            extra[f"cord_in_canal_{s}"] = float((m & np.moveaxis(canal, cc, -1)[..., sl]).sum() / m.sum()) if m.any() else np.nan
    for nm, names in (("ptv", PTV), ("gtv", GTV)):
        T = clin_mask(case, names, ref)
        extra[f"{nm}_cm3"] = float(T.sum() * vox) if T is not None else np.nan
        if nm == "ptv" and T is not None:
            extra["ptv_in_reference_oar"] = float((L["reference"][T] > 0).mean())
            extra["ptv_in_reference_lung"] = float(np.isin(L["reference"][T], [1, 2]).mean())
            for f in MAPS.rglob(f"{case}_plans_per_case.npz"):
                z = np.load(f)
                if z["target"].shape == T.shape:
                    a = z["target"] > 0
                    extra["assumed_dsc_ptv"] = float(2 * (a & T).sum() / (a.sum() + T.sum()))
                    extra["assumed_in_ptv"] = float((a & T).sum() / a.sum())
                break
    return rows, extra


def boot(x, n=10000, seed=0):
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    cases = sorted(p.name.split("_label6")[0] for p in REF.glob("1THB*_label6.nii.gz"))
    assert len(cases) == 39
    with Pool(4) as pool:
        res = pool.map(one, cases)
    df = pd.DataFrame([r for rows, _ in res for r in rows])
    ex = pd.DataFrame([e for _, e in res])
    info = pd.read_csv(ROOT / "phase8_mrlinac/dose_plan/kaggle_outputs/full/dose_plan/plan_info_per_case.csv")
    t80 = info[info.threshold == 0.8].drop_duplicates("case").set_index("case").target_voxels * 0.008
    ex["assumed_cm3"] = ex.case.map(t80)
    (HERE / "tables").mkdir(exist_ok=True)
    df.to_csv(HERE / "tables/C_per_case.csv", index=False)
    ex.to_csv(HERE / "tables/C_extra_per_case.csv", index=False)
    S = {"n_cases": 39, "alignment_lungs_dsc": {"median": float(ex.lungs_dsc_clin_ref.median()),
                                                 "min": float(ex.lungs_dsc_clin_ref.min()),
                                                 "max": float(ex.lungs_dsc_clin_ref.max()),
                                                 "n_below_0.90": int((ex.lungs_dsc_clin_ref < 0.90).sum()),
                                                 "n": int(ex.lungs_dsc_clin_ref.notna().sum())}}
    for scope in ("matched", "whole"):
        d = df[df.scope == scope]
        pc = d.groupby(["case", "contours"]).dsc.mean().unstack()
        for tag, keep in (("all", pc.index), ("aligned", ex[ex.lungs_dsc_clin_ref >= 0.90].case)):
            q = pc.loc[pc.index.isin(keep)]
            diff = (q["adapted"] - q["not adapted"]).to_numpy()
            S[f"primary_{scope}_{tag}"] = {
                "n": int(len(q)), "mean_reference": float(q["reference"].mean()), "mean_adapted": float(q["adapted"].mean()),
                "mean_not_adapted": float(q["not adapted"].mean()), "diff": float(diff.mean()), "ci95": boot(diff),
                "wilcoxon_p": float(wilcoxon(diff).pvalue), "better": int((diff > 0).sum()), "worse": int((diff < 0).sum())}
    g = df.groupby(["scope", "organ", "contours"])
    per = g.agg(n=("dsc", "size"), dsc_median=("dsc", "median"), dsc_min=("dsc", "min"), dsc_max=("dsc", "max"),
                hd95_median=("hd95_mm", "median"), assd_median=("assd_mm", "median"), sdsc_median=("sdsc_2mm", "median"),
                clin_slices_median=("clin_slices", "median")).reset_index()
    w = df.pivot_table(index=["scope", "organ", "case"], columns="contours", values="dsc")
    dd = (w["adapted"] - w["not adapted"]).groupby(level=[0, 1]).median().rename("dsc_diff_median_adapted_minus_not")
    per = per.merge(dd.reset_index(), on=["scope", "organ"])
    per.to_csv(HERE / "tables/C_per_oar.csv", index=False)
    S["canal"] = {c: {"n": int(ex[c].notna().sum()), "median": float(ex[c].median())}
                  for c in ex.columns if c.startswith("cord_in_canal")}
    r = (ex.ptv_cm3 / ex.assumed_cm3).dropna()
    S["target"] = {"n_ptv": int(ex.ptv_cm3.notna().sum()), "ptv_cm3_median": float(ex.ptv_cm3.median()),
                   "ptv_cm3_range": [float(ex.ptv_cm3.min()), float(ex.ptv_cm3.max())],
                   "n_gtv": int(ex.gtv_cm3.notna().sum()), "gtv_cm3_median": float(ex.gtv_cm3.median()),
                   "gtv_cm3_range": [float(ex.gtv_cm3.min()), float(ex.gtv_cm3.max())],
                   "assumed_cm3_median": float(ex.assumed_cm3.median()),
                   "ratio_ptv_over_assumed_median": float(r.median()), "ratio_range": [float(r.min()), float(r.max())],
                   "ptv_in_reference_oar_median": float(ex.ptv_in_reference_oar.median()),
                   "ptv_in_reference_lung_median": float(ex.ptv_in_reference_lung.median()),
                   "assumed_vs_ptv": ex[["assumed_dsc_ptv", "assumed_in_ptv"]].dropna().round(3).to_dict("list")
                   if "assumed_dsc_ptv" in ex else {}}
    (HERE / "tables/C_summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(S, indent=1))
    print(per.round(3).to_string())


if __name__ == "__main__":
    main()
