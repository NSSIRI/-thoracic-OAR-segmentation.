# -*- coding: utf-8 -*-
"""External evaluation of the optimised SegResNet on REAL MR-Linac thoracic MRIs (DoseRAD2026, 0.35 T bSSFP) against the
SILVER-STANDARD reference of phase 5 (6 OAR segmented by TotalSegmentator 2.18 on the planning CT deformably registered
to the MRI ; results/phase5_doserad/totalseg_ct/totalseg_ct/labels). Same method as phase5_doserad/eval_doserad.py :
predictions (preprocessed 1.5 x 1.5 x 3 mm RAS crop) resampled to the native MRI / reference grid by nearest neighbour
in world coordinates (outside the crop = background) ; metrics = functions of phase3_ablation/eval_ablation.py
(overlap_stats, surface_stats, grid_of) loaded by AST ; Surface-DSC tolerance 2 mm ; secondary DSC restricted to the
slices containing lung in the reference.

Input : predictions.zip written by infer_doserad_opt_kaggle.py (cases/<case>/pred_<model>_<member>.nii.gz), models
seg6 (baseline) and opt_ls (optimised), members fold<k>, ensall, ens02.
Control : pred_seg6_ens02 of this run against pred_seg6_ensemble of phase 5 (same two folds, same code) - voxel
agreement per organ, expected close to 1 (tables/control_vs_phase5.csv).
Writes tables/metrics_long.csv (or tables/<tag>_metrics_long.csv).

    .venv\\Scripts\\python.exe phase6_segresnet_opt/doserad/eval_doserad_opt.py <predictions.zip> [tag] [n_proc]
"""
import ast
import gzip
import re
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
from nibabel.processing import resample_from_to
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REF = ROOT / "results/phase5_doserad/totalseg_ct/totalseg_ct/labels"
P5 = ROOT / "results/phase5_doserad/kaggle_account/doserad/cases"
ORGANS = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]
TOL = 2.0


def _load_eval_functions():
    src = (ROOT / "phase3_ablation/eval_ablation.py").read_text(encoding="utf-8")
    keep = [n for n in ast.parse(src).body
            if (isinstance(n, ast.FunctionDef) and n.name in {"_bbox", "surface_stats", "overlap_stats", "grid_of"})
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "STRUCT" for t in n.targets))]
    ns = {"np": np, "ndi": ndi, "cKDTree": cKDTree}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "eval_ablation.py", "exec"), ns)
    return ns


EV = _load_eval_functions()


def load_member(zpath, name):
    with zipfile.ZipFile(zpath) as z:
        return nib.Nifti1Image.from_bytes(gzip.decompress(z.read(name)))


def one_case(args):
    zpath, cid, names = args
    ref = nib.load(str(REF / f"{cid}_label6.nii.gz"))
    G = np.asarray(ref.dataobj).astype(np.uint8)
    sp, vox = EV["grid_of"](ref.affine)
    A = np.asarray(ref.affine)[:3, :3]
    cc = int(np.argmax(np.abs(A[2, :]) / np.linalg.norm(A, axis=0)))       # cranio-caudal axis of the reference grid
    lung_sl = np.moveaxis((G == 1) | (G == 2), cc, -1).any((0, 1))
    rows, ctrl = [], []
    for name in names:
        model, member = re.fullmatch(r".*/pred_(.+)_(fold\d|ensall|ens02)\.nii\.gz", name).groups()
        p = load_member(zpath, name)
        P = np.asarray(resample_from_to(p, (G.shape, ref.affine), order=0, cval=0).dataobj).astype(np.uint8)
        for k, o in enumerate(ORGANS, start=1):
            pc, gc = P == k, G == k
            r = {"case": cid, "model": model, "member": member, "organ": o, **EV["overlap_stats"](pc, gc, vox)}
            s = EV["surface_stats"](pc, gc, sp, TOL)
            r.update(hd95_mm=s["hd95"], hdmax_mm=s["hdmax"], assd_mm=s["assd"], sdsc_2mm=s["sdsc"])
            pt, gt = np.moveaxis(pc, cc, -1)[..., lung_sl], np.moveaxis(gc, cc, -1)[..., lung_sl]
            n = pt.sum() + gt.sum()
            r["dsc_lung_slices"] = 2 * (pt & gt).sum() / n if gt.any() else np.nan
            rows.append(r)
        old = P5 / cid / "pred_seg6_ensemble.nii.gz"
        if model == "seg6" and member == "ens02" and old.exists():
            a, b = np.asarray(p.dataobj).astype(np.uint8), np.asarray(nib.load(str(old)).dataobj).astype(np.uint8)
            same = a.shape == b.shape and np.allclose(p.affine, nib.load(str(old)).affine, atol=1e-4)
            for k, o in enumerate(ORGANS, start=1):
                n = (a == k).sum() + (b == k).sum() if same else 0
                ctrl.append({"case": cid, "organ": o, "same_grid": bool(same),
                             "dice_new_vs_phase5": float(2 * ((a == k) & (b == k)).sum() / n) if n else np.nan,
                             "voxels_different": int((a != b).sum()) if same else -1})
    return rows, ctrl


def main():
    zpath = Path(sys.argv[1]).resolve()
    tag = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].isdigit() else ""
    nproc = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 4
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.endswith(".nii.gz")]
    by_case = {}
    for n in names:
        by_case.setdefault(re.search(r"(1THB\d{3})", n).group(1), []).append(n)
    missing = [c for c in by_case if not (REF / f"{c}_label6.nii.gz").exists()]
    assert not missing, f"missing reference : {missing}"
    print(f"{len(by_case)} cases, {len(names)} masks", flush=True)
    with Pool(nproc) as pool:
        res = pool.map(one_case, [(str(zpath), c, sorted(v)) for c, v in sorted(by_case.items())])
    d = pd.DataFrame([r for rows, _ in res for r in rows])
    c = pd.DataFrame([r for _, ctrl in res for r in ctrl])
    out = HERE / "tables"
    out.mkdir(exist_ok=True)
    pre = f"{tag}_" if tag else ""
    d.sort_values(["model", "member", "case", "organ"]).to_csv(out / f"{pre}metrics_long.csv", index=False)
    pd.set_option("display.width", 250)
    print(d.groupby(["model", "member", "organ"]).dsc.median().unstack()[ORGANS].round(3).to_string())
    print("\nPatient-mean DSC (mean of the 6 OAR), mean over the cases :")
    print(d.groupby(["model", "member", "case"]).dsc.mean().groupby(["model", "member"]).agg(["mean", "median", "count"]).round(4).to_string())
    if len(c):
        c.to_csv(out / f"{pre}control_vs_phase5.csv", index=False)
        print(f"\nControl seg6 ens02 against phase 5 : same grid {bool(c.same_grid.all())}, minimum Dice "
              f"{c.dice_new_vs_phase5.min():.6f}, different voxels (max per case) {c.groupby('case').voxels_different.first().max()}")


if __name__ == "__main__":
    main()
