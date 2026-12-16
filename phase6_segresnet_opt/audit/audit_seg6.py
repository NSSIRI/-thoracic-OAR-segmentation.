# -*- coding: utf-8 -*-
"""Audit of the current SegResNet 6-OAR model (seg6, seed 42) before optimisation. Read-only on data_6oar/ and results/.

For each of the 115 patients (prediction of the fold in which the patient is in validation, native label grid):
  A. control : DSC / HD95 / Surface-DSC recomputed with the functions of phase3_ablation/eval_ablation.py
     (must reproduce metrics_long.csv, space = native) ;
  B. post-processing : same metrics after keeping the largest 26-connected component of each organ ;
  C. error budget : FP / FN volumes, number of components, fraction of the prediction outside the largest one ;
  D. tubular organs (oesophagus, cord, aorta) : sensitivity per cranio-caudal third of the reference, and fraction
     of the prediction lying beyond the cranio-caudal extent of the reference ;
  E. resolution ceiling : reference label -> training grid (RAS, Spacingd nearest, as in training) -> back to the
     native grid with eval_ablation.resample_to_native ; DSC against the reference = best DSC a model could reach
     at that spacing with this evaluation pipeline.
Writes tables/audit_metrics.csv, tables/audit_ceiling.csv, tables/audit_meta.csv.

    .venv\\Scripts\\python.exe phase6_segresnet_opt/audit/audit_seg6.py [n_processes]
"""
import ast
import gzip
import importlib.util
import re
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import scipy.ndimage as ndi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TAB = HERE / "tables"
ORG = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]
TUBULAR = {"oesophage", "moelle", "aorte"}
STRUCT26 = ndi.generate_binary_structure(3, 3)
SPACINGS = [(1.5, 1.5, 3.0), (1.2, 1.2, 3.0), (1.0, 1.0, 3.0), (1.5, 1.5, 1.5), (1.2, 1.2, 2.0)]
SURF_TOL_MM = 2.0

spec = importlib.util.spec_from_file_location("mt", ROOT / "phase4_6oar/thorax/metrics_thorax.py")
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)
EV = mt.EV

_R2N = None


def resample_to_native(*a, **k):
    """eval_ablation.resample_to_native, extracted verbatim (ast) with the same globals as in the evaluation."""
    global _R2N
    if _R2N is None:
        import torch
        from monai.data import MetaTensor
        from monai.transforms import ResampleToMatch
        src = (ROOT / "phase3_ablation/eval_ablation.py").read_text(encoding="utf-8")
        keep = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "resample_to_native"]
        ns = {"np": np, "torch": torch, "MetaTensor": MetaTensor,
              "resample": ResampleToMatch(mode="nearest", padding_mode="zeros")}
        exec(compile(ast.Module(body=keep, type_ignores=[]), "eval_ablation.py", "exec"), ns)
        _R2N = ns["resample_to_native"]
    return _R2N(*a, **k)


def tasks():
    out = []
    runs = sorted((ROOT / "results/phase3_ablation").glob("*/abl18m-seg6-s42-f*/ablation_eval"))
    assert len(runs) == 5, runs
    for rd in runs:
        fold = int(re.search(r"-f(\d)/", str(rd).replace("\\", "/") + "/").group(1))
        with zipfile.ZipFile(rd / "predictions.zip") as z:
            for m in z.namelist():
                if m.endswith("_pred.nii.gz"):
                    out.append((str(rd), m, fold))
    return out


def lcc(m):
    lab, n = ndi.label(m, structure=STRUCT26)
    if n <= 1:
        return m, int(n), 0.0 if n else np.nan
    sizes = ndi.sum_labels(np.ones_like(lab, dtype=np.int32), lab, index=np.arange(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1), int(n), float(1 - sizes.max() / sizes.sum())


def metr(p, g, sp, vox, prefix):
    o = EV["overlap_stats"](p, g, vox)
    s = EV["surface_stats"](p, g, sp, SURF_TOL_MM)
    return {f"dsc_{prefix}": o["dsc"], f"hd95_{prefix}": s["hd95"], f"sdsc_{prefix}": s["sdsc"],
            f"prec_{prefix}": o["precision"], f"rec_{prefix}": o["recall"]}


def work(t):
    rd, member, fold = t
    pid = re.search(r"(PATIENT_s\d+)_pred", member).group(1)
    with zipfile.ZipFile(Path(rd) / "predictions.zip") as z:
        pn = nib.Nifti1Image.from_bytes(gzip.decompress(z.read(member)))
    lab_path = str(ROOT / "data_6oar" / pid / "label.nii.gz")
    gn = nib.load(lab_path)
    P = np.asarray(pn.dataobj).astype(np.uint8)
    G = np.rint(np.asanyarray(gn.dataobj)).astype(np.uint8)
    aff = np.asarray(gn.affine, float)
    assert P.shape == G.shape and np.allclose(pn.affine, aff, atol=1e-3), pid
    sp, vox = EV["grid_of"](aff)
    ax = mt.cc_axis(aff)
    up = aff[2, ax] > 0                      # True : increasing index along ax = cranial
    other = tuple(i for i in range(3) if i != ax)
    rows = []
    for c, o in enumerate(ORG, start=1):
        p, g = P == c, G == c
        r = {"fold": fold, "patient_id": pid, "organ": o}
        r.update(metr(p, g, sp, vox, "base"))
        pl, n, frac = lcc(p)
        r.update(metr(pl, g, sp, vox, "lcc"))
        r.update({"n_cc": n, "frac_out_lcc": frac, "vol_gt_ml": float(g.sum() * vox), "vol_pred_ml": float(p.sum() * vox),
                  "fp_ml": float((p & ~g).sum() * vox), "fn_ml": float((~p & g).sum() * vox)})
        if o in TUBULAR and g.any():
            gs = np.flatnonzero(g.any(axis=other))
            lo, hi = int(gs.min()), int(gs.max())
            edges = np.linspace(lo, hi + 1, 4)
            prof_g = g.sum(axis=other).astype(float)
            prof_tp = (p & g).sum(axis=other).astype(float)
            prof_p = p.sum(axis=other).astype(float)
            names = ["caudal", "middle", "cranial"] if up else ["cranial", "middle", "caudal"]
            for k, nm in enumerate(names):
                a, b = int(round(edges[k])), int(round(edges[k + 1]))
                den = prof_g[a:b].sum()
                r[f"rec_{nm}"] = float(prof_tp[a:b].sum() / den) if den else np.nan
            beyond = prof_p[:lo].sum() + prof_p[hi + 1:].sum()
            r["pred_beyond_frac"] = float(beyond / prof_p.sum()) if prof_p.sum() else np.nan
            r["gt_extent_mm"] = float((hi - lo + 1) * sp[ax])
            ps = np.flatnonzero(prof_p > 0)
            r["pred_extent_mm"] = float((ps.max() - ps.min() + 1) * sp[ax]) if len(ps) else 0.0
        rows.append(r)

    # E. resolution ceiling
    from monai.transforms import Compose, EnsureChannelFirstd, LoadImaged, Orientationd, Spacingd
    ceil = []
    for s in SPACINGS:
        tf = Compose([LoadImaged(keys=["label"]), EnsureChannelFirstd(keys=["label"]),
                      Orientationd(keys=["label"], axcodes="RAS"), Spacingd(keys=["label"], pixdim=s, mode="nearest")])
        lab = tf({"label": lab_path})["label"]
        arr = np.rint(lab[0].numpy()).astype(np.uint8)
        back = resample_to_native(arr, lab.affine.clone(), aff, G.shape)
        for c, o in enumerate(ORG, start=1):
            ceil.append({"patient_id": pid, "organ": o, "spacing": "x".join(str(v) for v in s),
                         "dsc_ceiling": EV["overlap_stats"](back == c, G == c, vox)["dsc"],
                         "n_vox_resampled": int((arr == c).sum())})
    o_ras = nib.io_orientation(aff)
    perm = [int(np.where(o_ras[:, 0] == i)[0][0]) for i in range(3)]
    meta = {"patient_id": pid, "fold": fold, "sp_R": sp[perm[0]], "sp_A": sp[perm[1]], "sp_S": sp[perm[2]],
            "n_R": G.shape[perm[0]], "n_A": G.shape[perm[1]], "n_S": G.shape[perm[2]],
            "thick_axis": "RAS"[int(np.argmax([sp[perm[0]], sp[perm[1]], sp[perm[2]]]))], "cc_axis_spacing": sp[ax]}
    return rows, ceil, meta


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    TAB.mkdir(exist_ok=True)
    T = tasks()
    print(f"{len(T)} predictions", flush=True)
    R, C, M = [], [], []
    with Pool(nproc) as pool:
        for i, (a, b, m) in enumerate(pool.imap_unordered(work, T, chunksize=1), 1):
            R += a
            C += b
            M.append(m)
            if i % 10 == 0:
                print(f"  {i}/{len(T)}", flush=True)
    pd.DataFrame(R).sort_values(["fold", "patient_id", "organ"]).to_csv(TAB / "audit_metrics.csv", index=False)
    pd.DataFrame(C).sort_values(["patient_id", "organ", "spacing"]).to_csv(TAB / "audit_ceiling.csv", index=False)
    pd.DataFrame(M).sort_values("patient_id").to_csv(TAB / "audit_meta.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
