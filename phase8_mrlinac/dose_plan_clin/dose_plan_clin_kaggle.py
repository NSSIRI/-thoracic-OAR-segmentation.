# -*- coding: utf-8 -*-
"""Experiment P3 (PROTOCOLE_DOSE_PLAN_CLIN.md, 14/12/2026) : same code as dose_plan_ptv/dose_plan_ptv_kaggle.py, generated
by _generer_script.py ; a fourth contour set "clinical" (clinical OAR of DoseRAD2026-structures) ; the OAR terms of every
plan are restricted to the organs present in the clinical structures of the case. P2 docstring follows.

Experiment P2 (PROTOCOLE_DOSE_PLAN_PTV.md, 14/12/2026) : same code as dose_plan/dose_plan_kaggle.py, generated from it
by _generer_script.py, with ONE difference : the target is the clinical PTV of DoseRAD2026-structures (union of the masks
named PTV, PTV1, PTV2, PTV3, PTV_UNION, PTVUNION, nearest neighbour on the reference grid) instead of the assumed target.
The 80 % assumed target is recomputed only to describe its overlap with the PTV. Original docstring follows.

Experiment P - irradiation recomputed on the MR-Linac cases by re-optimising the weights of the released segment doses
(PROTOCOLE_DOSE_PLAN.md, 05/12/2026, written before any segment dose was read). CPU only, no model.

For each thoracic case of DoseRAD2026 (Hugging Face LMUK-RADONC-PHYS-RES/DoseRAD2026, CC BY-NC 4.0) : downloads the 180
segment doses of the central arc, brings them to the grid of the reference label, defines the assumed target T (largest
connected component of the equal-weight sum >= THR of its maximum), then computes four plans (non-negative segment
weights) : no OAR term, OAR = reference contours, OAR = adapted contours, OAR = not-adapted contours. Each plan dose is
scaled so that the median dose of T is PRESC Gy and its OAR indices are computed with the three contour sets. The
segments are deleted ; only tables are written. One case at a time on the disk.

Inputs under INPUT_ROOT : <case>_label6.nii.gz (reference) and <case>_adapted.nii.gz / <case>_notadapted.nii.gz
(predictions already on the grid of the reference, made by prepare_contours.py).
Outputs (OUT) : plan_metrics_per_case.csv, plan_info_per_case.csv, run_info.json, errors.log ; for the cases of MAPS,
maps/<case>_plans_per_case.npz (dose of the three OAR plans at the primary threshold on the reference grid, float32, Gy ;
assumed target ; segment weights) for the figures.
DOSE_CASES (optional) : comma-separated case names. DOSE_FAKE=1 : synthetic segments (CPU test only).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

# =====================================================================
# TO ADJUST (filled in by launch_dose_plan.py)
# =====================================================================
INPUT_ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/dose_plan_clin")
TMP = Path("/kaggle/tmp/dose_dl")
PRESC = 70.0                       # Gy, median dose of the assumed target
THRESHOLDS = ["ptv"]               # the target is the clinical PTV (protocol P2)
PTV_NAMES = {"PTV", "PTV1", "PTV2", "PTV3", "PTV_UNION", "PTVUNION"}
REPO_STRUCT = "LMUK-RADONC-PHYS-RES/DoseRAD2026-structures"
CLIN_NAMES = ["LUNG_LEFT", "LUNG_RIGHT", "HEART", "ESOPHAGUS", "SPINAL_CORD", "AORTA"]   # label k = CLIN_NAMES[k - 1]
A_NORMAL = 0.1                     # weight of the normal-tissue term
B_OAR = 1.0                        # weight of each OAR term
B_SENS = 4.0                       # sensitivity : B_OAR multiplied by this factor (primary threshold only)
N_CASES = 39
CASES = []                         # empty = every case ; else the listed cases (pilot job)
MAPS = []                          # cases whose full plan doses are exported (figures ; addendum of 06/12/2026)
# =====================================================================

REPO = "LMUK-RADONC-PHYS-RES/DoseRAD2026"
FAKE = os.environ.get("DOSE_FAKE") == "1"
ONLY = [c for c in os.environ.get("DOSE_CASES", "").split(",") if c] or list(CASES)
ORG = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]        # label k = ORG[k - 1]
FILE_SETS = {"reference": "_label6", "adapted": "_adapted", "not adapted": "_notadapted"}
SETS = {**FILE_SETS, "clinical": None}
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()

if not FAKE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "SimpleITK"], check=False)
import nibabel as nib                                   # noqa: E402
import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402
from nibabel.processing import resample_from_to         # noqa: E402
from scipy import ndimage                               # noqa: E402
from scipy.linalg import cholesky, solve_triangular     # noqa: E402
from scipy.optimize import nnls                         # noqa: E402


def log_error(msg):
    print(f"[ERROR] {msg}", flush=True)
    with open(OUT / "errors.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def dose_on(ref, path):
    """Segment dose (MetaImage, LPS) on the grid of the reference label (NIfTI, RAS) ; same function as dose_oar."""
    import SimpleITK as sitk
    img = sitk.ReadImage(str(path))
    a = np.transpose(sitk.GetArrayFromImage(img).astype(np.float32), (2, 1, 0))
    aff = np.eye(4)
    aff[:3, :3] = np.array(img.GetDirection()).reshape(3, 3) * np.array(img.GetSpacing())
    aff[:3, 3] = img.GetOrigin()
    aff[:2] *= -1
    if a.shape == ref.shape[:3] and np.allclose(aff, ref.affine, atol=1e-2):
        return a
    return np.asarray(resample_from_to(nib.Nifti1Image(a, aff), (ref.shape[:3], ref.affine), order=1, cval=0).dataobj
                      ).astype(np.float32)


def fake_segments(ref, n=24):
    """Synthetic beams crossing at the centre of the grid (CPU test only)."""
    sh = ref.shape[:3]
    g = np.stack(np.meshgrid(*[np.arange(s, dtype=np.float32) for s in sh], indexing="ij"), -1) - np.array(sh) / 2
    for i in range(n):
        t = np.pi * i / n
        u = np.array([np.cos(t), np.sin(t), 0], np.float32)
        r2 = (g ** 2).sum(-1) - (g @ u) ** 2
        yield (np.exp(-r2 / (2 * (4 + i % 3) ** 2)) * np.exp(-0.01 * (g @ u + sh[0] / 2))).astype(np.float32)


def mask_on(ref, path):
    """Binary structure (NRRD, LPS) on the grid of the reference label, nearest neighbour."""
    import SimpleITK as sitk
    img = sitk.ReadImage(str(path))
    a = np.transpose(sitk.GetArrayFromImage(img) > 0, (2, 1, 0)).astype(np.uint8)
    aff = np.eye(4)
    aff[:3, :3] = np.array(img.GetDirection()).reshape(3, 3) * np.array(img.GetSpacing())
    aff[:3, 3] = img.GetOrigin()
    aff[:2] *= -1
    return np.asarray(resample_from_to(nib.Nifti1Image(a, aff), (ref.shape[:3], ref.affine), order=0, cval=0).dataobj) > 0


def ptv_of(case, ref):
    """Union of the PTV masks of the case (name rule of the protocol) ; None if the case has none."""
    from huggingface_hub import snapshot_download
    d = TMP.parent / "struct_dl"
    shutil.rmtree(d, ignore_errors=True)
    snapshot_download(REPO_STRUCT, repo_type="dataset", local_dir=str(d),
                      allow_patterns=[f"photon/training/{case}/structures/*.nrrd"])
    allf = sorted((d / "photon" / "training" / case / "structures").glob("*.nrrd"))
    files = [f for f in allf if f.stem.upper() in PTV_NAMES]
    out = None
    for f in files:
        m = mask_on(ref, f)
        out = m if out is None else out | m
    clin = np.zeros(ref.shape[:3], np.uint8)
    for k, nm in enumerate(CLIN_NAMES, start=1):
        for f in allf:
            if f.stem.upper() == nm:
                clin[(clin == 0) & mask_on(ref, f)] = k                # first organ in CLIN_NAMES order keeps a shared voxel
    shutil.rmtree(d, ignore_errors=True)
    return out, [f.stem for f in files], clin


def target_of(S, thr):
    lab, n = ndimage.label(S >= thr * S.max())
    if n == 0:
        return np.zeros(S.shape, bool)
    return lab == (1 + int(np.argmax(ndimage.sum(np.ones(S.shape, np.float32), lab, range(1, n + 1)))))


def solve(M, tgt, normal, oars, a, b):
    """Non-negative weights minimising mean_T (d - 1)^2 + a mean_N d^2 + b sum_o mean_o d^2 (exact, normal equations)."""
    def gram(cols):
        X = M[:, cols].astype(np.float64)
        return X @ X.T / max(1, X.shape[1]), X
    G, XT = gram(tgt)
    h = XT.mean(1)
    if a > 0 and normal.size:
        G = G + a * gram(normal)[0]
    for o in oars:
        if b > 0 and o.size:
            G = G + b * gram(o)[0]
    G = G + 1e-10 * np.trace(G) / len(G) * np.eye(len(G))
    L = cholesky(G, lower=True)
    w, _ = nnls(L.T, solve_triangular(L, h, lower=True), maxiter=50 * len(G))
    return w


def indices(d, m):
    """Dose indices (Gy) of the voxels m of the dose vector d."""
    v = d[m]
    if v.size == 0:
        return {"voxels": 0}
    return {"voxels": int(v.size), "dmean": float(v.mean()), "d2": float(np.percentile(v, 98)),
            "d50": float(np.median(v)), "d95": float(np.percentile(v, 5)), "d98": float(np.percentile(v, 2)),
            "v5": float((v >= 5).mean()), "v20": float((v >= 20).mean()), "v30": float((v >= 30).mean())}


def process(case, ref, labels, segments, ptv, ptv_names, present):
    """labels : contour set -> label map on the reference grid ; segments : callable giving an iterator of dose arrays."""
    rows, info, kept = [], [], {}
    S, n_seg = np.zeros(ref.shape[:3], np.float64), 0
    for a_ in segments():
        S += a_
        n_seg += 1
    assert S.max() > 0 and n_seg > 0, "zero dose"
    body = S > 0
    sub = np.zeros(S.shape, bool)
    sub[::2, ::2, ::2] = True                                        # one voxel in 8 for the normal-tissue term
    union = np.zeros(S.shape, bool)
    for L in labels.values():
        union |= L > 0
    assumed = target_of(S, 0.8)                                      # description only
    targets = {"ptv": ptv}
    for T in targets.values():
        union |= T
    keep = np.flatnonzero((union | (body & sub)).ravel())
    M = np.empty((n_seg, keep.size), np.float32)
    for i, a_ in enumerate(segments()):
        M[i] = a_.ravel()[keep]
    flat = {name: L.ravel()[keep] for name, L in labels.items()}
    nrm = (body & sub).ravel()[keep]
    for thr, T in targets.items():
        t = T.ravel()[keep]
        base = {"case": case, "threshold": thr, "n_segments": n_seg, "target_voxels": int(t.sum()),
                "ptv_names": "+".join(ptv_names), "assumed_voxels": int(assumed.sum()),
                "ptv_dsc_assumed": float(2 * (assumed & T).sum() / max(1, assumed.sum() + T.sum())),
                "target_in_reference_oar": float((flat["reference"][t] > 0).mean()) if t.any() else np.nan}
        if not t.any():
            info.append({**base, "plan": "", "status": "cible vide"})
            continue
        tgt, normal = np.flatnonzero(t), np.flatnonzero(nrm & ~t)
        plans = [("no OAR term", None, 0.0)] + [(f"OAR = {s}", s, B_OAR) for s in SETS]
        if thr == THRESHOLDS[0]:
            plans += [(f"OAR = {s}, b x {B_SENS:g}", s, B_OAR * B_SENS) for s in SETS]
        for pname, s, b in plans:
            oars = [np.flatnonzero((flat[s] == k) & ~t) for k in present] if s else []     # organs present clinically
            w = solve(M, tgt, normal, oars, A_NORMAL, b)
            d = w.astype(np.float64) @ M
            d50 = float(np.median(d[tgt]))
            if d50 <= 0:
                info.append({**base, "plan": pname, "status": "dose nulle dans la cible"})
                continue
            d *= PRESC / d50
            if thr == THRESHOLDS[0] and s and b == B_OAR:
                kept[s] = w * (PRESC / d50)                           # weights in Gy per unit of segment dose
                kept["target"] = T
            ti = indices(d, t)
            info.append({**base, "plan": pname, "status": "ok", "a": A_NORMAL, "b": b, "n_weights_positive": int((w > 0).sum()),
                         "target_d95": ti["d95"], "target_d2": ti["d2"], "target_d98": ti["d98"],
                         "target_hi": (ti["d2"] - ti["d98"]) / PRESC, "normal_dmean": float(d[normal].mean())})
            for cs in SETS:
                for k, org in enumerate(ORG, start=1):
                    rows.append({"case": case, "threshold": thr, "plan": pname, "contours": cs, "organ": org,
                                 **indices(d, flat[cs] == k)})
                rows.append({"case": case, "threshold": thr, "plan": pname, "contours": cs, "organ": "poumons hors cible",
                             **indices(d, ((flat[cs] == 1) | (flat[cs] == 2)) & ~t)})
    return rows, info, kept


def load_labels(case):
    out, ref = {}, None
    for name, suffix in FILE_SETS.items():
        hits = sorted(INPUT_ROOT.rglob(f"{case}{suffix}.nii*"))
        assert len(hits) == 1, f"{case}{suffix} : {len(hits)} file(s)"
        im = nib.load(str(hits[0]))
        if ref is None:
            ref = im
        assert im.shape[:3] == ref.shape[:3] and np.allclose(im.affine, ref.affine, atol=1e-3), f"{case} : grid of {name}"
        out[name] = np.asarray(im.dataobj).astype(np.uint8)
    return ref, out


cases = sorted({p.name.split("_label6")[0] for p in INPUT_ROOT.rglob("1THB*_label6.nii*")})
assert len(cases) == N_CASES, f"{len(cases)} reference cases found, {N_CASES} expected"
if ONLY:
    cases = [c for c in cases if c in ONLY]
print(f"[1] {len(cases)} cases ; a = {A_NORMAL}, b = {B_OAR}, thresholds {THRESHOLDS}, prescription {PRESC} Gy", flush=True)
all_rows, all_info = [], []
for i, case in enumerate(cases, 1):
    t1 = time.time()
    try:
        ref, labels = load_labels(case)
        if FAKE:
            def segments(ref=ref):
                return fake_segments(ref)
        else:
            from huggingface_hub import snapshot_download
            shutil.rmtree(TMP, ignore_errors=True)
            snapshot_download(REPO, repo_type="dataset", local_dir=str(TMP), allow_patterns=[f"photon/training/{case}/{case}.json"])
            plan = json.loads((TMP / "photon" / "training" / case / f"{case}.json").read_text(encoding="utf-8"))
            zs = sorted((float(b["iso_center"][2]), str(b["beam_idx"])) for b in plan["beams"])
            assert len(zs) == 3, f"{len(zs)} arcs"
            central = zs[1][1]                                       # arc at the isocentre of the plan
            snapshot_download(REPO, repo_type="dataset", local_dir=str(TMP), max_workers=16,
                              allow_patterns=[f"photon/training/{case}/dose/Dose_B{central}_CP*.mha"])
            files = sorted((TMP / "photon" / "training" / case / "dose").glob(f"Dose_B{central}_CP*.mha"))
            assert len(files) == 180 and all(re.match(rf"Dose_B{central}_CP\d+\.mha$", f.name) for f in files), len(files)

            def segments(ref=ref, files=files):
                return (dose_on(ref, f) for f in files)
        if FAKE:
            g = np.stack(np.meshgrid(*[np.arange(s, dtype=np.float32) for s in ref.shape[:3]], indexing="ij"), -1)
            ptv, ptv_names = ((g - np.array(ref.shape[:3]) / 2) ** 2).sum(-1) <= 36, ["PTV"]
            clin = np.roll(labels["reference"], 2, axis=1)
            clin[clin == 5] = 0                                      # synthetic : cord absent clinically
        else:
            ptv, ptv_names, clin = ptv_of(case, ref)
        labels["clinical"] = clin
        present = [k for k in range(1, 7) if (clin == k).any()]
        if ptv is None or not ptv.any():
            all_info.append({"case": case, "threshold": "ptv", "plan": "", "status": "pas de PTV"})
            print(f"  [{i}/{len(cases)}] {case} : no PTV", flush=True)
            continue
        if not present:
            all_info.append({"case": case, "threshold": "ptv", "plan": "", "status": "pas d'OAR clinique"})
            print(f"  [{i}/{len(cases)}] {case} : no clinical OAR", flush=True)
            continue
        rows, info, kept = process(case, ref, labels, segments, ptv, ptv_names, present)
        for r_ in info:
            r_["clinical_organs"] = "+".join(ORG[k - 1] for k in present)
        if case in MAPS and kept:
            full = {s: np.zeros(ref.shape[:3], np.float32) for s in SETS}
            for k, a_ in enumerate(segments()):
                for s in SETS:
                    if kept[s][k] > 0:
                        full[s] += np.float32(kept[s][k]) * a_
            (OUT / "maps").mkdir(exist_ok=True)
            np.savez_compressed(OUT / "maps" / f"{case}_plans_per_case.npz", target=kept["target"], affine=ref.affine,
                                **{f"dose_{s.replace(' ', '_')}": full[s] for s in SETS},
                                **{f"weights_{s.replace(' ', '_')}": kept[s] for s in SETS})
        all_rows += rows
        all_info += info
        print(f"  [{i}/{len(cases)}] {case} : {len(info)} plans, {time.time() - t1:.0f} s", flush=True)
    except Exception as e:                                           # noqa: BLE001
        log_error(f"{case} : {e}\n{traceback.format_exc()}")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    pd.DataFrame(all_rows).to_csv(OUT / "plan_metrics_per_case.csv", index=False)
    pd.DataFrame(all_info).to_csv(OUT / "plan_info_per_case.csv", index=False)
done = sorted({r["case"] for r in all_info})
(OUT / "run_info.json").write_text(json.dumps({
    "repo": REPO, "n_cases_asked": len(cases), "n_cases_done": len(done), "a": A_NORMAL, "b": B_OAR, "b_sens": B_SENS,
    "thresholds": THRESHOLDS, "target": "clinical PTV, " + REPO_STRUCT, "oar": "clinical OAR present per case, " + REPO_STRUCT, "prescription_gy": PRESC, "fake": FAKE, "total_seconds": round(time.time() - T0, 1)},
    indent=2), encoding="utf-8")
print(f"DONE in {(time.time() - T0) / 60:.1f} min : {len(done)}/{len(cases)} cases", flush=True)
