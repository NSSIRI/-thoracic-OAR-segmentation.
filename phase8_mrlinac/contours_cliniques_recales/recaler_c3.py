"""Experiment C3 : corrected registration of the clinical structures (target without central airways ; rigid, affine, B-spline 80 mm).
See PROTOCOLE_CONTOURS_RECALES.md, section 7. Usage : python recaler_c3.py [--only <id>] [--part k/n]"""
import time, json, argparse
from pathlib import Path
import numpy as np, SimpleITK as sitk
from scipy import ndimage as ndi
ROOT = Path(__file__).resolve().parents[2]
TH = ROOT / "data_doserad2026/thorax"; STR = ROOT / "data_doserad2026/structures"; OUT = ROOT / "data_doserad2026/structures_recalees_c3"
HERE = Path(__file__).resolve().parent
USED = ["LUNG_LEFT", "LUNG_RIGHT", "HEART", "ESOPHAGUS", "AORTA", "SPINAL_CORD", "SPINALKANAL", "TRACHEA", "PTV", "PTV1", "PTV2", "PTV3",
        "PTV_UNION", "PTVUNION", "GTV"]
zz, yy, xx = np.ogrid[-5:6, -5:6, -5:6]; BALL = (zz * zz + yy * yy + xx * xx) <= 25      # ball of 5 voxels (10 mm)

def img(a, like, t=sitk.sitkFloat32):
    o = sitk.GetImageFromArray(a.astype(np.float32)); o.CopyInformation(like); return sitk.Cast(o, t)

def dsc(a, b):
    s = a.sum() + b.sum(); return float(2 * (a & b).sum() / s) if s else float("nan")

def one(case):
    t0 = time.time(); d = STR / case / "structures"
    ct = sitk.ReadImage(str(TH / case / "ct.mha")); mr = sitk.ReadImage(str(TH / case / "mr.mha"))
    A = sitk.GetArrayFromImage(ct); inb = sitk.GetArrayFromImage(mr) > 0; body = ndi.binary_erosion(inb, iterations=3)
    air = (A < -400) & body; lab, n = ndi.label(air)
    if n:
        vol = ndi.sum(air, lab, range(1, n + 1)) * 0.008
        fix = np.isin(lab, [i + 1 for i, v in enumerate(vol) if v > 100])
    else: fix = air
    mov = np.zeros_like(fix); nl = 0
    for nme in ("LUNG_LEFT", "LUNG_RIGHT"):
        if (d / f"{nme}.nrrd").exists():
            m = sitk.ReadImage(str(d / f"{nme}.nrrd")); assert m.GetSize() == ct.GetSize()
            mov |= sitk.GetArrayFromImage(m) > 0; nl += 1
    res = {"case": case, "n_clin_lungs": nl}
    if nl == 0: res["status"] = "no clinical lung"; return res
    fixo = ndi.binary_opening(fix, structure=BALL); movo = ndi.binary_opening(mov, structure=BALL)
    sm = lambda a: sitk.SmoothingRecursiveGaussian(img(a, ct), 2.0)
    F, M = sm(fixo), sm(movo)
    mask = img(ndi.binary_dilation(movo, iterations=12), ct, sitk.sitkUInt8)
    def reg(tx, iters, shrink, lr):
        R = sitk.ImageRegistrationMethod(); R.SetMetricAsMeanSquares(); R.SetMetricFixedMask(mask)
        R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(0.2, 1); R.SetInterpolator(sitk.sitkLinear)
        R.SetShrinkFactorsPerLevel(shrink); R.SetSmoothingSigmasPerLevel([s for s in shrink]); R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        R.SetOptimizerAsRegularStepGradientDescent(lr, 1e-3, iters, relaxationFactor=0.6); R.SetOptimizerScalesFromPhysicalShift()
        R.SetInitialTransform(tx, inPlace=True); R.Execute(F, M)
    c0 = np.array(ndi.center_of_mass(fixo))[::-1] * 2.0; c1 = np.array(ndi.center_of_mass(movo))[::-1] * 2.0
    org = np.array(ct.GetOrigin())
    rig = sitk.Euler3DTransform(); rig.SetCenter((org + c0).tolist()); rig.SetTranslation((c1 - c0).tolist())
    reg(rig, 150, [4, 2], 2.0)
    aff = sitk.AffineTransform(3); aff.SetCenter(rig.GetCenter()); aff.SetMatrix(rig.GetMatrix()); aff.SetTranslation(rig.GetTranslation())
    reg(aff, 150, [4, 2], 2.0)
    Maff = sitk.Resample(M, F, aff, sitk.sitkLinear, 0.0)
    mesh = [max(2, int(round(s * 2.0 / 80.0))) for s in ct.GetSize()]
    bsp = sitk.BSplineTransformInitializer(F, mesh, 3)
    Rm = sitk.ImageRegistrationMethod(); Rm.SetMetricAsMeanSquares(); Rm.SetMetricFixedMask(mask)
    Rm.SetMetricSamplingStrategy(Rm.RANDOM); Rm.SetMetricSamplingPercentage(0.2, 1); Rm.SetInterpolator(sitk.sitkLinear)
    Rm.SetShrinkFactorsPerLevel([4, 2, 1]); Rm.SetSmoothingSigmasPerLevel([4, 2, 0]); Rm.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    Rm.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=60, maximumNumberOfCorrections=5)
    Rm.SetInitialTransform(bsp, inPlace=True); Rm.Execute(F, Maff)
    b80 = sitk.CompositeTransform(3); b80.AddTransform(aff); b80.AddTransform(bsp)
    lo = A < -400; hi = A > 150
    def ctrl(get, tag):
        w = get(img(mov, ct, sitk.sitkUInt8)); r = {f"lung_dsc_{tag}": dsc(w, fix)}
        for nme, key, m in (("TRACHEA", "trachea_air", lo), ("SPINALKANAL", "canal_bone", hi)):
            if (d / f"{nme}.nrrd").exists():
                a = get(sitk.ReadImage(str(d / f"{nme}.nrrd"))) & inb
                r[f"{key}_{tag}"] = float((a & m).sum() / max(1, a.sum())); r[f"{key}_vox_{tag}"] = int(a.sum())
        return r
    res.update(ctrl(lambda m: sitk.GetArrayFromImage(m) > 0, "before"))
    for tag, tx in (("R", rig), ("A", aff), ("B80", b80)):
        warp = lambda m, tx=tx: sitk.Resample(m, ct, tx, sitk.sitkNearestNeighbor, 0, m.GetPixelID())
        o = OUT / tag / case / "structures"; o.mkdir(parents=True, exist_ok=True)
        for p in sorted(d.glob("*.nrrd")):
            if p.stem.upper() in USED: sitk.WriteImage(warp(sitk.ReadImage(str(p))), str(o / p.name), True)
        res.update(ctrl(lambda m, warp=warp: sitk.GetArrayFromImage(warp(m)) > 0, tag))
    df = sitk.TransformToDisplacementFieldFilter(); df.SetReferenceImage(sitk.Shrink(ct, [2, 2, 2]))
    J = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(df.Execute(b80)))
    jm = sitk.GetArrayFromImage(sitk.Shrink(mask, [2, 2, 2])) > 0
    res.update(jac_min_B80=float(J[jm].min()), jac_max_B80=float(J[jm].max()), seconds=round(time.time() - t0, 1), status="ok")
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--part", default="0/1"); a = ap.parse_args()
    cases = sorted(p.name for p in TH.iterdir() if p.is_dir())
    if a.only: cases = [a.only]
    k, n = map(int, a.part.split("/")); cases = cases[k::n]
    log = HERE / "tables"; log.mkdir(exist_ok=True); out = log / "C3_recalage_per_case.jsonl"
    done = {json.loads(l)["case"] for l in out.read_text().splitlines()} if out.exists() else set()
    for i, c in enumerate(cases):
        if c in done: continue
        r = one(c)
        with out.open("a", newline="\n") as f: f.write(json.dumps(r) + "\n")
        print(i + 1, len(cases), {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "case"}, flush=True)
