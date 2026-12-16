"""Experiment C2 : deformable registration of the clinical structures to ct.mha (driver : lungs). See PROTOCOLE_CONTOURS_RECALES.md.
Usage : python recaler_structures.py [--cases N] [--only <id>]"""
import sys, time, json, argparse
from pathlib import Path
import numpy as np, SimpleITK as sitk
from scipy import ndimage as ndi
ROOT = Path(__file__).resolve().parents[2]
TH = ROOT / "data_doserad2026/thorax"; STR = ROOT / "data_doserad2026/structures"; OUT = ROOT / "data_doserad2026/structures_recalees"
HERE = Path(__file__).resolve().parent
USED = ["LUNG_LEFT", "LUNG_RIGHT", "HEART", "ESOPHAGUS", "AORTA", "SPINAL_CORD", "SPINALKANAL", "TRACHEA", "PTV", "PTV1", "PTV2", "PTV3",
        "PTV_UNION", "PTVUNION", "GTV"]

def img(a, like, t=sitk.sitkFloat32):
    o = sitk.GetImageFromArray(a.astype(np.float32)); o.CopyInformation(like); return sitk.Cast(o, t)

def dsc(a, b):
    s = a.sum() + b.sum(); return float(2 * (a & b).sum() / s) if s else float("nan")

def one(case):
    t0 = time.time(); d = STR / case / "structures"
    ct = sitk.ReadImage(str(TH / case / "ct.mha")); mr = sitk.ReadImage(str(TH / case / "mr.mha"))
    A = sitk.GetArrayFromImage(ct); body = ndi.binary_erosion(sitk.GetArrayFromImage(mr) > 0, iterations=3)
    air = (A < -400) & body; lab, n = ndi.label(air)
    if n:
        vol = ndi.sum(air, lab, range(1, n + 1)) * 0.008                      # mL (2 mm)
        fix = np.isin(lab, [i + 1 for i, v in enumerate(vol) if v > 100])
    else: fix = air
    mov = np.zeros_like(fix); nl = 0
    for nme in ("LUNG_LEFT", "LUNG_RIGHT"):
        if (d / f"{nme}.nrrd").exists():
            m = sitk.ReadImage(str(d / f"{nme}.nrrd")); assert m.GetSize() == ct.GetSize()
            mov |= sitk.GetArrayFromImage(m) > 0; nl += 1
    res = {"case": case, "n_clin_lungs": nl}
    if nl == 0: res["status"] = "no clinical lung"; return res
    sm = lambda a: sitk.SmoothingRecursiveGaussian(img(a, ct), 2.0)
    F, M = sm(fix), sm(mov)
    mask = img(ndi.binary_dilation(mov, iterations=12), ct, sitk.sitkUInt8)
    def reg(tx, iters, shrink, lr=1.0, scales=True):
        R = sitk.ImageRegistrationMethod(); R.SetMetricAsMeanSquares(); R.SetMetricFixedMask(mask)
        R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(0.2, 1); R.SetInterpolator(sitk.sitkLinear)
        R.SetShrinkFactorsPerLevel(shrink); R.SetSmoothingSigmasPerLevel([s for s in shrink]); R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        if scales:
            R.SetOptimizerAsRegularStepGradientDescent(lr, 1e-3, iters, relaxationFactor=0.6); R.SetOptimizerScalesFromPhysicalShift()
        else:
            R.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=iters, maximumNumberOfCorrections=5)
        R.SetInitialTransform(tx, inPlace=True); R.Execute(F, M); return R.GetMetricValue()
    c0 = np.array(ndi.center_of_mass(fix))[::-1] * 2.0; c1 = np.array(ndi.center_of_mass(mov))[::-1] * 2.0
    org = np.array(ct.GetOrigin())
    aff = sitk.AffineTransform(3); aff.SetCenter((org + c0).tolist()); aff.SetTranslation((c1 - c0).tolist())
    reg(aff, 150, [4, 2], lr=2.0)
    Maff = sitk.Resample(M, F, aff, sitk.sitkLinear, 0.0)
    mesh = [max(2, int(round(s * 2.0 / 40.0))) for s in ct.GetSize()]
    bsp = sitk.BSplineTransformInitializer(F, mesh, 3)
    Rm = sitk.ImageRegistrationMethod(); Rm.SetMetricAsMeanSquares(); Rm.SetMetricFixedMask(mask)
    Rm.SetMetricSamplingStrategy(Rm.RANDOM); Rm.SetMetricSamplingPercentage(0.2, 1); Rm.SetInterpolator(sitk.sitkLinear)
    Rm.SetShrinkFactorsPerLevel([4, 2, 1]); Rm.SetSmoothingSigmasPerLevel([4, 2, 0]); Rm.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    Rm.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=60, maximumNumberOfCorrections=5)
    Rm.SetInitialTransform(bsp, inPlace=True); Rm.Execute(F, Maff)
    tot = sitk.CompositeTransform(3); tot.AddTransform(aff); tot.AddTransform(bsp)   # fixed point -> bsp -> aff -> moving
    warp = lambda m: sitk.Resample(m, ct, tot, sitk.sitkNearestNeighbor, 0, m.GetPixelID())
    o = OUT / case / "structures"; o.mkdir(parents=True, exist_ok=True)
    for p in sorted(d.glob("*.nrrd")):
        if p.stem.upper() in USED: sitk.WriteImage(warp(sitk.ReadImage(str(p))), str(o / p.name), True)
    w = sitk.GetArrayFromImage(warp(img(mov, ct, sitk.sitkUInt8))) > 0
    res.update(lung_dsc_before=dsc(mov, fix), lung_dsc_after=dsc(w, fix))
    if (d / "TRACHEA.nrrd").exists():
        tr = sitk.ReadImage(str(d / "TRACHEA.nrrd")); a0 = sitk.GetArrayFromImage(tr) > 0; a1 = sitk.GetArrayFromImage(warp(tr)) > 0
        inb = sitk.GetArrayFromImage(mr) > 0; lo = A < -400
        res.update(trachea_vox_before=int((a0 & inb).sum()), trachea_air_before=float((a0 & inb & lo).sum() / max(1, (a0 & inb).sum())),
                   trachea_vox_after=int((a1 & inb).sum()), trachea_air_after=float((a1 & inb & lo).sum() / max(1, (a1 & inb).sum())))
    df = sitk.TransformToDisplacementFieldFilter(); df.SetReferenceImage(sitk.Shrink(ct, [2, 2, 2]))
    J = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(df.Execute(tot)))
    jm = sitk.GetArrayFromImage(sitk.Shrink(mask, [2, 2, 2])) > 0
    res.update(jac_min=float(J[jm].min()), jac_max=float(J[jm].max()), seconds=round(time.time() - t0, 1), status="ok")
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cases", type=int, default=0); ap.add_argument("--only", default=""); ap.add_argument("--part", default="0/1"); a = ap.parse_args()
    cases = sorted(p.name for p in TH.iterdir() if p.is_dir())
    if a.only: cases = [a.only]
    if a.cases: cases = cases[:a.cases]
    k, n = map(int, a.part.split("/")); cases = cases[k::n]                      # split between processes, without overlap
    log = HERE / "tables"; log.mkdir(exist_ok=True); out = log / "C2_recalage_per_case.jsonl"
    done = {json.loads(l)["case"] for l in out.read_text().splitlines()} if out.exists() else set()
    for i, c in enumerate(cases):
        if c in done: continue
        r = one(c)
        with out.open("a", newline="\n") as f: f.write(json.dumps(r) + "\n")
        print(i + 1, len(cases), {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "case"}, flush=True)
