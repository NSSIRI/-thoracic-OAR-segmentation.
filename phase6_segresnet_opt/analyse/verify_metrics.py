# -*- coding: utf-8 -*-
"""Independent recomputation of the phase-6 metrics from the saved masks.

For every prediction of the given jobs (predictions.zip, native grid) : DSC, HD95 and Surface-DSC 2 mm are recomputed
against data_6oar/ with the functions of phase3_ablation/eval_ablation.py (loaded as in phase4_6oar/thorax) and
compared with metrics_long.csv (space = native) written on Kaggle. Also checks that every mask is on the grid of its
label and that the patients are those of the reference fold. Writes tables/V_<name>.csv.

    .venv\\Scripts\\python.exe phase6_segresnet_opt/analyse/verify_metrics.py <name> <job> [<job> ...] [-j N]
"""
import glob
import gzip
import importlib.util
import json
import re
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORG = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]
spec = importlib.util.spec_from_file_location("mt", ROOT / "phase4_6oar/thorax/metrics_thorax.py")
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)
EV = mt.EV


def work(t):
    job, zpath, member = t
    pid = re.search(r"(PATIENT_s\d+)_pred", member).group(1)
    with zipfile.ZipFile(zpath) as z:
        pn = nib.Nifti1Image.from_bytes(gzip.decompress(z.read(member)))
    gn = nib.load(str(ROOT / "data_6oar" / pid / "label.nii.gz"))
    P = np.asarray(pn.dataobj).astype(np.uint8)
    G = np.rint(np.asanyarray(gn.dataobj)).astype(np.uint8)
    aff = np.asarray(gn.affine, float)
    same_grid = P.shape == G.shape and np.allclose(pn.affine, aff, atol=1e-3)
    sp, vox = EV["grid_of"](aff)
    rows = []
    for c, o in enumerate(ORG, start=1):
        ov = EV["overlap_stats"](P == c, G == c, vox)
        su = EV["surface_stats"](P == c, G == c, sp, 2.0)
        rows.append({"job": job, "patient_id": pid, "organ": o, "same_grid": bool(same_grid), "dsc_re": ov["dsc"],
                     "hd95_re": su["hd95"], "sdsc_re": su["sdsc"], "labels_in_pred": int(P.max())})
    return rows


def main():
    args = [a for a in sys.argv[1:]]
    nproc = int(args[args.index("-j") + 1]) if "-j" in args else 6
    if "-j" in args:
        del args[args.index("-j"):args.index("-j") + 2]
    name, jobs = args[0], args[1:]
    T, ref = [], []
    for job in jobs:
        d = glob.glob(str(ROOT / f"results/phase6_segresnet_opt/*/seg6opt-{job}/ablation_eval"))
        assert len(d) == 1, (job, d)
        m = pd.read_csv(Path(d[0]) / "metrics_long.csv")
        m = m[m.space == "native"][["fold", "patient_id", "organ", "dsc", "hd95_mm", "sdsc_2mm"]].assign(job=job)
        ref.append(m)
        fold = int(m.fold.iloc[0])
        splits = json.loads((Path(d[0]) / "splits.json").read_text(encoding="utf-8"))
        base = json.loads(glob.glob(str(ROOT / "results/phase3_ablation/*/abl18m-seg6-s42-f0/ablation_eval/splits.json"))[0]
                          and Path(glob.glob(str(ROOT / "results/phase3_ablation/*/abl18m-seg6-s42-f0/ablation_eval/splits.json"))[0]).read_text(encoding="utf-8"))
        assert splits == base, f"{job} : folds different from those of phase 4"
        assert sorted(m.patient_id.unique()) == sorted(splits[fold]["val"]), f"{job} : patients != fold {fold}"
        z = Path(d[0]) / "predictions.zip"
        with zipfile.ZipFile(z) as zf:
            T += [(job, str(z), n) for n in zf.namelist() if n.endswith("_pred.nii.gz")]
    print(f"{len(T)} masks to verify ({len(jobs)} jobs)", flush=True)
    R = []
    with Pool(nproc) as pool:
        for rows in pool.imap_unordered(work, T, chunksize=2):
            R += rows
    r = pd.DataFrame(R).merge(pd.concat(ref), on=["job", "patient_id", "organ"], how="outer", validate="one_to_one")
    assert r.dsc_re.notna().all() and r.dsc.notna().all(), "rows without a match"
    r["d_dsc"] = (r.dsc_re - r.dsc).abs()
    r["d_hd95"] = (r.hd95_re - r.hd95_mm).abs()
    r["d_sdsc"] = (r.sdsc_re - r.sdsc_2mm).abs()
    (HERE / "tables").mkdir(exist_ok=True)
    r.sort_values(["job", "patient_id", "organ"]).to_csv(HERE / "tables" / f"V_{name}.csv", index=False)
    s = r.groupby("job").agg(n=("dsc", "size"), patients=("patient_id", "nunique"), same_grid=("same_grid", "all"),
                             max_d_dsc=("d_dsc", "max"), max_d_hd95=("d_hd95", "max"), max_d_sdsc=("d_sdsc", "max"),
                             hd95_nan_re=("hd95_re", lambda x: int(x.isna().sum())),
                             hd95_nan_ref=("hd95_mm", lambda x: int(x.isna().sum())),
                             mean_patient_dsc=("dsc_re", "mean"))
    print(s.to_string())
    ok = bool(r.same_grid.all() and r.d_dsc.max() < 1e-9 and np.nanmax(r.d_hd95) < 1e-6 and np.nanmax(r.d_sdsc) < 1e-9
              and (r.hd95_re.isna() == r.hd95_mm.isna()).all())
    print("VERIFICATION OK : recomputed metrics identical to metrics_long.csv" if ok else "DIFFERENCES : see the table")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
