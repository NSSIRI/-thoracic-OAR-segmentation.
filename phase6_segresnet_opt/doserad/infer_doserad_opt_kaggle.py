# -*- coding: utf-8 -*-
"""External test of the optimised 6-OAR SegResNet on REAL MR-Linac thoracic MRIs (DoseRAD2026, 39 cases, 0.35 T bSSFP).

Derived from phase5_doserad/infer_doserad_kaggle.py (unchanged) : same preprocessing (validation transforms of
training : RAS, grid of the model, percentiles 0.5-99.5 -> [0, 1], CropForeground), same sliding window (overlap 0.5,
gaussian). Two models, every available fold of each (seed 42, none of them saw DoseRAD data) :
    seg6    baseline SegResNet 6 OAR of phase 4 (150 epochs)
    opt_ls  optimised recipe of phase 6 (arm LS, 500 epochs) - same network, 18 796 167 parameters
For each case and model the cell writes the prediction of every fold, the ensemble of all available folds (softmax
mean, "ensall") and the ensemble of folds 0 + 2 ("ens02", the members of the phase-5 evaluation of seg6).
The DoseRAD cases were not used for any choice of phase 6 (recipe fixed on fold 0 of the internal cohort).

Checkpoints : <dir>/best.pt + <dir>/run_meta.json (training notebook outputs) or flat files
<name>__best.pt + <name>__run_meta.json (weights dataset). The project code (src/) must already be in DO_REPO_DIR.
Outputs (DO_OUT) : predictions.zip (cases/<case>/pred_<model>_<member>.nii.gz, preprocessed grid, uint8),
plausibility.csv, run_info.json.  Data licence : CC BY-NC 4.0 (Xiao et al., DoseRAD2026, Zenodo 10.5281/zenodo.19347848).
"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

INPUT_ROOT = Path(os.environ.get("DO_INPUT_ROOT", "/kaggle/input"))
CKPT_ROOT = Path(os.environ.get("DO_CKPT_ROOT", str(INPUT_ROOT)))
OUT = Path(os.environ.get("DO_OUT", "/kaggle/working/doserad_opt"))
REPO_DIR = Path(os.environ.get("DO_REPO_DIR", "/kaggle/working/mrgrt-seg"))
SKIP_INSTALL = os.environ.get("DO_SKIP_INSTALL", "0") == "1"
MAX_CASES = int(os.environ["DO_MAX_CASES"]) if os.environ.get("DO_MAX_CASES") else None
ONLY_CASES = [c for c in os.environ.get("DO_CASES", "").split(",") if c]
VARIANTS = os.environ.get("DO_VARIANTS", "seg6,opt_ls").split(",")
DEVICE_ENV = os.environ.get("DO_DEVICE", "auto")
BASE_SPACING, BASE_PATCH, OVERLAP = (1.5, 1.5, 3.0), (128, 128, 64), 0.5
ORGANS = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]
NUM_CLASSES = 7
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log_error(msg):
    print(f"[ERREUR] {msg}", flush=True)
    with open(OUT / "errors.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


print("[1] Dependances", flush=True)
if not SKIP_INSTALL:
    if subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "monai==1.5.2"]).returncode != 0:
        raise SystemExit("installation of monai 1.5.2 impossible")
    for mod, pkg in [("nibabel", "nibabel"), ("scipy", "scipy"), ("yaml", "pyyaml")]:
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg])

print("[2] Project code", flush=True)
if not (REPO_DIR / "src").exists():
    raise SystemExit(f"{REPO_DIR}/src missing : the first notebook cell must extract the code of the commit")
marker = REPO_DIR / "SOURCE_COMMIT.txt"
REPO_HEAD = marker.read_text().strip() if marker.exists() else "copie-locale"
sys.path.insert(0, str(REPO_DIR))

import nibabel as nib                       # noqa: E402
import numpy as np                          # noqa: E402
import scipy.ndimage as ndi                 # noqa: E402
import torch                                # noqa: E402
import monai                                # noqa: E402
from monai.data import MetaTensor           # noqa: E402
from monai.inferers import sliding_window_inference   # noqa: E402
from monai.transforms import (Compose, CropForegroundd, EnsureChannelFirstd, EnsureTyped,  # noqa: E402
                              LoadImaged, Orientationd, Spacingd)
from src.data.dataset import _intensity_transform      # noqa: E402  (same intensity step as training)
from src.models.factory import build_model, count_parameters   # noqa: E402

DEVICE = ("cuda" if torch.cuda.is_available() else "cpu") if DEVICE_ENV == "auto" else DEVICE_ENV
print(f"[3] {DEVICE} | torch {torch.__version__} | monai {monai.__version__} | code {REPO_HEAD}", flush=True)

# ---------------------------------------------------------------- cases : flat files <case>_mr.nii(.gz)
cases = {}
for p in INPUT_ROOT.rglob("1THB*_mr.nii*"):
    mt = re.fullmatch(r"(1THB\d{3})_mr\.nii(\.gz)?", p.name)
    if mt:
        cases.setdefault(mt.group(1), p)
cases = sorted(cases.items())
if ONLY_CASES:
    cases = [c for c in cases if c[0] in ONLY_CASES]
if MAX_CASES:
    cases = cases[:MAX_CASES]
print(f"[4] {len(cases)} DoseRAD thoracic MRIs", flush=True)
if not cases:
    raise SystemExit("no MRI <case>_mr.nii.gz under the input : add the dataset doserad2026-thorax-mr")

# ---------------------------------------------------------------- checkpoints
found = [(m, m.parent / "best.pt") for m in sorted(CKPT_ROOT.rglob("run_meta.json"))]
found += [(m, m.parent / m.name.replace("__run_meta.json", "__best.pt")) for m in sorted(CKPT_ROOT.rglob("*__run_meta.json"))]
runs = {}
for meta_path, ck in found:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mt = re.fullmatch(r"(.+)_s(\d+)", str(meta.get("tag", "")))
    v = mt.group(1) if mt else None
    if v not in VARIANTS or meta.get("out_channels") != NUM_CLASSES or int(meta.get("train_seed", -1)) != 42 \
            or meta.get("model") != "segresnet" or not ck.exists():
        continue
    k = int(meta["fold"])
    if k in runs.get(v, {}):
        raise SystemExit(f"{v} fold {k} : two checkpoints ({runs[v][k][1]} and {ck})")
    runs.setdefault(v, {})[k] = (meta, ck)
for v in VARIANTS:
    print(f"   {v}: folds {sorted(runs.get(v, {}))}", flush=True)
if set(runs) != set(VARIANTS):
    raise SystemExit(f"models without checkpoint : {sorted(set(VARIANTS) - set(runs))}")

models, info, grids = {}, {}, {}
for v, folds in runs.items():
    for k, (meta, ck) in folds.items():
        m = build_model(meta["model"], meta["in_channels"], meta["out_channels"], features=meta["features"],
                        segresnet_kwargs=meta["segresnet_kwargs"], unet_kwargs=meta["unet_kwargs"])
        n = count_parameters(m)
        if n != meta.get("n_params"):
            raise SystemExit(f"{v} fold {k} : {n} parameters != run_meta.json {meta.get('n_params')}")
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        m.load_state_dict(sd["model_state"], strict=True)
        models[(v, k)] = m.to(DEVICE).eval()
        g = (tuple(float(x) for x in meta.get("spacing") or BASE_SPACING), tuple(int(x) for x in meta.get("patch_size") or BASE_PATCH))
        if grids.setdefault(v, g) != g:
            raise SystemExit(f"{v} : different grids across the folds")
        info[f"{v}_fold{k}"] = {"checkpoint": str(ck), "n_params": n, "best_epoch": sd.get("epoch"),
                                "best_val_dsc": sd.get("val_dsc"), "epochs": meta.get("epochs"),
                                "arm": (meta.get("arm") or {}).get("name"), "train_commit": meta.get("git_commit"),
                                "val_patients_n": len(meta.get("val_patients", [])), "spacing": g[0], "patch": g[1]}
        del sd
print("   grilles : " + " ; ".join(f"{v} {g[0]} mm, patch {g[1]}" for v, g in grids.items()), flush=True)


def make_tf(spacing):
    return Compose([LoadImaged(keys=["image"]), EnsureChannelFirstd(keys=["image"]),
                    Orientationd(keys=["image"], axcodes="RAS"), Spacingd(keys=["image"], pixdim=spacing, mode="bilinear"),
                    _intensity_transform("mri", {"clip_percentiles": [0.5, 99.5]}),
                    CropForegroundd(keys=["image"], source_key="image", allow_smaller=True), EnsureTyped(keys=["image"])])


TF = {sp: make_tf(sp) for sp in {g[0] for g in grids.values()}}


def plausibility(lab, vox_ml, aff, spacing):
    rows = []
    cen_x = {}
    for c, o in enumerate(ORGANS, start=1):
        m = lab == c
        n = int(m.sum())
        r = {"organ": o, "volume_ml": n * vox_ml, "empty": int(n == 0)}
        if n:
            cc, ncc = ndi.label(m, structure=np.ones((3, 3, 3)))
            sizes = np.bincount(cc.ravel())[1:]
            world = aff[:3, :3] @ np.array(ndi.center_of_mass(m)) + aff[:3, 3]           # RAS mm
            zs = np.where(m.any((0, 1)))[0]
            cen_x[o] = float(world[0])
            r.update(n_components=int(ncc), frac_outside_largest=float(1 - sizes.max() / n),
                     centroid_R_mm=float(world[0]), centroid_A_mm=float(world[1]), centroid_S_mm=float(world[2]),
                     cc_extent_mm=float((zs.max() - zs.min() + 1) * spacing[2]))
        rows.append(r)
    if "poumon_g" in cen_x and "poumon_d" in cen_x:      # RAS : +x = patient right, so left lung - right lung < 0
        for r in rows[:2]:
            r["lung_left_minus_right_x_mm"] = cen_x["poumon_g"] - cen_x["poumon_d"]
    return rows


plaus = []
for i, (cid, path) in enumerate(cases, 1):
    t = time.time()
    try:
        cdir = OUT / "cases" / cid
        cdir.mkdir(parents=True, exist_ok=True)
        pre = {}
        for v in VARIANTS:
            spacing, patch = grids[v]
            if spacing not in pre:
                img = TF[spacing]({"image": str(path)})["image"]
                aff = np.asarray(img.affine, float)
                x = (img.as_tensor() if isinstance(img, MetaTensor) else img).unsqueeze(0).to(DEVICE)
                pre[spacing] = (x, aff, abs(np.linalg.det(aff[:3, :3])) / 1000)
            x, aff, vox_ml = pre[spacing]
            s_all, s_02, n_02 = None, None, 0
            for k in sorted(runs[v]):
                with torch.no_grad(), torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                    lg = sliding_window_inference(x, patch, 2, models[(v, k)], overlap=OVERLAP, mode="gaussian",
                                                  sw_device=DEVICE, device="cpu")
                p = torch.softmax(lg.float()[0], 0).numpy()
                nib.save(nib.Nifti1Image(p.argmax(0).astype(np.uint8), aff), str(cdir / f"pred_{v}_fold{k}.nii.gz"))
                s_all = p.copy() if s_all is None else s_all + p
                if k in (0, 2):
                    s_02 = p.copy() if s_02 is None else s_02 + p
                    n_02 += 1
                del lg, p
            for name, s in (("ensall", s_all), ("ens02", s_02 if n_02 == 2 else None)):
                if s is None:
                    continue
                lab = s.argmax(0).astype(np.uint8)
                nib.save(nib.Nifti1Image(lab, aff), str(cdir / f"pred_{v}_{name}.nii.gz"))
                for r in plausibility(lab, vox_ml, aff, spacing):
                    plaus.append({"case": cid, "model": v, "member": name, **r})
        print(f"  [{i}/{len(cases)}] {cid} {tuple(x.shape[2:])} {time.time() - t:.1f} s", flush=True)
    except Exception as e:
        log_error(f"{cid} : {e}\n{traceback.format_exc()}")

if plaus:
    keys = []
    for r in plaus:
        keys += [k for k in r if k not in keys]
    with open(OUT / "plausibility.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(plaus)
n_files = len(list((OUT / "cases").rglob("pred_*.nii.gz")))
shutil.make_archive(str(OUT / "predictions"), "zip", root_dir=str(OUT), base_dir="cases")
shutil.rmtree(OUT / "cases")
(OUT / "run_info.json").write_text(json.dumps({
    "repo_head": REPO_HEAD, "torch": torch.__version__, "monai": monai.__version__, "device": DEVICE,
    "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None, "n_cases": len(cases),
    "cases": [c for c, _ in cases], "overlap": OVERLAP, "variants": VARIANTS,
    "members": {v: sorted(runs[v]) for v in runs}, "n_prediction_files": n_files, "runs": info,
    "total_seconds": round(time.time() - T0, 1)}, indent=2), encoding="utf-8")
print(f"DONE in {(time.time() - T0) / 60:.1f} min -> {OUT} ({n_files} masks in predictions.zip)", flush=True)
