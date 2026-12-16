#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 8 - adaptation of the converged SegResNet to MR-Linac images (fine-tuning on the DoseRAD2026 cases).

Derived from phase6_segresnet_opt/opt_train.py by phase8_mrlinac/derivation.py. Only changes : option --init (the
network starts from the weights of a trained checkpoint, loaded strictly, before the optimiser is built ; --resume
still takes precedence), written to run_meta.json ("init_checkpoint") ; label of the config in run_meta.json :
configs/phase8/<variant>.yaml.

Docstring of phase 6 :
Phase 6 - optimised training of the 6-OAR SegResNet (same network, same folds, same evaluation).

This script replaces scripts/train.py + src/train/trainer.py for the phase-6 runs only. Everything else is imported,
unchanged, from the repository: src/data/dataset.py (transforms, loaders), src/data/splits.py (folds),
src/models/factory.py (network), src/train/losses.py (baseline loss). With the default arm (DEFAULT_ARM) the recipe is
the phase-4 recipe (tests/test_opt_cpu.py compares the training loss and the validation DSC with scripts/train.py).

Options of an arm (JSON object, --arm '<json>' or --arm file.json); None = value of the YAML config:
  epochs, val_interval, patience      schedule; patience is counted in validations (as in Trainer), None = no early stop
  spacing, patch_size                 training grid (mm) and patch (voxels)
  batch_size, num_samples             volumes per iteration, patches per volume
  cache_rate, num_workers
  sampler                             "posneg" (baseline, RandCropByPosNegLabeld pos 2 / neg 1) or
                                      "classes" (RandCropByLabelClassesd, centre class drawn with class_ratios)
  class_ratios                        weights of background + organs for sampler = "classes"
  rot90                               keep (True) or remove (False) the in-plane RandRotate90d of the baseline
  aug                                 "base" or "strong" (affine p 0.5 / scale 0.15, thick-slice simulation, blur,
                                      intensity scale/shift, stronger noise)
  batch_dice                          Dice term computed over the batch (True) or per patch (False, baseline)
  lr, weight_decay, warmup_epochs     AdamW ; linear warm-up then cosine to lr/100 (warm-up 0 = baseline schedule)
  data_parallel                       use every visible GPU (torch.nn.DataParallel)
  cudnn_benchmark, sw_batch_size, save_every

Outputs (same format as scripts/train.py, read by phase3_ablation/eval_ablation.py):
  <out>/<tag>_fold<k>/{best.pt, last.pt, history.npz, run_meta.json, status.json}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from monai.transforms import MapTransform, RandomizableTransform
from monai.utils import convert_to_dst_type


class RandThickSliced(RandomizableTransform, MapTransform):
    """Simulates a thick-slice acquisition on the image only : along one random axis the patch is averaged to a slice
    thickness drawn in `thickness_mm`, then interpolated back to the training grid (what the resampling of the
    pre-processing does to a thick-slice volume). Motivation : audit table A5 (lower DSC for slices > 3 mm and for
    acquisitions whose thick axis is not cranio-caudal). Axis order = RAS ; labels are left untouched."""

    def __init__(self, keys, spacing, prob=0.25, thickness_mm=(4.0, 10.0), axis_prob=(0.15, 0.35, 0.5)):
        MapTransform.__init__(self, keys)
        RandomizableTransform.__init__(self, prob)
        self.spacing = tuple(float(v) for v in spacing)
        self.thickness_mm = tuple(float(v) for v in thickness_mm)
        self.axis_prob = tuple(float(v) for v in axis_prob)
        self._axis, self._thick = 2, self.thickness_mm[0]

    def randomize(self, data=None):
        super().randomize(None)
        if self._do_transform:
            self._axis = int(self.R.choice(3, p=self.axis_prob))
            self._thick = float(self.R.uniform(*self.thickness_mm))

    def __call__(self, data):
        d = dict(data)
        self.randomize()
        factor = self._thick / self.spacing[self._axis]
        if not self._do_transform or factor <= 1.2:
            return d
        for key in self.key_iterator(d):
            img = d[key]
            x = torch.as_tensor(img).float()[None]                 # [1, C, X, Y, Z]
            shape = list(x.shape[2:])
            small = list(shape)
            small[self._axis] = max(2, int(round(shape[self._axis] / factor)))
            y = torch.nn.functional.interpolate(x, size=small, mode="area")
            y = torch.nn.functional.interpolate(y, size=shape, mode="trilinear", align_corners=False)[0]
            d[key] = convert_to_dst_type(y, img, dtype=img.dtype)[0]
        return d


DEFAULT_ARM = {
    "name": "base",
    "epochs": None, "val_interval": 1, "patience": 30,
    "spacing": None, "patch_size": None,
    "batch_size": None, "num_samples": 2,
    "cache_rate": None, "num_workers": None,
    "sampler": "posneg", "class_ratios": [2, 1, 1, 1, 1, 1, 1],
    "rot90": True, "aug": "base",
    "batch_dice": False,
    "lr": None, "weight_decay": None, "warmup_epochs": 0,
    "data_parallel": True, "cudnn_benchmark": True,
    "sw_batch_size": 2, "save_every": 5,
}


def set_seed(seed):                                   # identical to scripts/train.py
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_at(epoch: int, lr: float, eta_min: float, epochs: int, warmup: int) -> float:
    """Learning rate used during `epoch` (1-based). warmup = 0 is the closed form of
    CosineAnnealingLR(T_max=epochs, eta_min) stepped once per epoch (baseline)."""
    t = epoch - 1
    if warmup > 0 and t < warmup:
        return lr * (t + 1) / warmup
    span = max(epochs - warmup, 1)
    return eta_min + (lr - eta_min) * 0.5 * (1.0 + math.cos(math.pi * (t - warmup) / span))


def atomic_save(payload: dict, path: Path) -> None:   # identical to src/train/trainer._atomic_save
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def build_train_transforms(spacing, intensity_params, patch_size, modality, arm, num_classes):
    """Baseline pipeline of the repository (get_train_transforms), with the arm's substitutions only."""
    from monai.transforms import (Compose, RandAffined, RandCropByLabelClassesd, RandCropByPosNegLabeld,
                                  RandGaussianNoised, RandGaussianSmoothd, RandRotate90d, RandScaleIntensityd,
                                  RandShiftIntensityd)
    from src.data.dataset import get_train_transforms
    base = get_train_transforms(spacing=spacing, intensity_params=intensity_params, patch_size=patch_size,
                                modality=modality)
    if arm["sampler"] == "posneg" and arm["num_samples"] == 2 and arm["rot90"] and arm["aug"] == "base":
        return base                                               # strictly the baseline object
    keys = ["image", "label"]
    out, seen = [], set()
    for t in base.transforms:
        if isinstance(t, RandCropByPosNegLabeld):
            seen.add("crop")
            if arm["sampler"] == "classes":
                if len(arm["class_ratios"]) != num_classes:
                    raise ValueError("class_ratios : one weight per class (background included)")
                t = RandCropByLabelClassesd(keys=keys, label_key="label", spatial_size=patch_size,
                                            ratios=list(arm["class_ratios"]), num_classes=num_classes,
                                            num_samples=arm["num_samples"], image_key="image", image_threshold=0.0,
                                            warn=False)
            elif arm["sampler"] == "posneg":
                t = RandCropByPosNegLabeld(keys=keys, label_key="label", spatial_size=patch_size, pos=2, neg=1,
                                           num_samples=arm["num_samples"], image_key="image")
            else:
                raise ValueError(f"sampler inconnu : {arm['sampler']}")
        elif isinstance(t, RandAffined):
            seen.add("affine")
            if arm["aug"] == "strong":
                out.append(RandAffined(keys=keys, prob=0.5, rotate_range=(0.26, 0.26, 0.26),
                                       scale_range=(0.15, 0.15, 0.15), mode=("bilinear", "nearest")))
                out.append(RandThickSliced(keys=["image"], spacing=spacing, prob=0.25))
                continue
        elif isinstance(t, RandRotate90d):
            seen.add("rot90")
            if not arm["rot90"]:
                continue
        elif isinstance(t, RandGaussianNoised):
            seen.add("noise")
            out.append(t)
            if arm["aug"] == "strong":                            # extra intensity / resolution augmentations
                out += [RandGaussianNoised(keys=["image"], std=0.05, prob=0.15),
                        RandGaussianSmoothd(keys=["image"], sigma_x=(0.3, 1.0), sigma_y=(0.3, 1.0),
                                            sigma_z=(0.15, 0.5), prob=0.15),
                        RandScaleIntensityd(keys=["image"], factors=0.2, prob=0.15),
                        RandShiftIntensityd(keys=["image"], offsets=0.05, prob=0.15)]
            continue
        out.append(t)
    if seen != {"crop", "affine", "rot90", "noise"}:              # the repository pipeline is not the expected one
        raise RuntimeError(f"pipeline de base inattendu : {sorted(seen)}")
    if arm["aug"] not in ("base", "strong"):
        raise ValueError(f"aug inconnu : {arm['aug']}")
    return Compose(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="repository root (src/ is imported from there)")
    ap.add_argument("--config", default="configs/phase4/segresnet_6oar.yaml")
    ap.add_argument("--init", default=None, help="checkpoint whose model_state initialises the network")
    ap.add_argument("--arm", default="{}", help="JSON object or path of a JSON file")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--variant", default=None, help="variant name for the evaluation (default: opt_<arm name>)")
    ap.add_argument("--out", default=None, help="runs directory (default: experiment.output_dir of the config)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--image-filename", default=None)
    ap.add_argument("--resume", action="store_true", help="resume from <out>/<tag>_fold<k>/last.pt if present")
    ap.add_argument("--deadline", type=float, default=None, help="unix time after which training stops cleanly")
    ap.add_argument("--max-train", type=int, default=None, help="smoke test : first N training patients only")
    ap.add_argument("--max-val", type=int, default=None, help="smoke test : first N validation patients only")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--validate-only", action="store_true",
                    help="test : validate the untrained network, write validate_only.json and stop")
    args = ap.parse_args()
    t_start = time.time()

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from monai.inferers import sliding_window_inference
    from monai.losses import DiceCELoss
    from monai.metrics import DiceMetric
    from monai.transforms import AsDiscrete, Compose
    from src.data.dataset import get_val_transforms, list_patients, make_loaders
    from src.data.splits import load_fold, make_5fold_splits
    from src.models.factory import build_model, count_parameters
    from src.train.losses import build_loss
    import monai

    user = json.loads(Path(args.arm).read_text(encoding="utf-8")) if Path(args.arm).is_file() else json.loads(args.arm)
    unknown = sorted(set(user) - set(DEFAULT_ARM))
    if unknown:
        raise SystemExit(f"options de bras inconnues : {unknown}")
    arm = {**DEFAULT_ARM, **user}

    cfg_path = Path(args.config)
    cfg = yaml.safe_load((cfg_path if cfg_path.is_absolute() else repo / cfg_path).read_text(encoding="utf-8"))
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.image_filename:
        cfg["data"]["image_filename"] = args.image_filename
    tr = cfg["train"]
    spacing = list(arm["spacing"] or cfg["data"]["spacing"])
    patch = list(arm["patch_size"] or cfg["data"]["patch_size"])
    epochs = int(arm["epochs"] or tr["epochs"])
    batch_size = int(arm["batch_size"] or tr["batch_size"])
    num_workers = int(tr["num_workers"] if arm["num_workers"] is None else arm["num_workers"])
    cache_rate = float(cfg["data"]["cache_rate"] if arm["cache_rate"] is None else arm["cache_rate"])
    lr = float(arm["lr"] or tr["lr"])
    wd = float(tr.get("weight_decay", 1e-5) if arm["weight_decay"] is None else arm["weight_decay"])
    warmup = int(arm["warmup_epochs"])
    val_interval = int(arm["val_interval"])
    patience = arm["patience"]
    num_classes = int(cfg["data"]["num_classes"])
    overlap = cfg["eval"]["sliding_window_overlap"]

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    amp = bool(tr.get("amp", True)) and device == "cuda"
    if device == "cuda":
        torch.backends.cudnn.benchmark = bool(arm["cudnn_benchmark"])

    train_seed = args.seed
    split_seed = cfg["splits"].get("seed", cfg["experiment"]["seed"])
    print(f"Graine entrainement : {train_seed} | graine des plis : {split_seed}", flush=True)
    set_seed(train_seed)

    items = list_patients(cfg["data"]["root"], cfg["data"]["image_filename"], cfg["data"]["label_filename"])
    folds = make_5fold_splits(items, n_folds=cfg["splits"]["n_folds"], seed=split_seed)
    train_items, val_items = load_fold(folds, args.fold, items)
    val_ids_full = [it["patient_id"] for it in val_items]
    if args.max_train:
        train_items = train_items[:args.max_train]
    if args.max_val:
        val_items = val_items[:args.max_val]
    print(f"Fold {args.fold} : train={len(train_items)} | val={len(val_items)} | {len(items)} patients", flush=True)

    modality = cfg["data"].get("modality", "mri")
    intensity_params = cfg["data"].get("intensity_params") or (
        {"clip_percentiles": cfg["data"].get("intensity_clip_percentiles", [0.5, 99.5])} if modality == "mri"
        else {"hu_window": cfg["data"].get("hu_window", [-1000.0, 400.0])})
    train_tf = build_train_transforms(spacing, intensity_params, patch, modality, arm, num_classes)
    val_tf = get_val_transforms(spacing=spacing, intensity_params=intensity_params, modality=modality)
    t0 = time.time()
    train_loader, val_loader = make_loaders(train_items, val_items, train_tf, val_tf, batch_size=batch_size,
                                            num_workers=num_workers, cache_rate=cache_rate)
    print(f"Chargeurs prets en {time.time() - t0:.0f} s (cache_rate={cache_rate}, workers={num_workers}, "
          f"{len(train_loader)} iterations/epoque, {batch_size * arm['num_samples']} patchs/iteration)", flush=True)

    model = build_model(name="segresnet", in_channels=cfg["model"]["in_channels"],
                        out_channels=cfg["model"]["out_channels"], features=cfg["model"]["features"],
                        segresnet_kwargs=cfg["model"].get("segresnet"), unet_kwargs=cfg["model"].get("unet"))
    n_params = count_parameters(model)
    print(f"Modele segresnet | parametres : {n_params:,}", flush=True)
    if args.init:                                   # phase 8 : start from a trained network (strict loading)
        _ck = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(_ck["model_state"], strict=True)
        print(f"Poids initiaux : {args.init} (epoque {_ck.get('epoch')}, val_dsc {_ck.get('val_dsc')})", flush=True)
        del _ck
    model = model.to(device)
    n_gpu = torch.cuda.device_count() if device == "cuda" else 0
    use_dp = bool(arm["data_parallel"]) and n_gpu > 1
    net = torch.nn.DataParallel(model) if use_dp else model
    sw_bs = int(arm["sw_batch_size"]) * (n_gpu if use_dp else 1)

    if arm["batch_dice"]:
        lc = tr["loss"]
        if lc.get("name", "dice_ce").lower() != "dice_ce":
            raise SystemExit("batch_dice : prevu pour la perte dice_ce")
        loss_fn = DiceCELoss(include_background=lc.get("include_background", False), to_onehot_y=True, softmax=True,
                             lambda_dice=lc.get("dice_weight", 1.0), lambda_ce=lc.get("ce_weight", 1.0), batch=True)
    else:
        loss_fn = build_loss(tr["loss"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    eta_min = lr * 0.01
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    dice_mean = DiceMetric(include_background=False, reduction="mean", get_not_nans=False)
    dice_cls = DiceMetric(include_background=False, reduction="mean_batch", get_not_nans=False)
    post_pred = Compose([AsDiscrete(argmax=True, to_onehot=num_classes)])
    post_label = Compose([AsDiscrete(to_onehot=num_classes)])
    grad_clip = tr.get("grad_clip")

    out_root = Path(args.out) if args.out else Path(cfg["experiment"]["output_dir"])
    out_dir = out_root / f"{args.tag}_fold{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    variant = args.variant or f"opt_{arm['name']}"
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                                timeout=10).stdout.strip() or None
    except Exception:
        commit = None
    if (repo / "SOURCE_COMMIT.txt").exists():                     # tree extracted from a git archive (Kaggle)
        commit = (repo / "SOURCE_COMMIT.txt").read_text(encoding="utf-8").strip()
    train_cfg = {**tr, "epochs": epochs, "lr": lr, "weight_decay": wd, "batch_size": batch_size,
                 "patch_size": patch, "spacing": spacing, "sliding_window_overlap": overlap, "arm": arm}
    meta = {
        "tag": args.tag, "model": "segresnet", "config": f"configs/phase8/{variant}.yaml", "init_checkpoint": args.init, "base_config": args.config,
        "fold": args.fold, "train_seed": train_seed, "split_seed": split_seed, "epochs": epochs,
        "in_channels": cfg["model"]["in_channels"], "out_channels": cfg["model"]["out_channels"],
        "features": list(cfg["model"]["features"]), "segresnet_kwargs": cfg["model"].get("segresnet"),
        "unet_kwargs": cfg["model"].get("unet"), "n_params": n_params, "val_patients": val_ids_full,
        "git_commit": commit, "monai_version": monai.__version__, "torch_version": torch.__version__,
        "arm": arm, "spacing": spacing, "patch_size": patch, "n_train": len(train_items), "n_val": len(val_items),
        "n_gpu": n_gpu, "data_parallel": use_dp, "amp": amp,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    organs = [f"c{c}" for c in range(1, num_classes)]
    history = {"train_loss": [], "val_dsc": [], "lr": [], "t_epoch_s": [], "t_data_s": [], "t_val_s": []}
    history.update({f"val_dsc_{o}": [] for o in organs})
    best_dsc, best_epoch, no_improve, start_epoch = -math.inf, None, 0, 1
    last_path = out_dir / "last.pt"
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        scaler.load_state_dict(ck["scaler_state"])
        history, best_dsc, best_epoch = ck["history"], float(ck["best_dsc"]), ck.get("best_epoch")
        no_improve, start_epoch = int(ck["epochs_no_improve"]), int(ck["epoch"]) + 1
        print(f"Reprise depuis {last_path} : epoque {start_epoch}, best={best_dsc:.4f}", flush=True)
        del ck

    def plain(t):
        return t.as_tensor() if hasattr(t, "as_tensor") else t

    def save_last(epoch):
        atomic_save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                     "scaler_state": scaler.state_dict(), "history": history, "best_dsc": best_dsc,
                     "best_epoch": best_epoch, "epochs_no_improve": no_improve, "config": train_cfg,
                     "num_classes": num_classes}, last_path)

    def train_epoch():
        model.train()
        total, n, t_data = 0.0, 0, 0.0
        t_prev = time.time()
        for batch in train_loader:
            t_data += time.time() - t_prev
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            if use_dp:                                 # plain tensors for scatter/gather (same values, no metadata)
                x, y = plain(x), plain(y)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                logits = net(x)
                loss = loss_fn(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("perte non finie : arret")
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * x.size(0)
            n += x.size(0)
            t_prev = time.time()
        return total / max(n, 1), t_data

    @torch.no_grad()
    def validate():
        model.eval()
        dice_mean.reset()
        dice_cls.reset()
        for batch in val_loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            if use_dp:
                x, y = plain(x), plain(y)
            with torch.amp.autocast("cuda", enabled=amp):
                logits = sliding_window_inference(inputs=x, roi_size=patch, sw_batch_size=sw_bs, predictor=net,
                                                  overlap=overlap, mode="gaussian")
            preds = [post_pred(p) for p in logits]
            labels = [post_label(l) for l in y]
            dice_mean(y_pred=preds, y=labels)
            dice_cls(y_pred=preds, y=labels)
        return dice_mean.aggregate().item(), dice_cls.aggregate().detach().cpu().numpy().ravel()

    print(f"Bras {arm['name']} : {json.dumps(arm)}", flush=True)
    print(f"Grille {spacing} mm, patch {patch}, {epochs} epoques, validation toutes les {val_interval}, "
          f"lr {lr:g} (warm-up {warmup}), GPU {n_gpu} (DataParallel={use_dp}), AMP={amp}", flush=True)
    if args.validate_only:                 # tests/test_validate_equiv.py : same value as Trainer._validate expected
        dsc, per_cls = validate()
        (out_dir / "validate_only.json").write_text(json.dumps({"val_dsc": dsc, "per_class": [float(v) for v in per_cls]}))
        print(f"validate-only : val_dsc={dsc!r} | " + " ".join(f"{v:.4f}" for v in per_cls), flush=True)
        return
    status = "complete"
    epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        lr_e = lr_at(epoch, lr, eta_min, epochs, warmup)
        for g in optimizer.param_groups:
            g["lr"] = lr_e
        train_loss, t_data = train_epoch()
        t_train = time.time() - t0
        history["train_loss"].append(train_loss)
        history["lr"].append(lr_e)
        history["t_data_s"].append(t_data)
        do_val = epoch % val_interval == 0 or epoch == epochs
        stop_now = False
        if do_val:
            tv = time.time()
            dsc, per_cls = validate()
            t_val = time.time() - tv
            history["val_dsc"].append(dsc)
            for o, v in zip(organs, per_cls):
                history[f"val_dsc_{o}"].append(float(v))
            history["t_val_s"].append(t_val)
            improved = dsc > best_dsc
            if improved:
                best_dsc, best_epoch, no_improve = dsc, epoch, 0
                atomic_save({"epoch": epoch, "model_state": model.state_dict(), "val_dsc": dsc, "config": train_cfg},
                            out_dir / "best.pt")
            else:
                no_improve += 1
            print(f"[Epoch {epoch:4d}] loss={train_loss:.4f} val_dsc={dsc:.4f} (best={best_dsc:.4f}) lr={lr_e:.2e} "
                  f"({time.time() - t0:.1f}s : train {t_train:.1f} dont data {t_data:.1f}, val {t_val:.1f}) | "
                  + " ".join(f"{v:.3f}" for v in per_cls) + (" *" if improved else ""), flush=True)
            stop_now = patience is not None and no_improve >= int(patience)
        else:
            history["val_dsc"].append(float("nan"))
            for o in organs:
                history[f"val_dsc_{o}"].append(float("nan"))
            history["t_val_s"].append(0.0)
            print(f"[Epoch {epoch:4d}] loss={train_loss:.4f} lr={lr_e:.2e} ({time.time() - t0:.1f}s : "
                  f"train {t_train:.1f} dont data {t_data:.1f})", flush=True)
        history["t_epoch_s"].append(time.time() - t0)
        if epoch == start_epoch and device == "cuda":
            print("   memoire GPU max (Mio) : " + ", ".join(
                f"gpu{i} {torch.cuda.max_memory_allocated(i) / 2**20:.0f}" for i in range(n_gpu)), flush=True)
        timed_out = args.deadline is not None and time.time() > args.deadline and epoch < epochs
        if stop_now:
            status = "early_stop"
            print(f"Early stopping a l'epoque {epoch} (patience={patience}).", flush=True)
        elif timed_out:
            status = "time_limit"
            print(f"Limite de temps atteinte a l'epoque {epoch}/{epochs} : arret propre.", flush=True)
        if epoch % int(arm["save_every"]) == 0 or epoch == epochs or stop_now or timed_out:
            save_last(epoch)
        if stop_now or timed_out:
            break

    np.savez(out_dir / "history.npz", **{k: np.asarray(v, dtype=np.float64) for k, v in history.items()})
    info = {"status": status, "last_epoch": epoch, "epochs": epochs, "best_epoch": best_epoch,
            "best_val_dsc": None if best_epoch is None else best_dsc, "hours": round((time.time() - t_start) / 3600, 3),
            "median_epoch_s": float(np.median(history["t_epoch_s"])) if history["t_epoch_s"] else None,
            "median_train_s": float(np.median(np.asarray(history["t_epoch_s"]) - np.asarray(history["t_val_s"])))
            if history["t_epoch_s"] else None,
            "median_val_s": float(np.median([v for v in history["t_val_s"] if v > 0])) if any(history["t_val_s"]) else None,
            "gpu_mem_max_mib": [round(torch.cuda.max_memory_allocated(i) / 2**20) for i in range(n_gpu)]}
    (out_dir / "status.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Entrainement termine ({status}). Best : epoque {best_epoch}, val_dsc {best_dsc:.4f} | {json.dumps(info)}",
          flush=True)


if __name__ == "__main__":
    main()
