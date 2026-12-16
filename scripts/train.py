"""Training script of one fold for a given model.

Examples:
    python scripts/train.py --model unet --fold 0 --config configs/default.yaml
    python scripts/train.py --model unet --fold 0 --resume            # auto-detect last.pt
    python scripts/train.py --model unet --fold 0 --resume runs/x/last.pt
    python scripts/train.py --model unet --fold 0 --epochs 5          # sanity-run
"""
from __future__ import annotations
import argparse
import json
import random
import subprocess
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import (list_patients, get_train_transforms,
                              get_val_transforms, make_loaders)
from src.data.splits import make_5fold_splits, load_fold
from src.models.factory import build_model, count_parameters
from src.train.losses import build_loss
from src.train.trainer import Trainer


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def resolve_seeds(cfg, cli_seed=None):
    """(training seed, fold seed).

    Without --seed or splits.seed: both equal experiment.seed (historical
    behaviour, commit 05d473e). --seed never changes the folds.
    """
    exp_seed = cfg["experiment"]["seed"]
    train_seed = cli_seed if cli_seed is not None else exp_seed
    split_seed = cfg["splits"].get("seed", exp_seed)
    return train_seed, split_seed


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:
        return None


def _write_run_meta(output_dir, args, cfg, train_seed, split_seed, val_items,
                    n_params):
    """Writes run_meta.json (next to best.pt): what is needed to rebuild the model."""
    import monai
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "tag": args.tag or args.model,
        "model": args.model,
        "config": str(args.config),
        "fold": args.fold,
        "train_seed": train_seed,
        "split_seed": split_seed,
        "epochs": cfg["train"]["epochs"],
        "in_channels": cfg["model"]["in_channels"],
        "out_channels": cfg["model"]["out_channels"],
        "features": list(cfg["model"]["features"]),
        "segresnet_kwargs": cfg["model"].get("segresnet"),
        "unet_kwargs": cfg["model"].get("unet"),
        "n_params": n_params,
        "val_patients": [it["patient_id"] for it in val_items],
        "git_commit": _git_commit(),
        "monai_version": monai.__version__,
        "torch_version": torch.__version__,
    }
    (output_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["unet", "segresnet"], required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data_root", default=None,
                        help="Override config.data.root.")
    parser.add_argument(
        "--resume", nargs="?", const="auto", default=None,
        help=("Resume from a checkpoint. Without argument: looks for last.pt "
              "in the output_dir of the run. With a path: uses this file."),
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help=("Override cfg.train.epochs. Useful for a quick sanity-run "
              "(--epochs 5) without touching the YAML."),
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help=("Training seed (set_seed). Default: experiment.seed. "
              "Does NOT affect the folds (splits.seed, otherwise experiment.seed)."),
    )
    parser.add_argument(
        "--tag", default=None,
        help="Run name: outputs in <output_dir>/<tag>_fold<k> (default: <model>).",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.epochs is not None:
        print(f"Override: epochs {cfg['train']['epochs']} -> {args.epochs}")
        cfg["train"]["epochs"] = args.epochs
    train_seed, split_seed = resolve_seeds(cfg, args.seed)
    print(f"Training seed: {train_seed} | fold seed: {split_seed}")
    set_seed(train_seed)

    items = list_patients(cfg["data"]["root"],
                          cfg["data"]["image_filename"],
                          cfg["data"]["label_filename"])
    folds = make_5fold_splits(items, n_folds=cfg["splits"]["n_folds"],
                              seed=split_seed)
    train_items, val_items = load_fold(folds, args.fold, items)
    print(f"Fold {args.fold}: train={len(train_items)} | val={len(val_items)}")

    modality = cfg["data"].get("modality", "mri")
    intensity_params = cfg["data"].get("intensity_params") or (
        {"clip_percentiles": cfg["data"].get("intensity_clip_percentiles",
                                              [0.5, 99.5])}
        if modality == "mri" else
        {"hu_window": cfg["data"].get("hu_window", [-1000.0, 400.0])}
    )
    train_tf = get_train_transforms(
        spacing=cfg["data"]["spacing"],
        intensity_params=intensity_params,
        patch_size=cfg["data"]["patch_size"],
        modality=modality,
    )
    val_tf = get_val_transforms(
        spacing=cfg["data"]["spacing"],
        intensity_params=intensity_params,
        modality=modality,
    )
    train_loader, val_loader = make_loaders(
        train_items, val_items, train_tf, val_tf,
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"]["num_workers"],
        cache_rate=cfg["data"]["cache_rate"],
    )

    model = build_model(
        name=args.model,
        in_channels=cfg["model"]["in_channels"],
        out_channels=cfg["model"]["out_channels"],
        features=cfg["model"]["features"],
        segresnet_kwargs=cfg["model"].get("segresnet"),
        unet_kwargs=cfg["model"].get("unet"),
    )
    print(f"Model {args.model} | parameters: {count_parameters(model):,}")

    loss_fn = build_loss(cfg["train"]["loss"])
    train_cfg = {
        **cfg["train"],
        "patch_size": cfg["data"]["patch_size"],
        "sliding_window_overlap": cfg["eval"]["sliding_window_overlap"],
    }
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trainer = Trainer(
        model=model, loss_fn=loss_fn,
        train_loader=train_loader, val_loader=val_loader,
        num_classes=cfg["data"]["num_classes"],
        cfg=train_cfg, device=device,
    )

    output_dir = Path(cfg["experiment"]["output_dir"]) / \
        f"{args.tag or args.model}_fold{args.fold}"
    _write_run_meta(output_dir, args, cfg, train_seed, split_seed, val_items,
                    count_parameters(model))

    # Resolution of --resume:
    #   None         -> no resume (run from scratch)
    #   "auto"       -> last.pt in output_dir if present, otherwise from scratch
    #   "<path>"     -> loads this path (error if absent)
    resume_path = None
    if args.resume == "auto":
        candidate = output_dir / "last.pt"
        if candidate.exists():
            resume_path = candidate
            print(f"Auto-resume: {candidate}")
        else:
            print(f"Auto-resume: no last.pt in {output_dir}, run from scratch.")
    elif args.resume is not None:
        resume_path = Path(args.resume)

    history = trainer.fit(
        epochs=cfg["train"]["epochs"],
        output_dir=output_dir,
        resume_from=resume_path,
    )
    np.savez(output_dir / "history.npz",
             **{k: np.asarray(v) for k, v in history.items()})
    print(f"Training finished. Best: {output_dir / 'best.pt'} | "
          f"Last: {output_dir / 'last.pt'}")


if __name__ == "__main__":
    main()
