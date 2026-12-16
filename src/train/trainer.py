"""Modular training loop for MONAI 3D segmentation.

Supports resuming from a checkpoint (useful on Kaggle / sessions limited to 12h)
through two files written in output_dir:
  - best.pt: the best model (for inference / eval)
  - last.pt: full training state (for resuming)

last.pt is written at every epoch and contains:
  model, optimizer, scheduler, scaler (AMP), history, best_dsc, current epoch,
  early stopping counter, and the config. What is needed to resume
  identically without losing an epoch.

Writing is atomic (temporary file + rename) to avoid a corrupted last.pt
if the job is cut right during the write.
"""
from __future__ import annotations
import math
import os
import time
from pathlib import Path
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import GradScaler, autocast
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete, Compose


def _atomic_save(payload: dict, path: Path) -> None:
    """Writes a torch checkpoint atomically.

    Why: a Ctrl+C or a Kaggle cut right during torch.save() leaves
    a truncated file that crashes at the next load. We write to a .tmp then
    rename (atomic operation on most systems).
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class Trainer:
    """Train/val loop with early stopping, AMP, sliding-window inference, and resume."""

    def __init__(self, model, loss_fn, train_loader, val_loader,
                 num_classes: int, cfg: dict, device: str = "cuda"):
        self.model = model.to(device)
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_classes = num_classes
        self.cfg = cfg
        self.device = device

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=cfg["lr"],
            weight_decay=cfg.get("weight_decay", 1e-5),
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=cfg["epochs"], eta_min=cfg["lr"] * 0.01
        )
        self.scaler = GradScaler("cuda", enabled=cfg.get("amp", True))

        self.dice_metric = DiceMetric(include_background=False, reduction="mean",
                                      get_not_nans=False)
        self.post_pred = Compose([AsDiscrete(argmax=True, to_onehot=num_classes)])
        self.post_label = Compose([AsDiscrete(to_onehot=num_classes)])

        self.patch_size = cfg.get("patch_size", [128, 128, 64])
        self.sw_overlap = cfg.get("sliding_window_overlap", 0.5)

    # ------------------------------------------------------------------
    # Checkpoint I/O
    # ------------------------------------------------------------------
    def _build_checkpoint(self, epoch: int, history: dict,
                          best_dsc: float, epochs_no_improve: int) -> dict:
        """Full snapshot of the training state for resuming."""
        return {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "history": history,
            "best_dsc": best_dsc,
            "epochs_no_improve": epochs_no_improve,
            "config": self.cfg,
            "num_classes": self.num_classes,
        }

    def load_checkpoint(self, ckpt_path: str | Path) -> dict:
        """Reloads a full checkpoint and returns the context (epoch, history, etc.).

        The returned context is used by the fit() loop to restart where we had
        stopped. We do NOT blindly trust the hyperparams of the checkpoint:
        if the config has changed (LR, epochs, etc.), we use the current config,
        but we keep the states (optim/sched/scaler) for numerical continuity.
        """
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        # weights_only=False because we also load optim/sched/config states
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        # The scaler may be absent in an old checkpoint (best.pt before resume)
        if "scaler_state" in ckpt:
            self.scaler.load_state_dict(ckpt["scaler_state"])
        return {
            "start_epoch": int(ckpt["epoch"]) + 1,
            "history": ckpt.get("history", {"train_loss": [], "val_dsc": [], "lr": []}),
            "best_dsc": float(ckpt.get("best_dsc", -math.inf)),
            "epochs_no_improve": int(ckpt.get("epochs_no_improve", 0)),
        }

    # ------------------------------------------------------------------
    # Loops
    # ------------------------------------------------------------------
    def _train_epoch(self):
        self.model.train()
        total_loss = 0.0
        n = 0
        for batch in self.train_loader:
            x = batch["image"].to(self.device, non_blocking=True)
            y = batch["label"].to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=self.cfg.get("amp", True)):
                logits = self.model(x)
                loss = self.loss_fn(logits, y)
            self.scaler.scale(loss).backward()
            if self.cfg.get("grad_clip"):
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg["grad_clip"]
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += loss.item() * x.size(0)
            n += x.size(0)
        self.scheduler.step()
        return total_loss / max(n, 1)

    @torch.no_grad()
    def _validate(self):
        self.model.eval()
        self.dice_metric.reset()
        for batch in self.val_loader:
            x = batch["image"].to(self.device, non_blocking=True)
            y = batch["label"].to(self.device, non_blocking=True)
            with autocast("cuda", enabled=self.cfg.get("amp", True)):
                logits = sliding_window_inference(
                    inputs=x, roi_size=self.patch_size,
                    sw_batch_size=2, predictor=self.model,
                    overlap=self.sw_overlap, mode="gaussian",
                )
            preds = [self.post_pred(p) for p in logits]
            labels = [self.post_label(l) for l in y]
            self.dice_metric(y_pred=preds, y=labels)
        return self.dice_metric.aggregate().item()

    def fit(self, epochs: int, output_dir: str | Path,
            resume_from: str | Path | None = None):
        """Trains for `epochs` epochs (in total, not in addition).

        Args:
            epochs: TOTAL number of epochs targeted. If we resume at epoch 50 and
                ask for 300, we will do the remaining 250.
            output_dir: where to write best.pt and last.pt.
            resume_from: path to a .pt to reload BEFORE starting.
                If None and a last.pt exists in output_dir, we do NOT resume
                automatically (explicit decision to avoid surprises).
                Pass Path(output_dir) / "last.pt" to resume automatically.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        history = {"train_loss": [], "val_dsc": [], "lr": []}
        best_dsc = -math.inf
        epochs_no_improve = 0
        start_epoch = 1

        # Resume if requested
        if resume_from is not None:
            ctx = self.load_checkpoint(resume_from)
            start_epoch = ctx["start_epoch"]
            history = ctx["history"]
            best_dsc = ctx["best_dsc"]
            epochs_no_improve = ctx["epochs_no_improve"]
            print(f"Resuming from {resume_from}: start_epoch={start_epoch}, "
                  f"best_dsc={best_dsc:.4f}, epochs_no_improve={epochs_no_improve}")
            if start_epoch > epochs:
                print(f"The checkpoint is already at epoch {start_epoch - 1} >= "
                      f"target epochs ({epochs}). Nothing to do.")
                return history

        patience = self.cfg.get("early_stopping_patience", 30)
        val_interval = self.cfg.get("val_interval", 1)

        for epoch in range(start_epoch, epochs + 1):
            t0 = time.time()
            train_loss = self._train_epoch()
            current_lr = self.optimizer.param_groups[0]["lr"]
            history["train_loss"].append(train_loss)
            history["lr"].append(current_lr)

            if epoch % val_interval == 0:
                dsc = self._validate()
                history["val_dsc"].append(dsc)
                improved = dsc > best_dsc
                if improved:
                    best_dsc = dsc
                    epochs_no_improve = 0
                    # best.pt: minimal, for inference/eval (read-only for train.py)
                    _atomic_save({
                        "epoch": epoch,
                        "model_state": self.model.state_dict(),
                        "val_dsc": dsc,
                        "config": self.cfg,
                    }, output_dir / "best.pt")
                else:
                    epochs_no_improve += 1
                print(f"[Epoch {epoch:3d}] loss={train_loss:.4f} "
                      f"val_dsc={dsc:.4f} (best={best_dsc:.4f}) "
                      f"lr={current_lr:.2e} ({time.time() - t0:.1f}s)"
                      f"{' *' if improved else ''}")
                stop_now = epochs_no_improve >= patience
            else:
                print(f"[Epoch {epoch:3d}] loss={train_loss:.4f} "
                      f"({time.time() - t0:.1f}s)")
                stop_now = False

            # last.pt: full state, written at EVERY epoch (validation or not).
            # This is what makes it possible to resume after a Kaggle cut.
            _atomic_save(
                self._build_checkpoint(epoch, history, best_dsc, epochs_no_improve),
                output_dir / "last.pt",
            )

            if stop_now:
                print(f"Early stopping at epoch {epoch} (patience={patience}).")
                break
        return history
