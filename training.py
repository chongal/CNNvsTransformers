"""Training and evaluation. One optimisation protocol shared by all six models.

The schedule is deliberately NOT tuned per architecture (Section 2.6): any
per-model tuning would reintroduce the confound the study is designed to
remove. Linear warmup is applied to every model, because without it the
attention-based models diverge and their failure could not be attributed to
architecture rather than to an unsuitable initial learning rate.

Checkpoint selection follows Table 2: the state with the highest macro F1 on
the validation partition is restored before the test partition is touched.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR

from utils import AverageMeter, compute_metrics, confusion


@dataclass
class TrainConfig:
    epochs: int = 100
    warmup_epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 0.05
    min_lr_factor: float = 0.01     # final LR = lr * min_lr_factor
    label_smoothing: float = 0.05
    grad_clip: float = 1.0
    use_class_weights: bool = True
    amp: bool = True
    early_stop_patience: int = 0     # 0 disables early stopping
    min_progress_epoch: int = 0      # 0 disables; else abort if not learning by then
    min_progress_ratio: float = 0.9  # "learning" = train loss <= ratio x first epoch
    monitor: str = "f1_macro"        # validation metric for model selection
    device: str = "cuda"
    log_every: int = 0               # 0 = no per-epoch logging
    seed: int = 0
    history: List[Dict] = field(default_factory=list)


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """AdamW with weight decay disabled for norms, biases and position tokens.

    Applying weight decay to normalisation parameters, biases, positional
    embeddings and class tokens measurably hurts transformer training, so the
    split is made explicitly rather than left to the default (Section 2.6).
    """
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (param.ndim <= 1 or name.endswith(".bias")
                or "pos_embed" in name or "cls_token" in name):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(0.9, 0.999),
    )


def build_scheduler(optimizer, cfg: TrainConfig, steps_per_epoch: int) -> LambdaLR:
    """Linear warmup then cosine decay to 1 % of the base rate, per iteration."""
    warmup_steps = max(1, cfg.warmup_epochs * steps_per_epoch)
    total_steps = max(warmup_steps + 1, cfg.epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return cfg.min_lr_factor + (1.0 - cfg.min_lr_factor) * cosine

    return LambdaLR(optimizer, lr_lambda)


def _autocast(cfg: TrainConfig):
    """Mixed precision on CUDA, a no-op elsewhere."""
    return torch.autocast(device_type=cfg.device,
                          enabled=bool(cfg.amp) and cfg.device == "cuda")


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler,
                    cfg: TrainConfig) -> float:
    model.train()
    loss_meter = AverageMeter()
    device = cfg.device

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with _autocast(cfg):
            logits = model(images)
            loss = criterion(logits, labels)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        scheduler.step()
        loss_meter.update(loss.item(), images.size(0))

    return loss_meter.avg


@torch.no_grad()
def evaluate(model, loader, criterion, cfg: TrainConfig
             ) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    loss_meter = AverageMeter()
    probs, targets = [], []

    for images, labels in loader:
        images = images.to(cfg.device, non_blocking=True)
        labels_dev = labels.to(cfg.device, non_blocking=True)
        with _autocast(cfg):
            logits = model(images)
            loss = criterion(logits, labels_dev)
        loss_meter.update(loss.item(), images.size(0))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        targets.append(labels.numpy())

    y_prob = np.concatenate(probs)
    y_true = np.concatenate(targets)
    return loss_meter.avg, compute_metrics(y_true, y_prob), y_true, y_prob


def fit(model, loaders, cfg: TrainConfig,
        class_weight: torch.Tensor | None = None) -> Dict:
    """Train one model for one run; select on validation, report on test."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    cfg.device = device.type
    model = model.to(device)

    weight = class_weight.to(device) if (class_weight is not None
                                         and cfg.use_class_weights) else None
    criterion = nn.CrossEntropyLoss(weight=weight,
                                    label_smoothing=cfg.label_smoothing)

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, len(loaders["train"]))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")

    best_score = -math.inf
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = -1
    epochs_without_gain = 0
    first_loss: float | None = None
    history: List[Dict] = []
    t0 = time.time()

    for epoch in range(cfg.epochs):
        train_loss = train_one_epoch(model, loaders["train"], criterion,
                                     optimizer, scheduler, scaler, cfg)
        val_loss, val_metrics, _, _ = evaluate(model, loaders["val"], criterion, cfg)

        if first_loss is None:
            first_loss = train_loss

        score = val_metrics[cfg.monitor]
        history.append({
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
            "val_loss": val_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        })

        if np.isfinite(score) and score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_gain = 0
        else:
            epochs_without_gain += 1

        if cfg.log_every and (epoch + 1) % cfg.log_every == 0:
            print(f"    epoch {epoch+1:3d}/{cfg.epochs}  "
                  f"train {train_loss:.4f}  val {val_loss:.4f}  "
                  f"val {cfg.monitor} {score:.4f}", flush=True)

        if cfg.early_stop_patience and epochs_without_gain >= cfg.early_stop_patience:
            print(f"    early stop at epoch {epoch+1}")
            break

        # Section 2.8: a run that has not begun to learn by min_progress_epoch
        # never will under this fixed protocol, so stop it now rather than
        # burning the remaining epochs. The `converged` flag below is computed
        # from the loss ratio and will already be False, so the run is reported
        # as a convergence failure without any further bookkeeping.
        if (cfg.min_progress_epoch and epoch + 1 == cfg.min_progress_epoch
                and first_loss is not None
                and train_loss > cfg.min_progress_ratio * first_loss):
            print(f"    abort at epoch {epoch+1}: train loss {train_loss:.3f} still "
                  f"above {cfg.min_progress_ratio:.2f} x first-epoch {first_loss:.3f}; "
                  f"convergence failure (Section 2.8)", flush=True)
            break

    model.load_state_dict(best_state)
    _, test_metrics, y_true, y_prob = evaluate(model, loaders["test"], criterion, cfg)

    final_loss = history[-1]["train_loss"]

    # Convergence criterion, Section 2.8: a run counts as converged only if the
    # mean training loss in the final epoch is at most half its first-epoch
    # value. A model that never learned produces numbers that look like
    # performance results but are not, and those runs are reported as
    # convergence failures rather than folded into the comparison.
    converged = first_loss is not None and final_loss <= 0.5 * first_loss

    return {
        "test_metrics": test_metrics,
        "confusion": confusion(y_true, y_prob).tolist(),
        "best_epoch": best_epoch,
        "best_val_score": best_score if math.isfinite(best_score) else float("nan"),
        "train_loss_first": first_loss,
        "train_loss_final": final_loss,
        "loss_ratio": (final_loss / first_loss) if first_loss else float("nan"),
        "converged": bool(converged),
        "epochs_run": len(history),
        "wall_clock_s": time.time() - t0,
        "history": history,
    }

@dataclass
class RunConfig:
    epochs: int = 100
    warmup_epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 0.05
    min_lr_factor: float = 0.01
    label_smoothing: float = 0.05
    grad_clip: float = 1.0
    use_class_weights: bool = True
    amp: bool = True
    checkpoint: str = "final"
    min_progress_epoch: int = 0
    min_progress_ratio: float = 0.9
    backbone_lr_factor: float = 1.0
    head_prefixes: Tuple[str, ...] = ()
    device: str = "cuda"
    log_every: int = 0


CHECKPOINT_VARIANTS = {
    "final": None,
    "best_val_auc_macro": "auc_macro",
    "best_val_f1_macro": "f1_macro",
    "best_val_f1_weighted": "f1_weighted",
}


def build_param_groups(model: nn.Module, cfg: RunConfig) -> List[Dict]:
    groups: Dict[Tuple[bool, bool], List[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_decay = (param.ndim <= 1 or name.endswith(".bias")
                    or "pos_embed" in name or "cls_token" in name)
        is_head = any(name.startswith(p) for p in cfg.head_prefixes)
        groups.setdefault((no_decay, is_head), []).append(param)
    out = []
    for (no_decay, is_head), params in sorted(groups.items()):
        lr = cfg.lr if (is_head or not cfg.head_prefixes) else cfg.lr * cfg.backbone_lr_factor
        out.append({"params": params, "weight_decay": 0.0 if no_decay else cfg.weight_decay, "lr": lr})
    return out


def _evaluate_full(model, loader, criterion, device, amp) -> Dict:
    model.eval()
    probs, targets = [], []
    loss_sum, nll_sum, n = 0.0, 0.0, 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels_dev = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=amp and device == "cuda"):
                logits = model(images)
            logits = logits.float()
            loss_sum += float(criterion(logits, labels_dev)) * images.size(0)
            nll_sum += float(nn.functional.cross_entropy(logits, labels_dev)) * images.size(0)
            n += images.size(0)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            targets.append(labels.numpy())
    return {"loss": loss_sum / n, "nll": nll_sum / n,
            "y_true": np.concatenate(targets), "y_prob": np.concatenate(probs)}


def fit_run(model, loaders, cfg: RunConfig, class_weight: torch.Tensor | None = None) -> Dict:
    from utils import metric_panel

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    dev = device.type
    model = model.to(device)
    weight = class_weight.to(device) if (class_weight is not None and cfg.use_class_weights) else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(build_param_groups(model, cfg), lr=cfg.lr, betas=(0.9, 0.999))
    tcfg = TrainConfig(epochs=cfg.epochs, warmup_epochs=cfg.warmup_epochs, min_lr_factor=cfg.min_lr_factor)
    scheduler = build_scheduler(optimizer, tcfg, len(loaders["train"]))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and dev == "cuda")

    best = {k: (-math.inf, -1, None) for k, m in CHECKPOINT_VARIANTS.items() if m}
    history: List[Dict] = []
    first_loss = None
    aborted_at = None
    t0 = time.time()

    for epoch in range(cfg.epochs):
        model.train()
        loss_sum, nll_sum, correct, seen = 0.0, 0.0, 0, 0
        lr_epoch = optimizer.param_groups[-1]["lr"]
        for images, labels in loaders["train"]:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev, enabled=cfg.amp and dev == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if cfg.grad_clip:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if cfg.grad_clip:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
            scheduler.step()
            with torch.no_grad():
                lf = logits.detach().float()
                nll_sum += float(nn.functional.cross_entropy(lf, labels)) * images.size(0)
                correct += int((lf.argmax(1) == labels).sum())
            loss_sum += loss.item() * images.size(0)
            seen += images.size(0)
        train_loss = loss_sum / seen
        if first_loss is None:
            first_loss = train_loss
        ev = _evaluate_full(model, loaders["val"], criterion, dev, cfg.amp)
        vm = metric_panel(ev["y_true"], ev["y_prob"])
        history.append({
            "epoch": epoch + 1,
            "lr": lr_epoch,
            "train_loss": train_loss,
            "train_acc": correct / seen,
            "train_nll": nll_sum / seen,
            "val_loss": ev["loss"],
            "val_nll": ev["nll"],
            "val_auc_macro": vm["auc_macro"],
            "val_f1_macro": vm["f1_macro"],
            "val_f1_weighted": vm["f1_weighted"],
            "val_accuracy": vm["accuracy"],
            "val_auc_healthy": vm["auc_healthy"],
            "val_auc_partial": vm["auc_partial"],
            "val_auc_complete": vm["auc_complete"],
        })
        for variant, key in CHECKPOINT_VARIANTS.items():
            if key is None:
                continue
            score = vm[key]
            if np.isfinite(score) and score > best[variant][0]:
                best[variant] = (score, epoch + 1,
                                 {k: v.detach().clone() for k, v in model.state_dict().items()})
        if cfg.log_every and (epoch + 1) % cfg.log_every == 0:
            print(f"    epoch {epoch + 1:3d}/{cfg.epochs} train {train_loss:.4f} acc {correct / seen:.3f} "
                  f"val {ev['loss']:.4f} auc {vm['auc_macro']:.3f} f1m {vm['f1_macro']:.3f}", flush=True)
        if (cfg.min_progress_epoch and epoch + 1 == cfg.min_progress_epoch
                and train_loss > cfg.min_progress_ratio * first_loss):
            aborted_at = epoch + 1
            break

    final_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    outputs = {}
    for variant in CHECKPOINT_VARIANTS:
        if variant == "final":
            state, epoch_sel, score = final_state, len(history), float("nan")
        else:
            score, epoch_sel, state = best[variant]
            if state is None:
                state, epoch_sel = final_state, len(history)
        model.load_state_dict(state)
        te = _evaluate_full(model, loaders["test"], criterion, dev, cfg.amp)
        va = _evaluate_full(model, loaders["val"], criterion, dev, cfg.amp)
        outputs[variant] = {"epoch": epoch_sel, "val_score": score,
                            "test_y_true": te["y_true"], "test_y_prob": te["y_prob"],
                            "val_y_true": va["y_true"], "val_y_prob": va["y_prob"]}
    model.load_state_dict(final_state)
    return {
        "history": history,
        "outputs": outputs,
        "train_loss_first": first_loss,
        "train_loss_last": history[-1]["train_loss"],
        "epochs_run": len(history),
        "aborted_at": aborted_at,
        "steps": len(history) * len(loaders["train"]),
        "steps_per_epoch": len(loaders["train"]),
        "wall_clock_s": time.time() - t0,
    }
