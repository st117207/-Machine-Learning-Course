"""Training loop for the hybrid PINN / multi-task EOS inversion model.

The script trains a :class:`model.MultiTaskMLP` to invert the Peng-Robinson EOS
of a CH4 + n-C7H16 mixture, i.e. to map the conservative state ``(rho, e, z1)``
to the Newton initialisation parameters ``(P, T, beta)`` and to the phase domain
``L / V / 2p``.

Following Iben et al. (2021), the training set is not fixed: a fresh batch of
exact thermodynamic states is generated every ``--regen-every`` epochs.  The
network therefore sees an effectively infinite stream of samples and cannot
overfit a finite data set.

Typical usage::

    # quick end-to-end smoke test (~15 s on a laptop)
    python src/train.py --smoke

    # a realistic run
    python src/train.py --n-train 4096 --n-val 1024 --epochs 100 \\
        --regen-every 10 --gen-workers 8

Artifacts:

* ``models/best.pt``  -- best validation checkpoint (weights + normaliser);
* ``models/last.pt``  -- checkpoint of the most recent epoch;
* ``runs/training_curves.png`` -- MSE and domain-accuracy curves (updated live);
* ``runs/history.json``        -- full metric history;
* ``runs/config.json``         -- resolved configuration of the run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

import matplotlib

matplotlib.use("Agg")  # headless-safe backend for saving training plots
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

try:  # package import: python -m src.train
    from .dataset import (
        DOMAIN_TWO_PHASE,
        DatasetConfig,
        GeneratedData,
        MinMaxNormalizer,
        ThermoDataset,
        generate_dataset,
        generate_dataset_parallel,
    )
    from .loss import HybridLoss
    from .model import build_model
except ImportError:  # script import: python src/train.py
    from dataset import (
        DOMAIN_TWO_PHASE,
        DatasetConfig,
        GeneratedData,
        MinMaxNormalizer,
        ThermoDataset,
        generate_dataset,
        generate_dataset_parallel,
    )
    from loss import HybridLoss
    from model import build_model


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DEFAULT_RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")

# T12b: minimum absolute number of skipped batches before the skipped-fraction
# abort rule may fire.  Isolated non-finite batches (a handful) are tolerated;
# sustained failure is caught by the >=3-consecutive-non-finite-epochs rule.
_MIN_SKIP_FLOOR = 5


def normalizer_from_config(config: DatasetConfig) -> MinMaxNormalizer:
    """Normaliser skeleton with the analytic target bounds of ``config``.

    Target ranges come from the configured physical domain (padded so the
    sigmoid head can represent boundary states).  The data-driven input bounds
    are filled in later by :func:`build_normalizer`.
    """
    logP_min = math.log(config.P_min)
    logP_max = math.log(config.P_max)
    pad_P = 0.02 * (logP_max - logP_min)
    pad_T = 0.02 * (config.T_max - config.T_min)
    return MinMaxNormalizer(
        input_min=np.zeros(3),
        input_max=np.ones(3),
        target_min=np.array([logP_min - pad_P, config.T_min - pad_T, -0.05]),
        target_max=np.array([logP_max + pad_P, config.T_max + pad_T, 1.05]),
    )



HISTORY_KEYS = (
    "train_loss",
    "val_loss",
    "train_mse",
    "val_mse",
    "train_ce",
    "val_ce",
    "train_physics",
    "val_physics",
    "train_domain_acc",
    "val_domain_acc",
    "train_n_skipped_batches",
    "train_worst_grad_norm",
    "epoch_time",
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Make the run reproducible as far as PyTorch/NumPy allow."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[train] CUDA requested but unavailable; falling back to CPU")
        return torch.device("cpu")
    return device


def normalizer_to_dict(normalizer: MinMaxNormalizer) -> dict[str, list[float]]:
    return {
        "input_min": normalizer.input_min.tolist(),
        "input_max": normalizer.input_max.tolist(),
        "target_min": normalizer.target_min.tolist(),
        "target_max": normalizer.target_max.tolist(),
    }


def build_normalizer(
    train_data: GeneratedData, val_data: GeneratedData, config: DatasetConfig
) -> MinMaxNormalizer:
    """Fixed normaliser shared by every regenerated training batch.

    Input bounds ``[log(rho), e, z1]`` are estimated from the initial train and
    validation sets and padded by 5 % of their span.  Target bounds
    ``[log(P), T, beta]`` come from the *configured physical ranges*, not from a
    finite sample, so later regenerated data can never fall outside the
    normalised interval and be clipped.
    """
    rho = np.concatenate([train_data.rho, val_data.rho])
    energy = np.concatenate([train_data.e, val_data.e])
    z1 = np.concatenate([train_data.z1, val_data.z1])
    P = np.concatenate([train_data.P, val_data.P])
    T = np.concatenate([train_data.T, val_data.T])
    beta = np.concatenate([train_data.beta, val_data.beta])

    normalizer = MinMaxNormalizer.from_data(rho, energy, z1, P, T, beta)

    # Pad the data-driven input ranges against future out-of-sample states.
    span = normalizer.input_max - normalizer.input_min
    normalizer.input_min = normalizer.input_min - 0.05 * span
    normalizer.input_max = normalizer.input_max + 0.05 * span

    # Analytic target ranges from the configured physical domain, padded so
    # that every true target lies strictly inside (0, 1).  Without the pad the
    # sigmoid head can never represent points exactly on the boundary (for
    # example beta = 0/1 in a single-phase state).
    logP_min = math.log(config.P_min)
    logP_max = math.log(config.P_max)
    pad_P = 0.02 * (logP_max - logP_min)
    pad_T = 0.02 * (config.T_max - config.T_min)
    normalizer.target_min = np.array(
        [logP_min - pad_P, config.T_min - pad_T, -0.05], dtype=np.float64
    )
    normalizer.target_max = np.array(
        [logP_max + pad_P, config.T_max + pad_T, 1.05], dtype=np.float64
    )
    return normalizer


def generate_split(
    n_samples: int,
    config: DatasetConfig,
    workers: int,
    label: str,
) -> GeneratedData:
    """Generate one dataset split and report its wall-clock cost."""
    start = time.perf_counter()
    if workers > 1:
        data = generate_dataset_parallel(
            n_samples, config=config, workers=workers, verbose=False
        )
    else:
        data = generate_dataset(n_samples, config=config, verbose=False)
    elapsed = time.perf_counter() - start
    two_phase = float(np.mean(data.domain == DOMAIN_TWO_PHASE))
    print(
        f"[train] {label}: {n_samples} samples, two-phase fraction "
        f"{two_phase:.3f}, {elapsed:.1f} s"
    )
    return data


# ---------------------------------------------------------------------------
# One epoch
# ---------------------------------------------------------------------------


def _grad_norm(model: torch.nn.Module) -> float:
    """Global L2 norm of all parameter gradients (inf if any element non-finite)."""
    total = 0.0
    for prm in model.parameters():
        if prm.grad is None:
            continue
        g = prm.grad.detach()
        if not bool(torch.isfinite(g).all()):
            return float("inf")
        total += float((g * g).sum())
    return math.sqrt(total)


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: HybridLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    use_physics: bool = True,
    skip_state: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Train (``optimizer`` given) or evaluate for one epoch.

    T12b safety: before ``optimizer.step()`` the loss and the clipped gradient
    norm are checked for finiteness.  If either is non-finite the batch is
    skipped (``zero_grad``, no step), a counter is incremented, and -- the first
    time it happens -- the offending batch and the current weights are saved to
    ``skip_state['runs_dir']`` as ``bad_batch.pt`` / ``bad_weights.pt``.  Skipped
    batches are excluded from the reported metric averages.
    """
    training = optimizer is not None
    model.train(training)

    totals = {
        "loss": 0.0,
        "mse": 0.0,
        "ce": 0.0,
        "physics": 0.0,
        "domain_acc": 0.0,
    }
    n_batches = 0
    n_skipped = 0
    n_seen = 0
    worst_gn = 0.0

    with torch.set_grad_enabled(training):
        for batch in loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            domain = batch["domain"].to(device)

            physics = None
            if use_physics:
                physics = {
                    "x1": batch["x1"].to(device),
                    "y1": batch["y1"].to(device),
                }

            params, logits = model(x)
            loss, parts = criterion(params, logits, y, domain, physics)
            n_seen += 1

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                # Capture the pre-clip grad norm for logging, then clip.
                gn_raw = _grad_norm(model)
                clip_coef = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=5.0
                )
                gn = _grad_norm(model)  # post-clip norm (finite check below)
                loss_val = float(loss.detach())
                loss_ok = math.isfinite(loss_val)
                gn_ok = math.isfinite(gn_raw) and math.isfinite(gn) and \
                    math.isfinite(float(clip_coef))
                if not (loss_ok and gn_ok):
                    # Non-finite: do NOT step.  Zero the grads and count.
                    optimizer.zero_grad(set_to_none=True)
                    n_skipped += 1
                    if skip_state is not None:
                        skip_state["n_skipped"] = skip_state.get("n_skipped", 0) + 1
                        if not skip_state.get("saved_bad", False):
                            _save_bad_batch(skip_state["runs_dir"], batch, model,
                                            loss_val, gn_raw, skip_state)
                            skip_state["saved_bad"] = True
                    continue
                worst_gn = max(worst_gn, gn_raw)
                optimizer.step()

            totals["loss"] += float(loss.detach())
            for key in ("mse", "ce", "physics", "domain_acc"):
                totals[key] += parts[key]
            n_batches += 1

    if n_batches == 0 and n_skipped == 0:
        raise RuntimeError("Empty data loader.")
    denom = n_batches if n_batches > 0 else 1
    result = {key: value / denom for key, value in totals.items()}
    result["n_skipped_batches"] = float(n_skipped)
    result["n_seen_batches"] = float(n_seen)
    result["worst_grad_norm"] = float(worst_gn)
    return result


def _save_bad_batch(runs_dir: str, batch: dict[str, Any], model: torch.nn.Module,
                    loss_val: float, gn_raw: float, skip_state: dict[str, Any]) -> None:
    """Persist the first offending batch + current weights into ``runs_dir``."""
    try:
        os.makedirs(runs_dir, exist_ok=True)
        payload = {
            "epoch": skip_state.get("epoch"),
            "loss": loss_val,
            "grad_norm": gn_raw,
            "batch": {k: v.detach().cpu() for k, v in batch.items()
                      if torch.is_tensor(v)},
            "weights": {k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()},
        }
        path = os.path.join(runs_dir, "bad_batch.pt")
        torch.save(payload, path)
        print(f"[train] WARN non-finite batch saved to {path} "
              f"(epoch={skip_state.get('epoch')}, loss={loss_val}, "
              f"grad_norm={gn_raw})")
    except Exception as exc:  # noqa: BLE001
        print(f"[train] WARN could not save bad_batch.pt: {exc}")


def train_model(
    model: torch.nn.Module,
    criterion: HybridLoss,
    model_kwargs: dict[str, Any],
    base_config: DatasetConfig,
    args: argparse.Namespace,
    device: torch.device,
    gen_workers: int,
    history_path: str,
    curves_path: str,
) -> tuple[dict[str, list[float]], float, int, float]:
    """Full training loop shared by the CLI and the ablation study.

    The loop implements periodic dataset regeneration, the linear physics
    warm-up, supervised checkpoint selection and incremental history/plot
    updates.  The initial data split and the normaliser are built here as well,
    so two runs with the same ``args`` see exactly the same data sequence.

    The random seeds are (re)set at the start of every call, so the data
    sequence is reproducible even when several models are trained in one
    process (ablation study).

    Returns ``(history, best_val_score, best_epoch, total_seconds)``.
    """
    set_seed(args.seed)
    train_config = replace(base_config, seed=args.seed + 1)
    val_config = replace(base_config, seed=args.seed + 500_003)

    train_data = generate_split(args.n_train, train_config, gen_workers, "train")
    val_data = generate_split(args.n_val, val_config, gen_workers, "validation")
    normalizer = build_normalizer(train_data, val_data, base_config)
    criterion.set_normalizer(normalizer)

    train_loader = DataLoader(
        ThermoDataset(train_data, normalizer=normalizer),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        ThermoDataset(val_data, normalizer=normalizer),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    history: dict[str, list[float]] = {key: [] for key in HISTORY_KEYS}

    best_val = math.inf
    best_epoch = 0
    regen_count = 0
    started = time.perf_counter()

    # T12b: non-finite guard state.
    runs_dir = getattr(args, "runs_dir", DEFAULT_RUNS_DIR)
    skip_state: dict[str, Any] = {
        "runs_dir": runs_dir,
        "n_skipped": 0,
        "saved_bad": False,
        "epoch": 0,
    }
    stop_reason = "completed"
    consecutive_nonfinite_epochs = 0
    total_skipped = 0
    total_seen = 0
    warning_issued = False

    for epoch in range(1, args.epochs + 1):
        if (
            args.regen_every > 0
            and epoch > 1
            and (epoch - 1) % args.regen_every == 0
        ):
            regen_count += 1
            new_config = replace(
                base_config, seed=args.seed + 1 + regen_count * 100_003
            )
            train_data = generate_split(
                args.n_train, new_config, gen_workers, f"train (regen {regen_count})"
            )
            # Keep the original normaliser: the network output mapping and the
            # validation set must remain fixed across regenerations.
            train_loader = DataLoader(
                ThermoDataset(train_data, normalizer=normalizer),
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                drop_last=False,
            )

        epoch_start = time.perf_counter()
        if not args.no_physics:
            if args.physics_warmup > 0:
                ramp = min(1.0, epoch / float(args.physics_warmup))
            else:
                ramp = 1.0
            criterion.lambda_pinn = args.lambda_pinn * ramp
        skip_state["epoch"] = epoch
        train_metrics = train_epoch(model, train_loader, criterion, device, optimizer,
                                    skip_state=skip_state)
        val_metrics = evaluate_epoch(model, val_loader, criterion, device)
        epoch_time = time.perf_counter() - epoch_start

        # T12b: per-epoch non-finite accounting.
        epoch_skipped = int(train_metrics.get("n_skipped_batches", 0))
        epoch_seen = int(train_metrics.get("n_seen_batches", 0))
        total_skipped += epoch_skipped
        total_seen += epoch_seen
        if epoch_skipped > 0:
            consecutive_nonfinite_epochs += 1
        else:
            consecutive_nonfinite_epochs = 0

        # Model selection uses the supervised objective only.  The physics term
        # is a soft regulariser and fluctuates strongly when the predicted
        # states briefly cross a phase boundary; it should not decide which
        # checkpoint is kept.
        val_score = (
            (1.0 - args.lambda_cls) * val_metrics["mse"]
            + args.lambda_cls * val_metrics["ce"]
        )

        for key, value in train_metrics.items():
            if f"train_{key}" in history:
                history[f"train_{key}"].append(value)
        for key, value in val_metrics.items():
            if f"val_{key}" in history:
                history[f"val_{key}"].append(value)
        history["epoch_time"].append(epoch_time)

        warn_tag = ""
        if epoch_skipped > 0:
            warn_tag = f"  [WARN {epoch_skipped} skipped batch(es)]"
            warning_issued = True

        print(
            f"[{epoch:4d}/{args.epochs}] "
            f"train loss={train_metrics['loss']:.5f} "
            f"mse={train_metrics['mse']:.5f} "
            f"ce={train_metrics['ce']:.4f} "
            f"phys={train_metrics['physics']:.3e} "
            f"acc={train_metrics['domain_acc']:.3f} | "
            f"val loss={val_metrics['loss']:.5f} "
            f"mse={val_metrics['mse']:.5f} "
            f"acc={val_metrics['domain_acc']:.3f} | "
            f"{epoch_time:.2f} s{warn_tag}"
        )

        # T12b: best checkpoint ONLY on a finite val_score.
        val_score_finite = math.isfinite(val_score)
        if val_score_finite and val_score < best_val:
            best_val = val_score
            best_epoch = epoch
            save_checkpoint(
                os.path.join(args.models_dir, "best.pt"),
                model,
                normalizer,
                model_kwargs,
                base_config,
                args,
                epoch,
                {
                    "val_score": val_score,
                    **{f"val_{k}": v for k, v in val_metrics.items()},
                    **{f"train_{k}": v for k, v in train_metrics.items()},
                },
            )
            print(f"         new best checkpoint (val score={best_val:.6f})")
        elif not val_score_finite:
            print("         WARN non-finite val_score; best.pt NOT overwritten")

        # T12b: last checkpoint ONLY when the epoch metrics are finite.
        epoch_finite = (
            math.isfinite(float(train_metrics["loss"]))
            and math.isfinite(float(val_metrics["loss"]))
            and val_score_finite
        )
        if epoch_finite:
            save_checkpoint(
                os.path.join(args.models_dir, "last.pt"),
                model,
                normalizer,
                model_kwargs,
                base_config,
                args,
                epoch,
                {
                    **{f"val_{k}": v for k, v in val_metrics.items()},
                    **{f"train_{k}": v for k, v in train_metrics.items()},
                },
            )
        else:
            print("         WARN non-finite epoch metrics; last.pt NOT overwritten")

        with open(history_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    **history,
                    "_meta": {
                        "stop_reason": stop_reason,
                        "n_skipped_total": total_skipped,
                        "n_seen_total": total_seen,
                        "warning_issued": warning_issued,
                    },
                },
                handle,
                indent=2,
            )

        if args.plot_every > 0 and (
            epoch % args.plot_every == 0 or epoch == args.epochs
        ):
            plot_history(
                history,
                curves_path,
                title=(
                    "Hybrid PINN EOS inversion -- "
                    f"epoch {epoch}/{args.epochs}"
                ),
            )

        # T12b: emergency exit -- >= 3 consecutive non-finite epochs, or the
        # skipped fraction exceeds 0.1% of all batches seen so far.
        if consecutive_nonfinite_epochs >= 3:
            stop_reason = (
                f"abort_nonfinite_consecutive (epoch {epoch}: "
                f"{consecutive_nonfinite_epochs} consecutive non-finite epochs)"
            )
            print(f"[train] FATAL: {stop_reason}; aborting with exit code 1.")
            _write_stop_reason(history_path, stop_reason, total_skipped, total_seen)
            return history, best_val, best_epoch, time.perf_counter() - started, 1
        # A small number of isolated non-finite batches must be tolerated: the
        # fraction is only meaningful once a minimum absolute number of skips has
        # accumulated (otherwise a single early NaN in epoch 1 trips the rule
        # purely because the denominator is still small).  Sustained failure is
        # already covered by the >=3-consecutive-epochs rule above.
        if (total_skipped >= _MIN_SKIP_FLOOR
                and total_seen > 0
                and (total_skipped / total_seen) > 1.0e-3):
            stop_reason = (
                f"abort_nonfinite_fraction (epoch {epoch}: skipped "
                f"{total_skipped}/{total_seen} = {100.0 * total_skipped / total_seen:.4f}% "
                f"> 0.1%, >= {_MIN_SKIP_FLOOR} skips)"
            )
            print(f"[train] FATAL: {stop_reason}; aborting with exit code 1.")
            _write_stop_reason(history_path, stop_reason, total_skipped, total_seen)
            return history, best_val, best_epoch, time.perf_counter() - started, 1

    if warning_issued:
        stop_reason = (
            f"completed_with_warnings (skipped {total_skipped}/{total_seen} batches)"
        )
    _write_stop_reason(history_path, stop_reason, total_skipped, total_seen)
    return history, best_val, best_epoch, time.perf_counter() - started, 0


def _write_stop_reason(history_path: str, stop_reason: str,
                       total_skipped: int, total_seen: int) -> None:
    """Append/refresh the stop_reason metadata in history.json."""
    try:
        with open(history_path, "r", encoding="utf-8") as fh:
            hist = json.load(fh)
    except Exception:  # noqa: BLE001
        hist = {}
    if not isinstance(hist, dict):
        hist = {}
    hist.setdefault("_meta", {})
    hist["_meta"]["stop_reason"] = stop_reason
    hist["_meta"]["n_skipped_total"] = total_skipped
    hist["_meta"]["n_seen_total"] = total_seen
    hist["_meta"]["skipped_fraction"] = (
        float(total_skipped) / float(total_seen) if total_seen else 0.0
    )
    with open(history_path, "w", encoding="utf-8") as fh:
        json.dump(hist, fh, indent=2)
    print(f"[train] stop_reason = {stop_reason}")


def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: HybridLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    skip_state: dict[str, Any] | None = None,
) -> dict[str, float]:
    """One gradient-training epoch (used by :func:`train_model`)."""
    return run_epoch(model, loader, criterion, device, optimizer=optimizer,
                     skip_state=skip_state)


def evaluate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: HybridLoss,
    device: torch.device,
) -> dict[str, float]:
    """One no-grad evaluation epoch (used by :func:`train_model`)."""
    return run_epoch(model, loader, criterion, device, optimizer=None)


# ---------------------------------------------------------------------------
# Plotting and checkpointing
# ---------------------------------------------------------------------------


def plot_history(history: dict[str, list[float]], path: str, title: str) -> None:
    """Save the MSE and domain-accuracy learning curves."""
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, (ax_mse, ax_acc) = plt.subplots(1, 2, figsize=(12.0, 4.3), dpi=130)

    ax_mse.plot(epochs, history["train_mse"], label="train", linewidth=1.8)
    ax_mse.plot(epochs, history["val_mse"], label="validation", linewidth=1.8)
    ax_mse.set_xlabel("epoch")
    ax_mse.set_ylabel("normalised MSE")
    ax_mse.set_title("Parameter regression")
    ax_mse.grid(True, alpha=0.3)
    ax_mse.legend()
    if min(history["train_mse"] + history["val_mse"]) > 0.0:
        ax_mse.set_yscale("log")

    ax_acc.plot(
        epochs, history["train_domain_acc"], label="train", linewidth=1.8
    )
    ax_acc.plot(
        epochs, history["val_domain_acc"], label="validation", linewidth=1.8
    )
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_ylim(0.0, 1.02)
    ax_acc.set_title("Phase-domain classification")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend()

    for axis in (ax_mse, ax_acc):
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    normalizer: MinMaxNormalizer,
    model_kwargs: dict[str, Any],
    dataset_config: DatasetConfig,
    args: argparse.Namespace,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "normalizer": normalizer_to_dict(normalizer),
            "model_kwargs": model_kwargs,
            "dataset_config": asdict(dataset_config),
            "train_args": vars(args),
            "epoch": int(epoch),
            "metrics": {key: float(value) for key, value in metrics.items()},
        },
        path,
    )


def load_checkpoint(
    path: str, device: torch.device | str = "cpu"
) -> tuple[torch.nn.Module, MinMaxNormalizer, dict[str, Any]]:
    """Rebuild a trained model and its normaliser from a checkpoint.

    Returns ``(model, normalizer, raw_checkpoint)``.  Useful for evaluation or
    for the Newton-refinement stage that consumes the network initial guess.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    n = checkpoint["normalizer"]
    normalizer = MinMaxNormalizer(
        n["input_min"], n["input_max"], n["target_min"], n["target_max"]
    )
    model_kwargs = dict(checkpoint["model_kwargs"])
    model_kwargs["hidden_dims"] = tuple(model_kwargs["hidden_dims"])
    model = build_model(**model_kwargs).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, normalizer, checkpoint


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the hybrid PINN model for PR-EOS inversion"
    )
    parser.add_argument("--n-train", type=int, default=2048)
    parser.add_argument("--n-val", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--regen-every",
        type=int,
        default=10,
        help="regenerate the training set every N epochs (0 disables)",
    )
    parser.add_argument("--lambda-cls", type=float, default=1.0e-2)
    parser.add_argument("--lambda-pinn", type=float, default=1.0e-3)
    parser.add_argument(
        "--physics-warmup",
        type=int,
        default=5,
        help="linearly ramp lambda_pinn over this many epochs (0 disables)",
    )
    parser.add_argument(
        "--no-physics", action="store_true", help="disable the fugacity penalty"
    )
    parser.add_argument(
        "--hidden-dims", type=int, nargs="+", default=[64, 128, 128, 64]
    )
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--gen-workers",
        type=int,
        default=0,
        help="dataset generation processes (0 = auto)",
    )
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--models-dir", type=str, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--runs-dir", type=str, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--plot-every", type=int, default=1)
    parser.add_argument("--two-phase-fraction", type=float, default=0.5)
    parser.add_argument("--T-min", type=float, default=250.0)
    parser.add_argument("--T-max", type=float, default=520.0)
    parser.add_argument("--P-min", type=float, default=1.0e5)
    parser.add_argument("--P-max", type=float, default=5.0e7)
    parser.add_argument("--z-min", type=float, default=0.05)
    parser.add_argument("--z-max", type=float, default=0.95)
    parser.add_argument(
        "--exact",
        action="store_true",
        help="use the full stability-tested flash during sampling",
    )
    parser.add_argument(
        "--labeling",
        type=str,
        default="legacy",
        choices=("legacy", "flash_consistent"),
        help="labelling mode (legacy = current behaviour; flash_consistent = "
        "stability-checked two-phase labels)",
    )
    parser.add_argument(
        "--root-solver",
        type=str,
        default="bracketed",
        choices=("legacy", "bracketed"),
        help="PR cubic root solver used by the differentiable physics penalty",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny fast preset for an end-to-end smoke test",
    )

    args = parser.parse_args(argv)

    if args.smoke:
        args.n_train = 128
        args.n_val = 64
        args.epochs = 2
        args.batch_size = 32
        args.regen_every = 1
        args.gen_workers = 1
        args.plot_every = 1

    if args.n_train <= 0 or args.n_val <= 0:
        parser.error("--n-train and --n-val must be positive")
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if not (0.0 <= args.lambda_cls <= 1.0):
        parser.error("--lambda-cls must lie in [0, 1]")
    if args.lambda_pinn < 0.0:
        parser.error("--lambda-pinn must be non-negative")
    if args.physics_warmup < 0:
        parser.error("--physics-warmup must be non-negative")
    if not (0.0 < args.two_phase_fraction < 1.0):
        parser.error("--two-phase-fraction must lie strictly between 0 and 1")
    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)

    device = resolve_device(args.device)
    base_config = DatasetConfig(
        T_min=args.T_min,
        T_max=args.T_max,
        P_min=args.P_min,
        P_max=args.P_max,
        z_min=args.z_min,
        z_max=args.z_max,
        two_phase_fraction=args.two_phase_fraction,
        seed=args.seed,
        fast=not args.exact,
        labeling=getattr(args, "labeling", "legacy"),
    )

    cpu_count = os.cpu_count() or 1
    gen_workers = args.gen_workers if args.gen_workers > 0 else min(8, cpu_count)

    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.runs_dir, exist_ok=True)
    curves_path = os.path.join(args.runs_dir, "training_curves.png")
    history_path = os.path.join(args.runs_dir, "history.json")
    config_path = os.path.join(args.runs_dir, "config.json")

    print(f"[train] device={device}, generation workers={gen_workers}")
    print(
        f"[train] model hidden layers={args.hidden_dims}, "
        f"lambda_cls={args.lambda_cls}, lambda_pinn={args.lambda_pinn}"
    )

    # --- model, loss, optimiser -------------------------------------------
    # The normaliser is built inside train_model() from the initial split.  The
    # loss object here only carries the weighting; its normaliser placeholder
    # is replaced before the first forward pass.
    model_kwargs = {
        "input_dim": 3,
        "hidden_dims": tuple(args.hidden_dims),
        "n_params": 3,
        "n_classes": 3,
        "dropout": args.dropout,
    }
    model = build_model(**model_kwargs).to(device)
    criterion = HybridLoss(
        normalizer_from_config(base_config),
        lambda_cls=args.lambda_cls,
        lambda_pinn=args.lambda_pinn,
        use_physics=not args.no_physics,
        root_solver=getattr(args, "root_solver", "bracketed"),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    print(f"[train] trainable parameters: {model.count_parameters():,}")

    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "train_args": vars(args),
                "dataset_config": asdict(base_config),
                "normalizer": normalizer_to_dict(normalizer_from_config(base_config)),
                "model_kwargs": {**model_kwargs, "hidden_dims": list(args.hidden_dims)},
            },
            handle,
            indent=2,
        )

    # --- training loop -----------------------------------------------------
    history, best_val, best_epoch, total_time, exit_code = train_model(
        model,
        criterion,
        model_kwargs,
        base_config,
        args,
        device,
        gen_workers,
        history_path,
        curves_path,
    )

    stop_reason = ""
    try:
        with open(history_path, "r", encoding="utf-8") as handle:
            stop_reason = json.load(handle).get("_meta", {}).get("stop_reason", "")
    except Exception:  # noqa: BLE001
        pass

    print(
        f"[train] finished {args.epochs} epochs in {total_time:.1f} s; "
        f"best epoch {best_epoch} with val score {best_val:.6f}"
    )
    print(f"[train] stop_reason: {stop_reason}")
    print(f"[train] best weights: {os.path.join(args.models_dir, 'best.pt')}")
    print(f"[train] curves:       {curves_path}")
    print(f"[train] history:      {history_path}")
    if exit_code != 0:
        print(f"[train] EXIT CODE {exit_code} (non-finite guard triggered)")
    return int(exit_code)


if __name__ == "__main__":
    sys.exit(main())
