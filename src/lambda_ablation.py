"""Ablation of the physics-penalty weight ``lambda_pinn``.

Trains (or reuses) several networks that differ *only* in ``lambda_pinn``:

    lambda_pinn in {0, 1e-4, 1e-3, 1e-2}

Architecture, optimiser, seed, schedule, data sequence and the 5-epoch
linear warm-up are taken verbatim from the main experiment
(``runs/config.json``), so the four runs are directly comparable.  Every run is
written to its own directory (``runs/lambda_ablation/lambda_<tag>/``) with
``models/best.pt``, ``history.json`` and ``config.json``.

Each trained network is then evaluated on the fixed 2048-point test set
(``data/test_2048.npz``):

* domain-classification accuracy and MAE of ``P``, ``T``, ``beta`` overall,
  at the phase boundary and per phase domain;
* the equilibrium (fugacity) residual of the raw prediction at the *true*
  phase compositions -- median, mean and the 90/99-th percentiles;
* the first-attempt divergence ratio ``f_div^1`` of Neural-Newton, i.e. the
  fraction of points whose first Newton attempt does not reach the tolerance
  (this needs the damped-Newton refinement from ``neural_newton.py``).

Artifacts:

* ``runs/lambda_ablation.json``      -- the summary consumed by the thesis;
* ``runs/lambda_ablation/<run>/``    -- checkpoints, history, config;
* ``runs/plots/lambda_ablation.png`` -- the figure (copied to
  ``thesis/images/``).

Typical usage::

    python src/lambda_ablation.py --train            # train missing runs + evaluate
    python src/lambda_ablation.py                    # evaluate existing runs only
    python src/lambda_ablation.py --runs 1e-4 1e-2   # subset of the grid
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "runs", "config.json")
DEFAULT_DATA = os.path.join(PROJECT_ROOT, "data", "test_2048.npz")
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "runs")
BENCH_PATH = os.path.join(PROJECT_ROOT, "runs", "benchmark_results.json")
LAMBDA_GRID = (0.0, 1.0e-4, 1.0e-3, 1.0e-2)
BOUNDARY_BAND = 0.15
DOMAIN_NAMES = {0: "liquid", 1: "vapour", 2: "two-phase"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def tag_of(lam: float) -> str:
    """Filesystem-safe directory name for a lambda value (``0``, ``1e-4``...)."""
    if lam == 0.0:
        return "0"
    return f"{lam:.0e}".replace("e-0", "e-")


def parse_lambdas(values: list[str] | None) -> list[float]:
    if not values:
        return list(LAMBDA_GRID)
    out = []
    for text in values:
        lam = float(text)
        if lam < 0.0:
            raise SystemExit("lambda_pinn must be non-negative")
        out.append(lam)
    return sorted(set(out))


def boundary_mask(beta: np.ndarray) -> np.ndarray:
    """Points with ``0 < beta < 0.15`` or ``0.85 < beta < 1``."""
    return ((beta > 0.0) & (beta < BOUNDARY_BAND)) | (
        (beta > 1.0 - BOUNDARY_BAND) & (beta < 1.0)
    )


def _mae(values: np.ndarray, target: np.ndarray) -> float:
    if values.size == 0:
        return math.nan
    return float(np.mean(np.abs(values - target)))


# ---------------------------------------------------------------------------
# Training one lambda
# ---------------------------------------------------------------------------


def train_run(lam: float, out_dir: str, config_path: str, workers: int) -> str:
    """Train one network with the main-experiment hyper-parameters.

    Returns the path of ``models/best.pt``.  The normaliser bounds, seeds and
    the regenerated data sequence are those of ``runs/config.json``; only
    ``lambda_pinn`` differs.
    """
    import torch

    from train import (
        DatasetConfig,
        HybridLoss,
        build_model,
        normalizer_from_config,
        train_model,
    )

    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    base_args = dict(config["train_args"])
    dataset_config = DatasetConfig(**config["dataset_config"])
    model_kwargs = dict(config["model_kwargs"])
    model_kwargs["hidden_dims"] = tuple(model_kwargs["hidden_dims"])

    args = argparse.Namespace(**base_args)
    args.lambda_pinn = float(lam)
    args.models_dir = out_dir
    args.runs_dir = out_dir
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cpu")
    model = build_model(**model_kwargs).to(device)
    criterion = HybridLoss(
        normalizer_from_config(dataset_config),
        lambda_cls=args.lambda_cls,
        lambda_pinn=args.lambda_pinn,
        use_physics=not args.no_physics,
    ).to(device)

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "train_args": vars(args),
                "dataset_config": config["dataset_config"],
                "normalizer": config["normalizer"],
                "model_kwargs": {**model_kwargs, "hidden_dims": list(model_kwargs["hidden_dims"])},
            },
            handle,
            indent=2,
        )

    print(f"[lambda] ==== training lambda_pinn={lam:g} in {out_dir} ====")
    history, best_val, best_epoch, total_time, _exit_code = train_model(
        model,
        criterion,
        model_kwargs,
        dataset_config,
        args,
        device,
        workers,
        os.path.join(out_dir, "history.json"),
        os.path.join(out_dir, "training_curves.png"),
    )
    print(
        f"[lambda] lambda_pinn={lam:g}: {total_time:.0f} s, "
        f"best epoch {best_epoch}, val score {best_val:.6f}"
    )
    return os.path.join(out_dir, "best.pt")


# ---------------------------------------------------------------------------
# Fugacity residual (worker side)
# ---------------------------------------------------------------------------


def _fugacity_point(args: tuple[float, float, float, float]) -> float:
    """max_i |ln f_i^L - ln f_i^V| at the true phase compositions."""
    import torch

    from loss import DifferentiablePR

    T, P, x1, y1 = args
    if not (math.isfinite(T) and math.isfinite(P) and P > 0.0 and T > 0.0):
        return math.nan
    eos = DifferentiablePR()
    x1 = float(min(max(x1, 1.0e-7), 1.0 - 1.0e-7))
    y1 = float(min(max(y1, 1.0e-7), 1.0 - 1.0e-7))
    try:
        with torch.no_grad():
            lnphiL = eos.ln_phi(
                torch.tensor([T], dtype=torch.float64),
                torch.tensor([P], dtype=torch.float64),
                torch.tensor([x1], dtype=torch.float64),
                "liquid",
            ).numpy()[0]
            lnphiV = eos.ln_phi(
                torch.tensor([T], dtype=torch.float64),
                torch.tensor([P], dtype=torch.float64),
                torch.tensor([y1], dtype=torch.float64),
                "vapour",
            ).numpy()[0]
    except Exception:  # noqa: BLE001
        return math.nan
    lnfL = np.log(np.array([x1, 1.0 - x1])) + lnphiL
    lnfV = np.log(np.array([y1, 1.0 - y1])) + lnphiV
    return float(np.max(np.abs(lnfL - lnfV)))


def _summarize_residual(values: np.ndarray) -> dict[str, Any]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0}
    return {
        "n": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
    }


# ---------------------------------------------------------------------------
# Evaluation of one trained network
# ---------------------------------------------------------------------------


def evaluate_run(
    checkpoint: str,
    data: Any,
    newton_workers: int,
    newton_budget: float,
    tol: float,
    max_iter: int,
    timing_repeats: int,
    reuse_benchmark: bool = False,
) -> dict[str, Any]:
    """Regression, fugacity and Neural-Newton statistics for one network."""
    import torch

    from benchmark import _newton_by_true_domain, iteration_study, predict_batches
    from train import load_checkpoint

    model, normalizer, checkpoint_data = load_checkpoint(checkpoint, device="cpu")
    entry = {
        "path": checkpoint,
        "model": model,
        "normalizer": normalizer,
        "checkpoint": checkpoint_data,
    }
    pred = predict_batches(entry, data)

    correct = pred["domain"] == data.domain
    two_phase = np.where(data.domain == 2)[0]
    near = boundary_mask(data.beta) & (data.domain == 2)
    everything = np.ones(len(data), dtype=bool)

    def block(mask: np.ndarray) -> dict[str, Any]:
        if not mask.any():
            return {"n": 0}
        return {
            "n": int(mask.sum()),
            "domain_accuracy_percent": 100.0 * float(np.mean(correct[mask])),
            "mae_P_Pa": _mae(pred["P"][mask], data.P[mask]),
            "mae_P_bar": _mae(pred["P"][mask], data.P[mask]) / 1.0e5,
            "mae_T_K": _mae(pred["T"][mask], data.T[mask]),
            "mae_beta": _mae(pred["beta"][mask], data.beta[mask]),
            "mape_P_percent": float(
                100.0
                * np.mean(np.abs(pred["P"][mask] - data.P[mask]) / data.P[mask])
            ),
        }

    regression = {
        "domain_accuracy_percent": 100.0 * float(np.mean(correct)),
        "overall": block(everything),
        "liquid": block(data.domain == 0),
        "vapour": block(data.domain == 1),
        "two_phase": block(data.domain == 2),
        "single_phase": block(data.domain != 2),
        "near_boundary": block(near),
    }

    # Fugacity residual at the true equilibrium compositions.  ``benchmark.py``
    # already stores the per-point values for the main network; reuse them so
    # that the statistics use exactly the same valid points (``ok`` status).
    bench_entry = None
    if reuse_benchmark and os.path.exists(BENCH_PATH):
        with open(BENCH_PATH, encoding="utf-8") as handle:
            bench_all = json.load(handle)
        bench_entry = bench_all.get("ablation", {}).get("pinn", {}).get("fugacity")
        if bench_entry is not None and not bench_entry.get("raw"):
            bench_entry = None
    if bench_entry is not None:
        raw = bench_entry["raw"]
        status = np.asarray(raw["status"], dtype=object)
        values = np.asarray(raw["residual"], dtype=float)
        ok = status == "ok"
        indices = np.asarray(bench_entry["indices"], dtype=int)
        near_idx = boundary_mask(data.beta[indices])
        fugacity = {
            "two_phase": _summarize_residual(values[ok]),
            "near_boundary": _summarize_residual(values[ok & near_idx]),
            "source": "benchmark_results.json",
        }
    else:
        tasks = [
            (float(pred["T"][i]), float(pred["P"][i]), float(data.x1[i]), float(data.y1[i]))
            for i in two_phase
        ]
        if newton_workers > 1:
            with ProcessPoolExecutor(max_workers=newton_workers) as pool:
                values = np.array(list(pool.map(_fugacity_point, tasks, chunksize=32)))
        else:
            values = np.array([_fugacity_point(t) for t in tasks])
        near_idx = boundary_mask(data.beta[two_phase])
        fugacity = {
            "two_phase": _summarize_residual(values),
            "near_boundary": _summarize_residual(values[near_idx]),
            "source": "computed",
        }

    # Neural-Newton: the network prediction is the first guess.
    sn_tasks = [
        (
            float(data.rho[i]),
            float(data.e[i]),
            float(data.z1[i]),
            int(data.domain[i]),
            1.0e5,
            385.0,
            tol,
            max_iter,
            newton_budget,
        )
        for i in range(len(data))
    ]
    nn_tasks = [
        (
            float(data.rho[i]),
            float(data.e[i]),
            float(data.z1[i]),
            int(data.domain[i]),
            float(pred["P"][i]),
            float(pred["T"][i]),
            float(pred["beta"][i]),
            int(pred["domain"][i]),
            tol,
            max_iter,
            newton_budget,
        )
        for i in range(len(data))
    ]
    probe = np.linspace(0, len(data) - 1, num=min(32, len(data)), dtype=int)
    fwd_tasks = [(float(data.P[i]), float(data.T[i]), float(data.z1[i])) for i in probe]

    newton = iteration_study(
        sn_tasks, nn_tasks, fwd_tasks, data, newton_workers, timing_repeats, newton_budget
    )
    nn = newton["neural_newton"]
    newton_by_domain = _newton_by_true_domain(newton, data)

    first = np.asarray(nn["per_point"]["converged_first"], dtype=bool)
    final = np.asarray(nn["per_point"]["converged_final"], dtype=bool)
    single = data.domain != 2
    newton_summary = {
        "f_div_1_percent": nn["f_div_1_percent"],
        "f_div_2_percent": nn["f_div_2_percent"],
        "converged_first": nn["converged_first"],
        "converged_final": nn["converged_final"],
        "n": nn["n"],
        "f_div_1_single_phase_percent": 100.0 * float(np.mean(~first[single])),
        "f_div_1_two_phase_percent": 100.0 * float(np.mean(~first[~single])),
        "mean_iterations_converged": nn["mean_iterations_converged"],
        "mean_elapsed_ms": nn["mean_elapsed_ms"],
        "median_elapsed_ms": nn["median_elapsed_ms"],
        "rtf": nn["rtf"],
        "by_true_domain": newton_by_domain.get("neural_newton", {}),
        "standalone_newton": {
            key: newton["standalone_newton"][key]
            for key in (
                "f_div_1_percent",
                "f_div_2_percent",
                "mean_iterations_converged",
                "mean_elapsed_ms",
                "median_elapsed_ms",
                "rtf",
            )
        },
        "forward_seconds": newton["forward"]["seconds"],
    }

    train_args = checkpoint_data.get("train_args", {})
    return {
        "lambda_pinn": float(train_args.get("lambda_pinn", float("nan"))),
        "checkpoint": {
            "path": os.path.abspath(checkpoint),
            "epoch": int(checkpoint_data["epoch"]),
            "val_score": checkpoint_data.get("metrics", {}).get("val_score"),
            "train_args": {
                key: train_args.get(key)
                for key in (
                    "seed",
                    "epochs",
                    "physics_warmup",
                    "lambda_cls",
                    "no_physics",
                    "n_train",
                    "batch_size",
                    "lr",
                    "regen_every",
                )
            },
        },
        "regression": regression,
        "fugacity": fugacity,
        "newton": newton_summary,
        "final_physics_loss": checkpoint_data.get("metrics", {}).get("val_physics"),
    }


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def _setup_fonts() -> None:
    """Pick a font set that has both Cyrillic and full mathtext support.

    ``mathtext.fontset="dejavuserif"`` is the only matplotlib set whose math
    glyphs come from DejaVu Serif, which also carries the Cyrillic block.
    Using the same family for text and math keeps ``\\lambda_{\\mathrm{pinn}}``
    and the Russian labels consistent and avoids the glyph-substitution
    artefacts (``Арага``/``MAPER``) that appear when a font without Cyrillic
    coverage is mixed into the mathtext fallback chain.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Liberation Serif", "Times New Roman"],
            "mathtext.fontset": "dejavuserif",
            "mathtext.default": "it",
            "axes.unicode_minus": False,
            "font.size": 10.0,
            "axes.titlesize": 10.0,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.5,
            "figure.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def plot_ablation(summary: dict[str, Any], path: str) -> None:
    """Three-panel Russian figure: metrics against ``lambda_pinn``.

    (а) relative pressure error, (б) first-attempt divergence share,
    (в) fugacity residual (median and p90) -- the latter on its own panel
    because it lives on a different scale from the percentages.
    """
    _setup_fonts()
    import matplotlib.pyplot as plt

    runs = sorted(summary["runs"], key=lambda r: r["lambda_pinn"])
    labels = [
        "0" if r["lambda_pinn"] == 0.0 else f"$10^{{{int(round(math.log10(r['lambda_pinn'])))}}}$"
        for r in runs
    ]
    x = np.arange(len(runs))

    mape = [r["regression"]["overall"]["mape_P_percent"] for r in runs]
    mape_two = [r["regression"]["two_phase"]["mape_P_percent"] for r in runs]
    fdiv = [r["newton"]["f_div_1_percent"] for r in runs]
    fdiv_2p = [r["newton"]["f_div_1_two_phase_percent"] for r in runs]
    fdiv_1p = [r["newton"]["f_div_1_single_phase_percent"] for r in runs]
    fug_med = [r["fugacity"]["two_phase"]["median"] for r in runs]
    fug_p90 = [r["fugacity"]["two_phase"]["p90"] for r in runs]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0), constrained_layout=True)

    def style(ax: Any) -> None:
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel(r"вес штрафа $\lambda_{\mathrm{pinn}}$ (безразмерный)")
        ax.margins(x=0.08)
        ax.grid(True, alpha=0.3)

    ax = axes[0]
    ax.plot(x, mape, "o-", label="вся выборка", color="#1f4e79", lw=1.8, ms=5.5)
    ax.plot(x, mape_two, "s--", label="двухфазные точки", color="#c55a11", lw=1.8, ms=5.5)
    ax.set_ylabel(r"$\mathrm{MAPE}_P$, \%")
    ax.set_title("(а) Относительная ошибка давления")
    ax.legend(loc="upper left")
    style(ax)

    ax = axes[1]
    ax.plot(x, fdiv, "o-", label="вся выборка", color="#2e7d32", lw=1.8, ms=5.5)
    ax.plot(x, fdiv_2p, "s--", label="двухфазные точки", color="#c55a11", lw=1.8, ms=5.5)
    ax.plot(x, fdiv_1p, "^:", label="однофазные точки", color="#1f4e79", lw=1.6, ms=5.5)
    ax.set_ylabel(r"$f_{\mathrm{div}}^{1}$, \%")
    ax.set_title("(б) Расхождения Ньютона с 1-й попытки")
    ax.legend(loc="best")
    style(ax)

    ax = axes[2]
    ax.plot(x, fug_med, "o-", label="медиана", color="#7b1fa2", lw=1.8, ms=5.5)
    ax.plot(
        x,
        fug_p90,
        "s--",
        label="90-й перцентиль",
        color="#7b1fa2",
        lw=1.6,
        ms=5.5,
        alpha=0.85,
    )
    ax.set_ylabel(r"$\max_i\,|\ln f_i^{L}-\ln f_i^{V}|$")
    ax.set_title("(в) Невязка фугитивностей")
    # Explicit headroom: the p90 at lambda = 1e-3 (2.28) must not touch the frame.
    top = max(fug_p90)
    ax.set_ylim(bottom=min(-0.05, min(fug_med) - 0.05), top=1.20 * top)
    peak = int(np.argmax(fug_p90))
    ax.annotate(
        f"{fug_p90[peak]:.2f}",
        xy=(x[peak], fug_p90[peak]),
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#4a148c",
    )
    ax.legend(loc="center left")
    style(ax)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"[lambda] figure saved to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ablation of lambda_pinn")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG)
    parser.add_argument("--data", type=str, default=DEFAULT_DATA)
    parser.add_argument("--out", type=str, default=DEFAULT_OUT)
    parser.add_argument("--train", action="store_true", help="train missing runs")
    parser.add_argument("--runs", nargs="+", default=None, help="lambda values (default: the full grid)")
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--gen-workers", type=int, default=8)
    parser.add_argument("--newton-budget", type=float, default=300.0)
    parser.add_argument("--tol", type=float, default=1.0e-10)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--thesis-images", type=str, default=os.path.join(PROJECT_ROOT, "thesis", "images"))
    parser.add_argument("--skip-plot", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from dataset import GeneratedData

    lambdas = parse_lambdas(args.runs)
    os.makedirs(args.out, exist_ok=True)
    data = GeneratedData.load(args.data)
    print(
        f"[lambda] test set: {len(data)} points "
        f"(liquid {int((data.domain == 0).sum())}, "
        f"vapour {int((data.domain == 1).sum())}, "
        f"two-phase {int((data.domain == 2).sum())})"
    )

    runs: list[dict[str, Any]] = []
    for lam in lambdas:
        out_dir = os.path.join(args.out, "lambda_ablation", f"lambda_{tag_of(lam)}")
        ckpt = os.path.join(out_dir, "best.pt")
        if args.train and not os.path.exists(ckpt):
            train_run(lam, out_dir, args.config, args.gen_workers)
        if not os.path.exists(ckpt):
            print(f"[lambda] skip lambda={lam:g}: no checkpoint at {ckpt}")
            continue

        print(f"[lambda] evaluating lambda_pinn={lam:g}")
        started = time.perf_counter()
        entry = evaluate_run(
            ckpt,
            data,
            args.workers,
            args.newton_budget,
            args.tol,
            args.max_iter,
            args.timing_repeats,
            reuse_benchmark=(abs(lam - 1.0e-3) < 1.0e-12),
        )
        entry["elapsed_seconds"] = time.perf_counter() - started
        runs.append(entry)
        print(
            f"[lambda]   acc={entry['regression']['domain_accuracy_percent']:.2f}% "
            f"MAPE_P={entry['regression']['overall']['mape_P_percent']:.2f}% "
            f"MAE_P={entry['regression']['overall']['mae_P_bar']:.3f} bar "
            f"f_div^1={entry['newton']['f_div_1_percent']:.2f}% "
            f"fug_med={entry['fugacity']['two_phase']['median']:.3f}"
        )

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "description": (
            "Ablation of the physics-penalty weight lambda_pinn; all other "
            "hyper-parameters, the seed and the 5-epoch warm-up follow runs/config.json"
        ),
        "test_set": {
            "path": os.path.abspath(args.data),
            "n": int(len(data)),
            "liquid": int((data.domain == 0).sum()),
            "vapour": int((data.domain == 1).sum()),
            "two_phase": int((data.domain == 2).sum()),
        },
        "newton_budget_seconds": float(args.newton_budget),
        "tolerance": float(args.tol),
        "runs": runs,
    }
    out_path = os.path.join(args.out, "lambda_ablation.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"[lambda] summary saved to {out_path}")

    if not args.skip_plot and runs:
        figure = os.path.join(args.out, "plots", "lambda_ablation.png")
        plot_ablation(summary, figure)
        os.makedirs(args.thesis_images, exist_ok=True)
        shutil.copyfile(figure, os.path.join(args.thesis_images, "lambda_ablation.png"))
        print(f"[lambda] copied figure to {args.thesis_images}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
