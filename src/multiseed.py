"""Multi-seed statistics for the PINN-Neural-Newton inversion.

The main experiment in the thesis (``models/best.pt``) is a single run with
seed 0, 32768 training points and 150 epochs.  Retraining that protocol for
every seed costs about 90 minutes per run on the CPU, so this script uses a
*reduced but explicitly documented* protocol for the seed series:

    n_train = 32768, n_val = 4096, epochs = 35, no data regeneration,
    batch_size = 128, lr = 1e-3, lambda_pinn = 1e-3, warm-up = 5 epochs.

The training-set size is kept equal to the main run (a smaller sample
underfits badly), while the number of epochs and the periodic regeneration
are reduced.  The seed series is therefore *not* mixed with the main seed-0
number: it is reported separately as a variability study.  For every seed we compute

* domain accuracy and the MAE of P, T and beta on the full 2048-point test set;
* ``f_div^1`` / ``f_div^2``, the mean iteration count and the elapsed time of
  Neural-Newton on a fixed stratified 256-point subset
  (64 liquid + 64 vapour + 128 two-phase);
* the relative error of the recovered P and T after Newton refinement on the
  same subset (the tolerance is 1e-10 on the (rho, e) residual).

Outputs::

    runs/multiseed/seed_<s>/best.pt          checkpoints
    runs/multiseed/seed_<s>/history.json     training history
    runs/multiseed_summary.json              per-seed values + mean/std
    runs/multiseed_table.tex                 LaTeX table for the thesis

Usage::

    python src/multiseed.py --train            # train missing seeds
    python src/multiseed.py --evaluate         # evaluate existing seeds
    python src/multiseed.py --train --evaluate # both (default)
    python src/multiseed.py --seeds 0 1 2      # subset
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "runs", "config.json")
DEFAULT_DATA = os.path.join(PROJECT_ROOT, "data", "test_2048.npz")
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "runs")
SEEDS_DEFAULT = (0, 1, 2, 3, 4)

# Reduced protocol used *only* for the seed series.  The training set stays at
# the main-experiment size (32768) because a smaller sample underfits badly;
# the saving comes from fewer epochs and from *not* regenerating the data.
PROTOCOL = {
    "n_train": 32768,
    "n_val": 4096,
    "epochs": 35,
    "regen_every": 0,
    "batch_size": 128,
    "lr": 1.0e-3,
    "lambda_pinn": 1.0e-3,
    "physics_warmup": 5,
}

# Fixed stratified subset for the (expensive) Newton statistics.
SUBSET = {0: 64, 1: 64, 2: 128}
SUBSET_SEED = 20241209
NEWTON_TOL = 1.0e-10
NEWTON_MAX_ITER = 30


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_seed(seed: int, out_dir: str, config_path: str, gen_workers: int) -> str:
    """Train one network with the reduced multi-seed protocol."""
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
    dataset_config = DatasetConfig(**config["dataset_config"])
    model_kwargs = dict(config["model_kwargs"])
    model_kwargs["hidden_dims"] = tuple(model_kwargs["hidden_dims"])

    args = argparse.Namespace(**dict(config["train_args"]))
    for key, value in PROTOCOL.items():
        setattr(args, key, value)
    args.seed = int(seed)
    args.plot_every = 0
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
                "model_kwargs": {
                    **model_kwargs,
                    "hidden_dims": list(model_kwargs["hidden_dims"]),
                },
                "protocol_note": (
                    "Reduced multi-seed protocol; not the main 32768/150 seed-0 run"
                ),
            },
            handle,
            indent=2,
        )

    print(f"[multiseed] ==== seed {seed}: training in {out_dir} ====")
    history, best_val, best_epoch, total_time, _exit_code = train_model(
        model,
        criterion,
        model_kwargs,
        dataset_config,
        args,
        device,
        gen_workers,
        os.path.join(out_dir, "history.json"),
        os.path.join(out_dir, "training_curves.png"),
    )
    with open(os.path.join(out_dir, "seed_meta.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "seed": int(seed),
                "best_val_score": float(best_val),
                "best_epoch": int(best_epoch),
                "total_seconds": float(total_time),
                "protocol": dict(PROTOCOL),
            },
            handle,
            indent=2,
        )
    print(
        f"[multiseed] seed {seed}: {total_time:.0f} s, best epoch {best_epoch}, "
        f"val score {best_val:.6f}"
    )
    return os.path.join(out_dir, "best.pt")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def boundary_mask(beta: np.ndarray) -> np.ndarray:
    return ((beta > 0.0) & (beta < 0.15)) | ((beta > 0.85) & (beta < 1.0))


def _mae(values: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(values - target))) if values.size else math.nan


def stratified_indices(data: Any) -> np.ndarray:
    """Deterministic stratified subset: 64 liquid, 64 vapour, 128 two-phase."""
    rng = np.random.default_rng(SUBSET_SEED)
    chosen: list[np.ndarray] = []
    for domain, count in SUBSET.items():
        pool = np.where(data.domain == domain)[0]
        if len(pool) < count:
            count = len(pool)
        chosen.append(rng.choice(pool, size=count, replace=False))
    return np.sort(np.concatenate(chosen))


def _relative(values: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.abs(values - target) / np.maximum(np.abs(target), 1.0e-300)


def summarize_refinement(
    runs: list[dict[str, Any]],
    true_P: np.ndarray,
    true_T: np.ndarray,
    true_domain: np.ndarray,
) -> dict[str, Any]:
    """Convergence, iteration, time and post-Newton relative-error statistics.

    ``runs`` are the dictionaries returned by ``benchmark.neural_newton_task``
    (or ``standalone_newton_task``, which has no P/T fields).  Timing uses the
    median over converged points, which is robust to the few points that burn
    the whole per-point budget.
    """
    first = np.array([bool(r["converged_first"]) for r in runs])
    final = np.array(
        [bool(r.get("converged_final", r.get("converged", False))) for r in runs]
    )
    iterations = np.array(
        [int(r.get("iterations_final", r.get("iterations", 0))) for r in runs],
        dtype=float,
    )
    elapsed = np.array([float(r["elapsed"]) for r in runs], dtype=float)

    converged_time = elapsed[final] if final.any() else np.array([math.nan])
    out: dict[str, Any] = {
        "n": int(len(runs)),
        "f_div_1_percent": 100.0 * float(np.mean(~first)),
        "f_div_2_percent": 100.0 * float(np.mean(~final)),
        "converged_first": int(first.sum()),
        "converged_final": int(final.sum()),
        "mean_iterations_converged": (
            float(np.mean(iterations[final])) if final.any() else None
        ),
        "mean_iterations_first": (
            float(np.mean(iterations[first])) if first.any() else None
        ),
        "median_elapsed_ms_converged": 1000.0 * float(np.nanmedian(converged_time)),
        "mean_elapsed_ms_converged": 1000.0 * float(np.nanmean(converged_time)),
    }

    # Post-Newton relative error of the recovered state (only where Newton
    # actually produced a valid solution).
    usable = np.zeros(len(runs), dtype=bool)
    for i, r in enumerate(runs):
        usable[i] = bool(final[i]) and math.isfinite(float(r.get("P", math.nan)))
    if usable.any():
        P = np.array([float(r["P"]) for r in runs])[usable]
        T = np.array([float(r["T"]) for r in runs])[usable]
        relP = 100.0 * _relative(P, true_P[usable])
        relT = 100.0 * _relative(T, true_T[usable])
        out["post_newton"] = {
            "n": int(usable.sum()),
            "rel_P_percent": _distribution(relP),
            "rel_T_percent": _distribution(relT),
            "share_rel_P_below_0.01_percent": 100.0
            * float(np.mean(relP < 0.01)),
            "share_rel_T_below_0.01_percent": 100.0
            * float(np.mean(relT < 0.01)),
            "share_rel_P_below_0.1_percent": 100.0 * float(np.mean(relP < 0.1)),
            "share_rel_T_below_0.1_percent": 100.0 * float(np.mean(relT < 0.1)),
        }
    return out


def _distribution(values: np.ndarray) -> dict[str, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0}
    return {
        "n": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def evaluate_seed(
    checkpoint: str,
    data: Any,
    indices: np.ndarray,
    workers: int,
    newton_budget: float,
    tol: float,
    max_iter: int,
) -> dict[str, Any]:
    """Regression on the full test set + Newton statistics on the subset."""
    from benchmark import (
        neural_newton_task,
        predict_batches,
        standalone_newton_task,
    )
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
    two_phase = data.domain == 2
    near = boundary_mask(data.beta) & two_phase
    everything = np.ones(len(data), dtype=bool)

    def block(mask: np.ndarray) -> dict[str, Any]:
        if not mask.any():
            return {"n": 0}
        return {
            "n": int(mask.sum()),
            "domain_accuracy_percent": 100.0 * float(np.mean(correct[mask])),
            "mae_P_bar": _mae(pred["P"][mask], data.P[mask]) / 1.0e5,
            "mae_T_K": _mae(pred["T"][mask], data.T[mask]),
            "mae_beta": _mae(pred["beta"][mask], data.beta[mask]),
            "mape_P_percent": float(
                100.0
                * np.mean(np.abs(pred["P"][mask] - data.P[mask]) / data.P[mask])
            ),
        }

    regression = {
        "overall": block(everything),
        "liquid": block(data.domain == 0),
        "vapour": block(data.domain == 1),
        "two_phase": block(two_phase),
        "near_boundary": block(near),
    }

    sub = {
        "P": data.P[indices],
        "T": data.T[indices],
        "beta": data.beta[indices],
        "domain": data.domain[indices],
    }
    P0 = math.sqrt(float(data.config.P_min) * float(data.config.P_max))
    T0 = 0.5 * (float(data.config.T_min) + float(data.config.T_max))
    sn_tasks = [
        (
            float(data.rho[i]),
            float(data.e[i]),
            float(data.z1[i]),
            int(data.domain[i]),
            P0,
            T0,
            tol,
            max_iter,
            newton_budget,
        )
        for i in indices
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
        for i in indices
    ]

    pool = mp.get_context("spawn").Pool(workers) if workers > 1 else None
    try:
        if pool is None:
            sn_runs = [standalone_newton_task(t) for t in sn_tasks]
            nn_runs = [neural_newton_task(t) for t in nn_tasks]
        else:
            sn_runs = pool.map(standalone_newton_task, sn_tasks, chunksize=1)
            nn_runs = pool.map(neural_newton_task, nn_tasks, chunksize=1)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    return {
        "seed": int(checkpoint_data.get("train_args", {}).get("seed", -1)),
        "checkpoint": os.path.abspath(checkpoint),
        "train_args": {
            key: checkpoint_data.get("train_args", {}).get(key)
            for key in (
                "seed",
                "n_train",
                "n_val",
                "epochs",
                "batch_size",
                "lr",
                "regen_every",
                "lambda_pinn",
                "physics_warmup",
            )
        },
        "best_epoch": int(checkpoint_data.get("epoch", -1)),
        "regression": regression,
        "subset": {
            "n": int(len(indices)),
            "indices": indices.tolist(),
            "liquid": int(np.sum(sub["domain"] == 0)),
            "vapour": int(np.sum(sub["domain"] == 1)),
            "two_phase": int(np.sum(sub["domain"] == 2)),
        },
        "neural_newton": summarize_refinement(
            nn_runs, sub["P"], sub["T"], sub["domain"]
        ),
        "standalone_newton": summarize_refinement(
            sn_runs, sub["P"], sub["T"], sub["domain"]
        ),
    }


# ---------------------------------------------------------------------------
# Aggregation and LaTeX
# ---------------------------------------------------------------------------


def _metric(run: dict[str, Any], path: tuple[str, ...]) -> float:
    value: Any = run
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return math.nan
        value = value[key]
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


METRIC_PATHS: list[tuple[str, tuple[str, ...], str]] = [
    ("Точность доменов, \\%", ("regression", "overall", "domain_accuracy_percent"), "{:.2f}"),
    ("MAE $P$, бар", ("regression", "overall", "mae_P_bar"), "{:.3f}"),
    ("MAE $T$, К", ("regression", "overall", "mae_T_K"), "{:.3f}"),
    ("MAE $\\beta$ (все точки)", ("regression", "overall", "mae_beta"), "{:.4f}"),
    ("MAE $\\beta$ (двухфазные)", ("regression", "two_phase", "mae_beta"), "{:.4f}"),
    ("$\\mathrm{MAPE}_P$, \\%", ("regression", "overall", "mape_P_percent"), "{:.2f}"),
    ("$f_{\\mathrm{div}}^1$, \\%", ("neural_newton", "f_div_1_percent"), "{:.2f}"),
    ("$f_{\\mathrm{div}}^2$, \\%", ("neural_newton", "f_div_2_percent"), "{:.2f}"),
    ("Итераций (сошлось)", ("neural_newton", "mean_iterations_converged"), "{:.2f}"),
    ("$\\delta P$ после Ньютона, \\% (медиана)",
     ("neural_newton", "post_newton", "rel_P_percent", "median"), "{:.2e}"),
    ("$\\delta T$ после Ньютона, \\% (медиана)",
     ("neural_newton", "post_newton", "rel_T_percent", "median"), "{:.2e}"),
    ("$\\delta P$ после Ньютона, \\% (p95)",
     ("neural_newton", "post_newton", "rel_P_percent", "p95"), "{:.2e}"),
    ("$\\delta T$ после Ньютона, \\% (p95)",
     ("neural_newton", "post_newton", "rel_T_percent", "p95"), "{:.2e}"),
]


def _seed_word(count: int) -> str:
    if count % 10 == 1 and count % 100 != 11:
        return "сид"
    if 2 <= count % 10 <= 4 and not 12 <= count % 100 <= 14:
        return "сида"
    return "сидов"


def _tex_number(text: str) -> str:
    r"""Convert ``1.23e-05`` into ``1.23\cdot10^{-5}`` for math mode."""
    if "e" not in text:
        return text
    mantissa, exponent = text.split("e")
    return f"{mantissa}\\cdot10^{{{int(exponent)}}}"


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, path, fmt in METRIC_PATHS:
        values = np.array([_metric(r, path) for r in runs], dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            out[label] = {
                "mean": math.nan,
                "std": math.nan,
                "min": math.nan,
                "max": math.nan,
                "format": fmt,
            }
            continue
        out[label] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "format": fmt,
        }
    return out


def latex_table(summary: dict[str, Any]) -> str:
    seeds = summary["seeds"]
    protocol = summary["protocol"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Разброс по сидам для сокращённого протокола "
        r"($n_{\mathrm{train}}="
        + str(protocol["n_train"])
        + r"$, $"
        + str(protocol["epochs"])
        + r"$ эпох без регенерации, $\lambda_{\mathrm{pinn}}=10^{-3}$; "
        + str(len(seeds))
        + r" "
        + _seed_word(len(seeds))
        + r"). Метрики Ньютона и $\delta P$, $\delta T$ посчитаны "
        r"на фиксированной подвыборке "
        + str(summary["subset"]["n"])
        + r" точек ("
        + str(summary["subset"]["liquid"])
        + r" жидких, "
        + str(summary["subset"]["vapour"])
        + r" паровых, "
        + str(summary["subset"]["two_phase"])
        + r" двухфазных).}",
        r"\label{tab:multiseed}",
        r"\small",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Метрика & Среднее $\pm$ СКО & Мин.--макс. \\",
        r"\midrule",
    ]
    for label, path, fmt in METRIC_PATHS:
        stats = summary["aggregate"][label]
        mean = _tex_number(fmt.format(stats["mean"]))
        std = _tex_number(fmt.format(stats["std"]))
        lo = _tex_number(fmt.format(stats["min"]))
        hi = _tex_number(fmt.format(stats["max"]))
        lines.append(f"{label} & ${mean} \\pm {std}$ & ${lo}$--${hi}$ \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\parbox{\textwidth}{\footnotesize "
        r"$\delta P$ и $\delta T$~--- относительная погрешность "
        r"восстановленных после Ньютона давления и температуры на "
        r"сошедшихся точках (допуск $10^{-10}$ по невязке $(\rho,e)$). "
        r"Стандартное отклонение~--- выборочное ($n-1$). "
        r"Сокращённый протокол не совпадает с основным прогоном "
        r"(32768 точек, 150 эпох, сид~0) и приводится отдельно.}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-seed variability study")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS_DEFAULT))
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--gen-workers", type=int, default=8)
    parser.add_argument("--newton-budget", type=float, default=300.0)
    parser.add_argument("--tol", type=float, default=NEWTON_TOL)
    parser.add_argument("--max-iter", type=int, default=NEWTON_MAX_ITER)
    parser.add_argument("--train", action="store_true", help="train missing seeds")
    parser.add_argument("--evaluate", action="store_true", help="evaluate trained seeds")
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="rebuild the summary/table from existing evaluation.json files",
    )
    args = parser.parse_args(argv)
    if not args.train and not args.evaluate and not args.summarize_only:
        args.train = args.evaluate = True

    from dataset import GeneratedData

    data = GeneratedData.load(args.data)
    indices = stratified_indices(data)
    print(
        f"[multiseed] test set {len(data)} points; Newton subset {len(indices)} "
        f"(liquid {int(np.sum(data.domain[indices] == 0))}, "
        f"vapour {int(np.sum(data.domain[indices] == 1))}, "
        f"two-phase {int(np.sum(data.domain[indices] == 2))})"
    )

    runs: list[dict[str, Any]] = []
    if args.summarize_only:
        for seed in args.seeds:
            path = os.path.join(args.out, "multiseed", f"seed_{seed}", "evaluation.json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as handle:
                    runs.append(json.load(handle))
                print(f"[multiseed] seed {seed}: loaded {path}")
            else:
                print(f"[multiseed] seed {seed}: no evaluation.json, skipped")
    else:
        for seed in args.seeds:
            out_dir = os.path.join(args.out, "multiseed", f"seed_{seed}")
            checkpoint = os.path.join(out_dir, "best.pt")
            if args.train and not os.path.exists(checkpoint):
                train_seed(seed, out_dir, args.config, args.gen_workers)
            if args.evaluate:
                if not os.path.exists(checkpoint):
                    print(f"[multiseed] seed {seed}: no checkpoint, skipped")
                    continue
                print(f"[multiseed] seed {seed}: evaluating")
                started = time.perf_counter()
                entry = evaluate_seed(
                    checkpoint,
                    data,
                    indices,
                    args.workers,
                    args.newton_budget,
                    args.tol,
                    args.max_iter,
                )
                entry["elapsed_seconds"] = time.perf_counter() - started
                with open(
                    os.path.join(out_dir, "evaluation.json"), "w", encoding="utf-8"
                ) as handle:
                    json.dump(entry, handle, indent=2)
                runs.append(entry)
                reg = entry["regression"]["overall"]
                nn = entry["neural_newton"]
                print(
                    f"[multiseed]   seed {seed}: acc={reg['domain_accuracy_percent']:.2f}% "
                    f"MAE_P={reg['mae_P_bar']:.3f} bar MAE_T={reg['mae_T_K']:.3f} K "
                    f"f_div^1={nn['f_div_1_percent']:.2f}% "
                    f"iters={nn['mean_iterations_converged']:.2f}"
                )

    if not runs:
        print("[multiseed] nothing evaluated")
        return 0

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "description": (
            "Multi-seed variability study; reduced protocol, separate from the "
            "main 32768-point / 150-epoch seed-0 experiment"
        ),
        "protocol": dict(PROTOCOL),
        "fine_tuning_note": (
            "Architecture, optimiser (Adam), batch size, learning rate, "
            "classification weight, training-set size and the 5-epoch physics "
            "warm-up follow runs/config.json; the reduced protocol differs in the "
            "number of epochs (35 instead of 150), the validation size (4096) and "
            "the absence of periodic data regeneration."
        ),
        "test_set": {
            "path": os.path.abspath(args.data),
            "n": int(len(data)),
            "liquid": int(np.sum(data.domain == 0)),
            "vapour": int(np.sum(data.domain == 1)),
            "two_phase": int(np.sum(data.domain == 2)),
        },
        "subset": {
            "n": int(len(indices)),
            "liquid": int(np.sum(data.domain[indices] == 0)),
            "vapour": int(np.sum(data.domain[indices] == 1)),
            "two_phase": int(np.sum(data.domain[indices] == 2)),
        },
        "newton_budget_seconds": float(args.newton_budget),
        "tolerance": float(args.tol),
        "max_iter": int(args.max_iter),
        "seeds": [int(r["seed"]) for r in runs],
        "runs": runs,
        "aggregate": aggregate(runs),
    }
    out_path = os.path.join(args.out, "multiseed_summary.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    table_path = os.path.join(args.out, "multiseed_table.tex")
    with open(table_path, "w", encoding="utf-8") as handle:
        handle.write(latex_table(summary))
    print(f"[multiseed] summary saved to {out_path}")
    print(f"[multiseed] table saved to {table_path}")

    print("\n[multiseed] ===== aggregate (mean +/- std) =====")
    for label, path, fmt in METRIC_PATHS:
        stats = summary["aggregate"][label]
        print(
            f"  {label:42s} {fmt.format(stats['mean'])} +/- "
            f"{fmt.format(stats['std'])}"
        )
    print("[multiseed] =================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
