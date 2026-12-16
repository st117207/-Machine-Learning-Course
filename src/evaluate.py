"""Evaluate the trained hybrid PINN and run the Neural-Newton refinement.

The script

1. rebuilds the model from ``models/best.pt``;
2. generates (or loads) an independent hold-out set of ``--n-test`` points;
3. computes domain-classification accuracy and MAE for ``P``, ``T``, ``beta``;
4. refines every point with Newton's method starting from the network
   prediction and reports the fraction of converged points
   (relative residual ``< --tol``);
5. saves the metrics to ``runs/evaluation_report.json`` and a three-panel
   training plot (MSE, cross-entropy, total loss) to
   ``runs/full_training_curves.png``.

Example::

    python src/evaluate.py --newton-workers 10
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np

try:  # package import
    from .neural_newton import refine_batch
except ImportError:  # script import
    from neural_newton import refine_batch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOMAIN_NAMES = {0: "liquid", 1: "vapour", 2: "two-phase"}


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------


def plot_training_curves(
    history_path: str,
    output_path: str,
    title: str = "Hybrid PINN training",
) -> None:
    """Plot regression MSE, domain cross-entropy and total loss."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(history_path, "r", encoding="utf-8") as handle:
        history = json.load(handle)

    epochs = np.arange(1, len(history["train_loss"]) + 1)
    panels = (
        ("mse", "Regression MSE"),
        ("ce", "Domain cross-entropy"),
        ("loss", "Total loss"),
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.5), dpi=130)
    for axis, (key, label) in zip(axes, panels):
        train = history[f"train_{key}"]
        val = history[f"val_{key}"]
        axis.plot(epochs, train, label="train", linewidth=1.8)
        axis.plot(epochs, val, label="validation", linewidth=1.8)
        axis.set_xlabel("epoch")
        axis.set_ylabel(label + " (log scale)")
        axis.set_yscale("log")
        axis.set_title(label)
        axis.grid(True, alpha=0.3)
        axis.legend()

    fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[evaluate] training curves saved to {output_path}")


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def _mean_absolute_error(values: np.ndarray, target: np.ndarray) -> float:
    if values.size == 0:
        return math.nan
    return float(np.mean(np.abs(values - target)))


def _convergence_stats(converged: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "converged": 0, "convergence_percent": None}
    successes = int(converged[mask].sum())
    return {
        "n": n,
        "converged": successes,
        "convergence_percent": 100.0 * successes / n,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the hybrid PINN and run Neural-Newton refinement"
    )
    parser.add_argument("--checkpoint", type=str, default=os.path.join(PROJECT_ROOT, "models", "best.pt"))
    parser.add_argument("--history", type=str, default=os.path.join(PROJECT_ROOT, "runs", "history.json"))
    parser.add_argument("--curves", type=str, default=os.path.join(PROJECT_ROOT, "runs", "full_training_curves.png"))
    parser.add_argument("--report", type=str, default=os.path.join(PROJECT_ROOT, "runs", "evaluation_report.json"))
    parser.add_argument("--test-data", type=str, default=os.path.join(PROJECT_ROOT, "data", "test_2048.npz"))
    parser.add_argument("--n-test", type=int, default=2048)
    parser.add_argument("--test-seed", type=int, default=271_828)
    parser.add_argument("--gen-workers", type=int, default=8)
    parser.add_argument("--newton-workers", type=int, default=10)
    parser.add_argument("--tol", type=float, default=1.0e-10)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument(
        "--newton-budget",
        type=float,
        default=300.0,
        help="CPU-time emergency fuse per Newton refinement (seconds); "
             "must never bind, the deterministic flash-call limit is binding",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--max-points",
        type=int,
        default=0,
        help="use only this many test points (0 = all); for smoke tests",
    )
    parser.add_argument("--regenerate-test", action="store_true")
    parser.add_argument("--skip-newton", action="store_true")
    parser.add_argument("--skip-plot", action="store_true")
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Heavy imports stay inside main(): on Windows, spawned Newton workers
    # re-import this module and must not pay the torch/matplotlib cost.
    import torch

    try:
        from .dataset import (
            DatasetConfig,
            GeneratedData,
            generate_dataset_parallel,
        )
        from .train import load_checkpoint
    except ImportError:
        from dataset import (
            DatasetConfig,
            GeneratedData,
            generate_dataset_parallel,
        )
        from train import load_checkpoint

    time_start = time.perf_counter()

    if not args.skip_plot:
        plot_training_curves(
            args.history,
            args.curves,
            title=(
                "Hybrid PINN EOS inversion - full training "
                f"({args.n_test}-point held-out evaluation)"
            ),
        )

    model, normalizer, checkpoint = load_checkpoint(
        args.checkpoint, device=args.device
    )
    print(
        f"[evaluate] loaded {args.checkpoint} "
        f"(epoch {checkpoint['epoch']}, "
        f"val score {checkpoint.get('metrics', {}).get('val_score', float('nan')):.6f})"
    )

    # --- independent test set ---------------------------------------------
    data: GeneratedData | None = None
    if os.path.exists(args.test_data) and not args.regenerate_test:
        data = GeneratedData.load(args.test_data)
        if len(data) != args.n_test:
            print(
                f"[evaluate] cached test set has {len(data)} points, "
                f"expected {args.n_test}; regenerating"
            )
            data = None

    if data is None:
        config = DatasetConfig(seed=args.test_seed)
        data = generate_dataset_parallel(
            args.n_test, config=config, workers=args.gen_workers, verbose=True
        )
        os.makedirs(os.path.dirname(args.test_data) or ".", exist_ok=True)
        data.save(args.test_data)
        print(f"[evaluate] independent test set saved to {args.test_data}")

    if args.max_points > 0 and args.max_points < len(data):
        rng = np.random.default_rng(args.test_seed + 1)
        subset = rng.choice(len(data), size=args.max_points, replace=False)
        data = GeneratedData(
            rho=data.rho[subset],
            e=data.e[subset],
            z1=data.z1[subset],
            P=data.P[subset],
            T=data.T[subset],
            beta=data.beta[subset],
            domain=data.domain[subset],
            x1=data.x1[subset],
            y1=data.y1[subset],
            normalizer=data.normalizer,
            config=data.config,
        )

    n = len(data)
    print(
        f"[evaluate] test set: {n} points, "
        f"two-phase {int(np.sum(data.domain == 2))}, "
        f"liquid {int(np.sum(data.domain == 0))}, "
        f"vapour {int(np.sum(data.domain == 1))}"
    )

    # --- network predictions ----------------------------------------------
    inputs = normalizer.transform_inputs(data.rho, data.e, data.z1)
    with torch.no_grad():
        params, logits = model(torch.as_tensor(inputs, dtype=torch.float32))
        params_np = params.cpu().numpy()
        predicted_domain = logits.argmax(dim=1).cpu().numpy()

    P_pred, T_pred, beta_pred = normalizer.inverse_targets(params_np)

    # --- classification and regression metrics ----------------------------
    correct = predicted_domain == data.domain
    accuracy = float(np.mean(correct)) if n else math.nan

    confusion = np.zeros((3, 3), dtype=int)
    for true, pred in zip(data.domain, predicted_domain):
        confusion[int(true), int(pred)] += 1

    mae_P = _mean_absolute_error(P_pred, data.P)
    mae_T = _mean_absolute_error(T_pred, data.T)
    mae_beta = _mean_absolute_error(beta_pred, data.beta)

    per_domain: dict[str, Any] = {}
    for domain, name in DOMAIN_NAMES.items():
        mask = data.domain == domain
        if not bool(mask.any()):
            continue
        per_domain[name] = {
            "n": int(mask.sum()),
            "domain_accuracy_percent": 100.0 * float(np.mean(correct[mask])),
            "mae_P_Pa": _mean_absolute_error(P_pred[mask], data.P[mask]),
            "mae_P_bar": _mean_absolute_error(P_pred[mask], data.P[mask]) / 1.0e5,
            "mae_T_K": _mean_absolute_error(T_pred[mask], data.T[mask]),
            "mae_beta": _mean_absolute_error(beta_pred[mask], data.beta[mask]),
        }

    # --- Neural-Newton refinement -----------------------------------------
    newton_report: dict[str, Any] = {"skipped": True}
    if not args.skip_newton:
        tasks = [
            (
                float(data.rho[i]),
                float(data.e[i]),
                float(data.z1[i]),
                float(P_pred[i]),
                float(T_pred[i]),
                float(beta_pred[i]),
                int(predicted_domain[i]),
                float(args.tol),
                int(args.max_iter),
                float(args.newton_budget),
            )
            for i in range(n)
        ]
        print(
            f"[evaluate] starting Newton refinement: {n} points, "
            f"{args.newton_workers} workers, tol={args.tol:g}, "
            f"budget={args.newton_budget:g}s/point"
        )
        newton_start = time.perf_counter()
        results = refine_batch(
            tasks, workers=args.newton_workers, verbose=True
        )
        newton_elapsed = time.perf_counter() - newton_start

        converged = np.array([r["converged"] for r in results], dtype=bool)
        iterations = np.array([r["iterations"] for r in results], dtype=int)
        safeguard = np.array(
            [bool(r.get("safeguard", False)) for r in results], dtype=bool
        )
        first_attempt = converged & ~safeguard

        by_true_domain = {
            DOMAIN_NAMES[domain]: _convergence_stats(
                converged, data.domain == domain
            )
            for domain in DOMAIN_NAMES
        }
        by_predicted_domain = {
            DOMAIN_NAMES[domain]: _convergence_stats(
                converged, predicted_domain == domain
            )
            for domain in DOMAIN_NAMES
        }

        failure_reasons: dict[str, int] = {}
        for result in results:
            if result["converged"]:
                continue
            if result["error"]:
                reason = str(result["error"]).split(":", 1)[0]
            else:
                reason = "residual>=tol"
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1

        converged_count = int(converged.sum())
        newton_report = {
            "skipped": False,
            "tolerance": float(args.tol),
            "max_iterations": int(args.max_iter),
            "method": (
                "damped Newton; two-phase points in (P, beta) with a "
                "(P, T) retry and re-seeding when needed"
            ),
            "total": int(n),
            "converged": converged_count,
            "convergence_percent": 100.0 * converged_count / n if n else None,
            "time_budget_seconds": float(args.newton_budget),
            "converged_first_attempt": int(first_attempt.sum()),
            "converged_first_attempt_percent": (
                100.0 * float(first_attempt.mean()) if n else None
            ),
            "converged_with_safeguard": int((converged & safeguard).sum()),
            "fallback_usage": {
                **{
                    str(tag): int(sum(1 for r in results if r["fallback"] == tag))
                    for tag in ("pt", "reseed", "two-phase")
                },
                "none": int(sum(1 for r in results if r.get("fallback") is None)),
            },
            "by_true_domain": by_true_domain,
            "by_predicted_domain": by_predicted_domain,
            "failure_reasons": failure_reasons,
            "mean_iterations_all": float(iterations.mean()),
            "mean_iterations_converged": (
                float(iterations[converged].mean()) if converged.any() else None
            ),
            "max_iterations_used": int(iterations.max()),
            "elapsed_seconds": float(newton_elapsed),
            "results": results,
        }

    # --- report ------------------------------------------------------------
    with open(args.history, "r", encoding="utf-8") as handle:
        history = json.load(handle)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "checkpoint": {
            "path": os.path.abspath(args.checkpoint),
            "epoch": int(checkpoint["epoch"]),
            "metrics": checkpoint.get("metrics", {}),
        },
        "test_set": {
            "path": os.path.abspath(args.test_data),
            "n": int(n),
            "seed": int(args.test_seed),
            "two_phase_fraction": float(np.mean(data.domain == 2)),
        },
        "domain_classification": {
            "n_total": int(n),
            "n_correct": int(correct.sum()),
            "accuracy_percent": 100.0 * accuracy if n else None,
            "labels": ["liquid", "vapour", "two-phase"],
            "confusion_matrix": confusion.tolist(),
        },
        "regression_mae": {
            "P_Pa": mae_P,
            "P_bar": mae_P / 1.0e5,
            "T_K": mae_T,
            "beta": mae_beta,
        },
        "per_true_domain": per_domain,
        "newton_refinement": newton_report,
        "training": {
            "epochs": len(history["train_loss"]),
            "final_train_loss": history["train_loss"][-1],
            "final_val_loss": history["val_loss"][-1],
            "final_train_mse": history["train_mse"][-1],
            "final_val_mse": history["val_mse"][-1],
            "final_train_ce": history["train_ce"][-1],
            "final_val_ce": history["val_ce"][-1],
            "final_train_physics": history["train_physics"][-1],
            "final_val_physics": history["val_physics"][-1],
            "final_val_domain_acc": history["val_domain_acc"][-1],
        },
        "total_elapsed_seconds": float(time.perf_counter() - time_start),
    }

    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    # --- console summary ---------------------------------------------------
    print("=" * 68)
    print("Hybrid PINN - evaluation on an independent test set")
    print("=" * 68)
    print(f"checkpoint : {args.checkpoint} (epoch {checkpoint['epoch']})")
    print(f"test set   : {n} points, two-phase fraction {np.mean(data.domain == 2):.3f}")
    print(
        f"domain acc : {100.0 * accuracy:.2f}% "
        f"({int(correct.sum())}/{n})"
    )
    print("confusion matrix (rows=true L,V,2p):")
    print(confusion)
    print(
        f"MAE        : P = {mae_P / 1.0e5:.4f} bar ({mae_P:.4e} Pa), "
        f"T = {mae_T:.3f} K, beta = {mae_beta:.5f}"
    )
    if not args.skip_newton:
        print(
            f"Newton     : {newton_report['converged']}/{n} converged "
            f"({newton_report['convergence_percent']:.2f}%), "
            f"tol={args.tol:g}, "
            f"mean iterations {newton_report['mean_iterations_converged']:.2f}"
        )
        print(
            f"  first try: {newton_report['converged_first_attempt']}/{n} "
            f"({newton_report['converged_first_attempt_percent']:.2f}%), "
            f"safeguard recovered {newton_report['converged_with_safeguard']} points"
        )
        for name in ("liquid", "vapour", "two-phase"):
            stats = newton_report["by_true_domain"][name]
            if stats["n"]:
                print(
                    f"  {name:9s}: {stats['converged']}/{stats['n']} "
                    f"({stats['convergence_percent']:.2f}%)"
                )
    print(f"report     : {args.report}")
    print(f"curves     : {args.curves}")
    print(f"elapsed    : {report['total_elapsed_seconds']:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
