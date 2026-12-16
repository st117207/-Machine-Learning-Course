"""Relative accuracy of P and T after Newton refinement on the full test set.

The reverse problem is solved in ``(rho, e, z)``: the stopping criterion of the
Neural-Newton solver is a relative residual below ``1e-10`` on that pair.  The
thesis requirements (section 1.4) are stated for the recovered pressure and
temperature, so this script measures the relative error of the *recovered*
``P`` and ``T`` with respect to the thermodynamically exact test states.

It runs the main checkpoint (``models/best.pt``) on all 2048 test points with
the same solver, tolerance and budget as the benchmark, and writes

    runs/post_newton_error.json   -- distributions and per-domain summary
    runs/post_newton_table.tex    -- compact LaTeX table

Usage::

    python src/post_newton_error.py
    python src/post_newton_error.py --max-points 512   # quick check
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

DEFAULT_DATA = os.path.join(PROJECT_ROOT, "data", "test_2048.npz")
DEFAULT_MODEL = os.path.join(PROJECT_ROOT, "models", "best.pt")
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "runs")


def _tex(value: float, digits: int = 1) -> str:
    text = f"{value:.{digits}e}"
    mantissa, exponent = text.split("e")
    return f"${mantissa}\\cdot10^{{{int(exponent)}}}$"


def latex_table(summary: dict[str, Any]) -> str:
    dist = summary["overall"]["post_newton"]
    a = dist["rel_P_percent"]
    b = dist["rel_T_percent"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Относительная погрешность восстановления $P$ и $T$ после "
        r"уточнения Ньютоном (полная тестовая выборка, "
        + str(summary["n"])
        + r" точек; допуск $10^{-10}$ по невязке $(\rho,e)$).}",
        r"\label{tab:post-newton-error}",
        r"\small",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Величина & Медиана & Среднее & 95-й перцентиль & Максимум \\",
        r"\midrule",
        r"$\delta P$, \% & "
        + _tex(a["median"])
        + r" & "
        + _tex(a["mean"])
        + r" & "
        + _tex(a["p95"])
        + r" & "
        + _tex(a["max"])
        + r" \\",
        r"$\delta T$, \% & "
        + _tex(b["median"])
        + r" & "
        + _tex(b["mean"])
        + r" & "
        + _tex(b["p95"])
        + r" & "
        + _tex(b["max"])
        + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\parbox{\textwidth}{\footnotesize $\delta P=|P_{\mathrm{out}}-P|/P$, "
        r"$\delta T=|T_{\mathrm{out}}-T|/T$ на точках, где Ньютон сошёлся "
        r"(все сошедшиеся точки дают невязку $(\rho,e)$ ниже $10^{-10}$).}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Post-Newton relative error")
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--newton-budget", type=float, default=300.0)
    parser.add_argument("--tol", type=float, default=1.0e-10)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--max-points", type=int, default=0, help="0 = all points")
    args = parser.parse_args(argv)

    from benchmark import neural_newton_task, predict_batches
    from dataset import GeneratedData
    from train import load_checkpoint

    from multiseed import boundary_mask, summarize_refinement

    data = GeneratedData.load(args.data)
    indices = np.arange(len(data))
    if args.max_points and args.max_points < len(data):
        rng = np.random.default_rng(7)
        indices = np.sort(rng.choice(len(data), size=args.max_points, replace=False))

    model, normalizer, checkpoint = load_checkpoint(args.model, device="cpu")
    entry = {
        "path": args.model,
        "model": model,
        "normalizer": normalizer,
        "checkpoint": checkpoint,
    }
    pred = predict_batches(entry, data)
    raw_P = np.abs(pred["P"][indices] - data.P[indices]) / data.P[indices]
    raw_T = np.abs(pred["T"][indices] - data.T[indices]) / data.T[indices]

    tasks = [
        (
            float(data.rho[i]),
            float(data.e[i]),
            float(data.z1[i]),
            int(data.domain[i]),
            float(pred["P"][i]),
            float(pred["T"][i]),
            float(pred["beta"][i]),
            int(pred["domain"][i]),
            args.tol,
            args.max_iter,
            args.newton_budget,
        )
        for i in indices
    ]

    print(f"[post-newton] refining {len(tasks)} points with {args.workers} workers")
    started = time.perf_counter()
    pool = mp.get_context("spawn").Pool(args.workers) if args.workers > 1 else None
    try:
        if pool is None:
            runs = [neural_newton_task(t) for t in tasks]
        else:
            runs = pool.map(neural_newton_task, tasks, chunksize=1)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    elapsed = time.perf_counter() - started
    print(f"[post-newton] done in {elapsed:.0f} s")

    true_P = data.P[indices]
    true_T = data.T[indices]
    true_domain = data.domain[indices]
    overall = summarize_refinement(runs, true_P, true_T, true_domain)

    # Per-domain error distributions, using the same validity mask.
    per_domain: dict[str, Any] = {}
    usable = np.array(
        [
            bool(r.get("converged", False)) and math.isfinite(float(r.get("P", math.nan)))
            for r in runs
        ]
    )
    P = np.array([float(r["P"]) for r in runs])
    T = np.array([float(r["T"]) for r in runs])
    relP = 100.0 * np.abs(P - true_P) / true_P
    relT = 100.0 * np.abs(T - true_T) / true_T
    for domain, name in ((0, "liquid"), (1, "vapour"), (2, "two_phase")):
        mask = usable & (true_domain == domain)
        if mask.any():
            per_domain[name] = {
                "n": int(mask.sum()),
                "rel_P_percent": {
                    "median": float(np.median(relP[mask])),
                    "mean": float(np.mean(relP[mask])),
                    "p95": float(np.percentile(relP[mask], 95)),
                    "max": float(np.max(relP[mask])),
                },
                "rel_T_percent": {
                    "median": float(np.median(relT[mask])),
                    "mean": float(np.mean(relT[mask])),
                    "p95": float(np.percentile(relT[mask], 95)),
                    "max": float(np.max(relT[mask])),
                },
            }
    near = usable & (true_domain == 2) & boundary_mask(data.beta[indices])
    if near.any():
        per_domain["near_boundary"] = {
            "n": int(near.sum()),
            "rel_P_percent": {
                "median": float(np.median(relP[near])),
                "p95": float(np.percentile(relP[near], 95)),
                "max": float(np.max(relP[near])),
            },
            "rel_T_percent": {
                "median": float(np.median(relT[near])),
                "p95": float(np.percentile(relT[near], 95)),
                "max": float(np.max(relT[near])),
            },
        }

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": os.path.abspath(args.model),
        "data": os.path.abspath(args.data),
        "n": int(len(indices)),
        "tolerance": float(args.tol),
        "max_iter": int(args.max_iter),
        "budget_seconds": float(args.newton_budget),
        "elapsed_seconds": float(elapsed),
        "raw_relative_error_percent": {
            "P": {
                "median": float(100.0 * np.median(raw_P)),
                "p95": float(100.0 * np.percentile(raw_P, 95)),
            },
            "T": {
                "median": float(100.0 * np.median(raw_T)),
                "p95": float(100.0 * np.percentile(raw_T, 95)),
            },
        },
        "overall": overall,
        "per_domain": per_domain,
        "checkpoint": {
            "epoch": int(checkpoint.get("epoch", -1)),
            "train_args": checkpoint.get("train_args", {}),
        },
    }
    os.makedirs(args.out, exist_ok=True)
    json_path = os.path.join(args.out, "post_newton_error.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    table_path = os.path.join(args.out, "post_newton_table.tex")
    with open(table_path, "w", encoding="utf-8") as handle:
        handle.write(latex_table(summary))
    print(f"[post-newton] summary saved to {json_path}")

    post = overall["post_newton"]
    print("\n[post-newton] ===== recovered-state accuracy =====")
    print(f"  converged first {overall['converged_first']}/{overall['n']} "
          f"({100.0 - overall['f_div_1_percent']:.2f}%)")
    print(f"  converged final {overall['converged_final']}/{overall['n']} "
          f"({100.0 - overall['f_div_2_percent']:.2f}%)")
    for key, block in (
        ("P", post["rel_P_percent"]),
        ("T", post["rel_T_percent"]),
    ):
        print(
            f"  delta {key}: median {block['median']:.2e}%, "
            f"mean {block['mean']:.2e}%, p95 {block['p95']:.2e}%, "
            f"max {block['max']:.2e}%"
        )
    print("[post-newton] =================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
