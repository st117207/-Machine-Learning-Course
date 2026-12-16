"""Non-neural baseline for the Neural-Newton initial guess: kNN interpolation.

The trained network is only useful if its prediction is a better Newton start
than a classical method.  This script compares three *initial guesses* through
exactly the same refinement engine (``neural_newton.refine_point``):

1. ``cold``  -- the fixed cold start of the standalone Newton method
   (``p0 = sqrt(p_min p_max)``, ``T0 = (T_min + T_max)/2``), phase domain from
   a flash at that state;
2. ``knn``   -- inverse-distance weighted interpolation over a fixed reference
   sample of 32768 states drawn from the same generator as the training data
   (``k = 8`` neighbours in the normalised ``[log rho, e, z1]`` space);
3. ``pinn``  -- the main trained network (``models/best.pt``).

Because the solver, tolerance (1e-10), iteration limit and time budget are
identical, the differences isolate the contribution of the initial guess.
The 256-point subset is the same fixed stratified subset as in
``multiseed.py`` (64 liquid, 64 vapour, 128 two-phase).

Artifacts::

    runs/baseline_knn/reference_32768.npz    fixed interpolation sample
    runs/baseline_comparison.json            raw + post-Newton metrics
    runs/baseline_table.tex                  LaTeX table for the thesis
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import replace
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
DEFAULT_MODEL = os.path.join(PROJECT_ROOT, "models", "best.pt")
REFERENCE_N = 32768
KNN_K = 8
NEWTON_TOL = 1.0e-10
NEWTON_MAX_ITER = 30


def _mae(values: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(values - target))) if values.size else math.nan


def regression_block(
    P: np.ndarray,
    T: np.ndarray,
    beta: np.ndarray,
    domain: np.ndarray,
    data: Any,
    indices: np.ndarray,
) -> dict[str, Any]:
    idx = indices
    correct = domain[idx] == data.domain[idx]
    two = data.domain[idx] == 2
    out = {
        "n": int(len(idx)),
        "domain_accuracy_percent": 100.0 * float(np.mean(correct)),
        "mae_P_bar": _mae(P[idx], data.P[idx]) / 1.0e5,
        "mae_T_K": _mae(T[idx], data.T[idx]),
        "mae_beta": _mae(beta[idx], data.beta[idx]),
        "mape_P_percent": 100.0
        * float(np.mean(np.abs(P[idx] - data.P[idx]) / data.P[idx])),
    }
    if two.any():
        out["two_phase"] = {
            "n": int(two.sum()),
            "mae_P_bar": _mae(P[idx][two], data.P[idx][two]) / 1.0e5,
            "mae_T_K": _mae(T[idx][two], data.T[idx][two]),
            "mae_beta": _mae(beta[idx][two], data.beta[idx][two]),
        }
    return out


def build_knn(reference: Any, normalizer: Any, k: int = KNN_K):
    """Build a KD-tree in the network's normalised input space."""
    from scipy.spatial import cKDTree

    ref_x = normalizer.transform_inputs(reference.rho, reference.e, reference.z1)
    tree = cKDTree(ref_x)
    return tree


def knn_predict(
    tree: Any,
    reference: Any,
    normalizer: Any,
    data: Any,
    k: int = KNN_K,
) -> tuple[dict[str, np.ndarray], float]:
    """Inverse-distance interpolation of P, T, beta and the phase domain."""
    test_x = normalizer.transform_inputs(data.rho, data.e, data.z1)
    started = time.perf_counter()
    distances, neighbours = tree.query(test_x, k=k)
    elapsed = time.perf_counter() - started
    distances = np.atleast_2d(distances)
    neighbours = np.atleast_2d(neighbours)

    weights = 1.0 / np.maximum(distances, 1.0e-12)
    weights = weights / weights.sum(axis=1, keepdims=True)

    logP_ref = np.log(reference.P[neighbours])
    logP = np.sum(weights * logP_ref, axis=1)
    T = np.sum(weights * reference.T[neighbours], axis=1)
    beta = np.sum(weights * reference.beta[neighbours], axis=1)

    domain_scores = np.zeros((len(data), 3), dtype=float)
    for klass in range(3):
        mask = reference.domain[neighbours] == klass
        domain_scores[:, klass] = np.sum(weights * mask, axis=1)
    domain = domain_scores.argmax(axis=1)

    return {
        "P": np.exp(logP),
        "T": T,
        "beta": np.clip(beta, 0.0, 1.0),
        "domain": domain,
        "domain_confidence": domain_scores.max(axis=1),
        "query_ms_per_point": 1000.0 * elapsed / len(data),
    }, elapsed


def generate_reference(config: dict[str, Any], workers: int, path: str, n: int = REFERENCE_N) -> Any:
    from dataset import DatasetConfig, GeneratedData, generate_dataset_parallel

    if os.path.exists(path):
        print(f"[baseline] reusing reference sample {path}")
        return GeneratedData.load(path)

    dataset_config = DatasetConfig(**config["dataset_config"])
    # Same generator seed as the main training split (args.seed + 1 with seed 0).
    reference_config = replace(dataset_config, seed=1)
    print(
        f"[baseline] generating {n} reference states "
        f"(same generator as the main training split)"
    )
    started = time.perf_counter()
    reference = generate_dataset_parallel(
        n, config=reference_config, workers=workers, verbose=True
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    reference.save(path)
    print(f"[baseline] reference sample saved to {path} ({time.perf_counter()-started:.1f} s)")
    return reference


def _cold_domain(pr: Any, T0: float, P0: float, z1: float) -> int:
    try:
        return int(pr.flash(T0, P0, np.array([z1, 1.0 - z1])).domain)
    except Exception:  # noqa: BLE001
        return 0


def run_starts(
    data: Any,
    indices: np.ndarray,
    guesses: dict[str, dict[str, np.ndarray]],
    workers: int,
    budget: float,
    tol: float,
    max_iter: int,
) -> dict[str, list[dict[str, Any]]]:
    from benchmark import neural_newton_task

    tasks: dict[str, list[tuple[Any, ...]]] = {}
    for name, guess in guesses.items():
        tasks[name] = [
            (
                float(data.rho[i]),
                float(data.e[i]),
                float(data.z1[i]),
                int(data.domain[i]),
                float(guess["P"][i]),
                float(guess["T"][i]),
                float(guess["beta"][i]),
                int(guess["domain"][i]),
                tol,
                max_iter,
                budget,
            )
            for i in indices
        ]

    pool = mp.get_context("spawn").Pool(workers) if workers > 1 else None
    results: dict[str, list[dict[str, Any]]] = {}
    try:
        for name in guesses:
            if pool is None:
                results[name] = [neural_newton_task(t) for t in tasks[name]]
            else:
                results[name] = pool.map(neural_newton_task, tasks[name], chunksize=1)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return results


def latex_table(summary: dict[str, Any]) -> str:
    def cell(value: Any, fmt: str) -> str:
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return "---"
        return fmt.format(value)

    names = {
        "cold": "Холодный старт",
        "knn": "kNN-интерполяция",
        "pinn": "PINN (обученная сеть)",
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Сравнение начальных приближений при одном и том же решателе "
        r"Ньютона. kNN~--- обратно-взвешенная интерполяция по $k="
        + str(KNN_K)
        + r"$ соседям из фиксированной опорной выборки "
        + str(summary["reference"]["n"])
        + r" состояний; доля расхождений и погрешности после Ньютона "
        r"посчитаны на той же подвыборке "
        + str(summary["subset"]["n"])
        + r" точек.}"
        ,
        r"\label{tab:baseline-knn}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"Начальное & Точность & MAE $P$, & MAE $T$, & MAE $\beta$ & "
        r"$f_{\mathrm{div}}^1$, & $f_{\mathrm{div}}^2$, & Итер. & "
        r"$\delta P$, \% & $\delta T$, \% \\",
        r"приближение & \%, & бар & К & & \% & \% & & (медиана) & (медиана) \\",
        r"\midrule",
    ]
    for key in ("cold", "knn", "pinn"):
        entry = summary["methods"][key]
        raw = entry.get("raw") or {}
        newt = entry["newton"]
        post = newt.get("post_newton", {})
        relP = post.get("rel_P_percent", {}).get("median")
        relT = post.get("rel_T_percent", {}).get("median")
        row = [
            names[key],
            cell(raw.get("domain_accuracy_percent"), "{:.1f}"),
            cell(raw.get("mae_P_bar"), "{:.2f}"),
            cell(raw.get("mae_T_K"), "{:.2f}"),
            cell(raw.get("mae_beta"), "{:.4f}"),
            cell(newt.get("f_div_1_percent"), "{:.1f}"),
            cell(newt.get("f_div_2_percent"), "{:.1f}"),
            cell(newt.get("mean_iterations_converged"), "{:.2f}"),
            _sci_tex(relP),
            _sci_tex(relT),
        ]
        lines.append(" & ".join(row) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\parbox{\textwidth}{\footnotesize У всех трёх столбцов одинаковый "
        r"решатель (\texttt{refine\_point}), допуск $10^{-10}$ по невязке "
        r"$(\rho,e)$, лимит 30 итераций и 800 флеш-вызовов на точку; различается "
        r"только начальное приближение. Точность и MAE относятся к самому "
        r"начальному приближению (у холодного старта оно фиксировано, поэтому "
        r"ошибки не приводятся). $\delta P$, $\delta T$~--- относительная "
        r"погрешность восстановленных после Ньютона $P$ и $T$ на сошедшихся "
        r"точках.}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _sci_tex(value: Any) -> str:
    if value is None or not math.isfinite(float(value)):
        return "---"
    text = f"{float(value):.2e}"
    mantissa, exponent = text.split("e")
    return f"${mantissa}\\cdot10^{{{int(exponent)}}}$"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="kNN baseline for Neural-Newton")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--gen-workers", type=int, default=8)
    parser.add_argument("--newton-budget", type=float, default=300.0)
    parser.add_argument("--tol", type=float, default=NEWTON_TOL)
    parser.add_argument("--max-iter", type=int, default=NEWTON_MAX_ITER)
    parser.add_argument("--k", type=int, default=KNN_K)
    parser.add_argument("--reference-n", type=int, default=REFERENCE_N)
    parser.add_argument("--max-points", type=int, default=0,
                        help="evaluate only the first N subset points (smoke)")
    args = parser.parse_args(argv)

    from benchmark import _real_pr, predict_batches
    from dataset import GeneratedData
    from train import load_checkpoint

    from multiseed import stratified_indices, summarize_refinement

    with open(args.config, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    data = GeneratedData.load(args.data)
    indices = stratified_indices(data)
    reference_path = os.path.join(args.out, "baseline_knn", f"reference_{args.reference_n}.npz")
    reference = generate_reference(config, args.gen_workers, reference_path, args.reference_n)
    if args.max_points and args.max_points < len(indices):
        indices = indices[: args.max_points]

    normalizer_model, normalizer, checkpoint = load_checkpoint(args.model, device="cpu")
    entry = {
        "path": args.model,
        "model": normalizer_model,
        "normalizer": normalizer,
        "checkpoint": checkpoint,
    }
    pred = predict_batches(entry, data)
    tree = build_knn(reference, normalizer, args.k)
    knn, knn_elapsed = knn_predict(tree, reference, normalizer, data, args.k)
    print(
        f"[baseline] kNN query {1000.0*knn_elapsed/len(data):.3f} ms/point "
        f"over {len(data)} test points"
    )

    # Fixed cold start of the standalone Newton method.
    P0 = math.sqrt(float(data.config.P_min) * float(data.config.P_max))
    T0 = 0.5 * (float(data.config.T_min) + float(data.config.T_max))
    pr = _real_pr()
    cold_domain = np.array(
        [_cold_domain(pr, T0, P0, float(z)) for z in data.z1], dtype=int
    )
    cold = {
        "P": np.full(len(data), P0),
        "T": np.full(len(data), T0),
        "beta": np.full(len(data), 0.5),
        "domain": cold_domain,
    }

    guesses = {
        "cold": {key: cold[key] for key in ("P", "T", "beta", "domain")},
        "knn": {key: knn[key] for key in ("P", "T", "beta", "domain")},
        "pinn": {key: pred[key] for key in ("P", "T", "beta", "domain")},
    }
    all_indices = np.arange(len(data))
    raw = {
        "knn": regression_block(
            knn["P"], knn["T"], knn["beta"], knn["domain"], data, all_indices
        ),
        "pinn": regression_block(
            pred["P"], pred["T"], pred["beta"], pred["domain"], data, all_indices
        ),
    }
    raw["knn"]["query_ms_per_point"] = float(knn["query_ms_per_point"])

    print("[baseline] running Newton from the three initial guesses")
    started = time.perf_counter()
    refined = run_starts(
        data,
        indices,
        guesses,
        args.workers,
        args.newton_budget,
        args.tol,
        args.max_iter,
    )
    print(f"[baseline] Newton done in {time.perf_counter()-started:.0f} s")

    true_P = data.P[indices]
    true_T = data.T[indices]
    true_domain = data.domain[indices]
    methods: dict[str, Any] = {}
    for key in ("cold", "knn", "pinn"):
        stats = summarize_refinement(refined[key], true_P, true_T, true_domain)
        stats["n_errors"] = int(
            sum(1 for r in refined[key] if not bool(r.get("converged", False)))
        )
        methods[key] = {
            "name": key,
            "raw": raw.get(key),
            "newton": stats,
        }

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "description": (
            "Initial-guess comparison through the same Newton refinement: "
            "cold start vs kNN interpolation vs trained PINN"
        ),
        "reference": {
            "path": os.path.abspath(reference_path),
            "n": int(len(reference)),
            "generator_seed": 1,
            "k": int(args.k),
        },
        "test_set": {
            "path": os.path.abspath(args.data),
            "n": int(len(data)),
        },
        "subset": {
            "n": int(len(indices)),
            "liquid": int(np.sum(true_domain == 0)),
            "vapour": int(np.sum(true_domain == 1)),
            "two_phase": int(np.sum(true_domain == 2)),
            "indices": indices.tolist(),
        },
        "solver": {
            "tolerance": float(args.tol),
            "max_iter": int(args.max_iter),
            "budget_seconds": float(args.newton_budget),
        },
        "methods": methods,
    }
    os.makedirs(args.out, exist_ok=True)
    json_path = os.path.join(args.out, "baseline_comparison.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    table_path = os.path.join(args.out, "baseline_table.tex")
    with open(table_path, "w", encoding="utf-8") as handle:
        handle.write(latex_table(summary))
    print(f"[baseline] summary saved to {json_path}")
    print(f"[baseline] table saved to {table_path}")

    print("\n[baseline] ===== initial-guess comparison =====")
    print("  method  rawMAE_P  f_div1%  f_div2%  iters  relP_med%  relT_med%")
    for key in ("cold", "knn", "pinn"):
        m = methods[key]
        n = m["newton"]
        raw_p = m["raw"]["mae_P_bar"] if m["raw"] else float("nan")
        post = n.get("post_newton", {})
        relP = post.get("rel_P_percent", {}).get("median", float("nan"))
        relT = post.get("rel_T_percent", {}).get("median", float("nan"))
        print(
            f"  {key:5s}  {raw_p:8.3f}  {n['f_div_1_percent']:7.2f}  "
            f"{n['f_div_2_percent']:7.2f}  {n['mean_iterations_converged']:5.2f}  "
            f"{relP:9.2e}  {relT:9.2e}"
        )
    print("[baseline] =================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
