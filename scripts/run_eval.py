"""Stage B: single deterministic evaluation of every checkpoint.

For every model listed in ``configs/eval.yaml`` this script runs the neural
Newton refinement (or the kNN / standalone-Newton baseline) on the test set
with the deterministic work budget from Stage A and writes a *per-point* result
to ``results/cache/<name>.npz`` (plus a ``.csv`` mirror for quick inspection).

The per-point record contains, for each test index:

* ``idx`` -- index in the test set;
* ``true_domain`` -- ground-truth phase domain;
* ``pred_domain`` -- phase domain predicted by the network / interpolation;
* ``converged_first`` -- converged on the very first Newton attempt;
* ``converged_final`` -- converged after all retries;
* ``iterations_first`` / ``iterations_final`` -- Newton iterations;
* ``flash_calls`` / ``inner_iter`` -- deterministic work units used;
* ``emergency_hits`` -- how often the wall-clock emergency fuse fired (0);
* ``stop_reason`` -- ``converged`` / ``iteration_limit`` / ``flash_limit`` /
  ``emergency_fuse``;
* ``P0`` / ``T0`` -- initial guess (network prediction or cold start);
* ``err_P0`` / ``err_T0`` -- initial relative error of ``P`` and ``T``;
* ``P`` / ``T`` -- final state (NaN where the point did not converge);
* ``err_P`` / ``err_T`` -- final relative error (NaN if not converged).

**No timing** is stored here.  Timing is measured separately by
``scripts/run_timing.py``.

Usage::

    python scripts/run_eval.py --config configs/eval.yaml --workers 8
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import json
import math
import multiprocessing as mp
import sys
import time

import numpy as np
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import benchmark  # noqa: E402
from dataset import GeneratedData  # noqa: E402

DOMAIN_NAMES = ("liquid", "vapour", "two_phase")

COLUMNS = (
    "idx", "true_domain", "pred_domain",
    "converged_first", "converged_final",
    "iterations_first", "iterations_final",
    "flash_calls", "inner_iter", "emergency_hits", "stop_reason",
    "P0", "T0", "err_P0", "err_T0",
    "P", "T", "err_P", "err_T",
)


def _rel(value: float, target: float) -> float:
    if not (math.isfinite(value) and math.isfinite(target)):
        return math.nan
    return abs(value - target) / max(abs(target), 1.0e-300)


# ---------------------------------------------------------------------------
# Task builders (one per method)
# ---------------------------------------------------------------------------


def _nn_tasks(data, guess, newton):
    return [
        (
            float(data.rho[i]), float(data.e[i]), float(data.z1[i]),
            int(data.domain[i]),
            float(guess["P"][i]), float(guess["T"][i]), float(guess["beta"][i]),
            int(guess["domain"][i]),
            newton["tol"], newton["max_iter"], newton["emergency_budget_s"],
            newton["max_flash_calls"], newton["max_inner_iter"],
        )
        for i in range(len(data))
    ]


def _sn_tasks(data, cold, newton):
    return [
        (
            float(data.rho[i]), float(data.e[i]), float(data.z1[i]),
            int(data.domain[i]),
            float(cold["P"][i]), float(cold["T"][i]),
            newton["tol"], newton["max_iter"], newton["emergency_budget_s"],
            newton["max_flash_calls"], newton["max_inner_iter"],
        )
        for i in range(len(data))
    ]


def _run(pool, task_fn, tasks):
    if pool is None:
        return [task_fn(t) for t in tasks]
    return pool.map(task_fn, tasks, chunksize=1)


# ---------------------------------------------------------------------------
# Record assembly
# ---------------------------------------------------------------------------


def _assemble(data, guess, runs, is_sn: bool):
    """Turn per-point run dictionaries into a column-oriented record."""
    n = len(data)
    rec = {c: np.zeros(n, dtype=np.float64) for c in COLUMNS}
    rec["stop_reason"] = np.array([""] * n, dtype=object)
    for i, r in enumerate(runs):
        rec["idx"][i] = i
        rec["true_domain"][i] = int(data.domain[i])
        rec["pred_domain"][i] = int(guess["domain"][i])
        first = bool(r.get("converged_first", r.get("converged", False)))
        final = bool(r.get("converged_final", r.get("converged", False)))
        rec["converged_first"][i] = 1.0 if first else 0.0
        rec["converged_final"][i] = 1.0 if final else 0.0
        rec["iterations_first"][i] = int(
            r.get("iterations_first", r.get("iterations", 0))
        )
        rec["iterations_final"][i] = int(
            r.get("iterations_final", r.get("iterations", 0))
        )
        rec["flash_calls"][i] = int(r.get("flash_calls", -1))
        rec["inner_iter"][i] = int(r.get("inner_iter", -1))
        rec["emergency_hits"][i] = int(r.get("emergency_hits", -1))
        rec["stop_reason"][i] = str(r.get("stop_reason", ""))
        P0 = float(guess["P"][i])
        T0 = float(guess["T"][i])
        rec["P0"][i] = P0
        rec["T0"][i] = T0
        rec["err_P0"][i] = _rel(P0, float(data.P[i]))
        rec["err_T0"][i] = _rel(T0, float(data.T[i]))
        # Final state: SN has no P/T fields; NN does (NaN where it failed).
        P = r.get("P", math.nan)
        T = r.get("T", math.nan)
        P = float(P) if P is not None else math.nan
        T = float(T) if T is not None else math.nan
        if final and math.isfinite(P):
            rec["P"][i] = P
            rec["T"][i] = T
            rec["err_P"][i] = _rel(P, float(data.P[i]))
            rec["err_T"][i] = _rel(T, float(data.T[i]))
        else:
            rec["P"][i] = math.nan
            rec["T"][i] = math.nan
            rec["err_P"][i] = math.nan
            rec["err_T"][i] = math.nan
    return rec


def _save(rec, name: str, cache_dir: str):
    os.makedirs(cache_dir, exist_ok=True)
    npz_path = os.path.join(cache_dir, f"{name}.npz")
    arrays = {}
    for c in COLUMNS:
        if c == "stop_reason":
            arrays[c] = np.asarray(rec[c], dtype="<U20")
        else:
            arrays[c] = np.asarray(rec[c], dtype=np.float64)
    np.savez_compressed(npz_path, **arrays)
    csv_path = os.path.join(cache_dir, f"{name}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        for i in range(len(rec["idx"])):
            writer.writerow([rec[c][i] for c in COLUMNS])
    return npz_path, csv_path


def _summary(rec) -> dict:
    final = rec["converged_final"].astype(bool)
    first = rec["converged_first"].astype(bool)
    out = {
        "n": int(len(final)),
        "converged_first": int(first.sum()),
        "converged_final": int(final.sum()),
        "f_div_1_percent": 100.0 * float(np.mean(~first)),
        "f_div_2_percent": 100.0 * float(np.mean(~final)),
        "emergency_hits": int(rec["emergency_hits"].sum()),
        "mean_flash_calls": float(np.mean(rec["flash_calls"])),
        "max_flash_calls": int(np.max(rec["flash_calls"])),
    }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.path.join(PROJECT_ROOT, "configs", "eval.yaml"))
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--only", nargs="*", default=None,
                        help="evaluate only the named entries")
    args = parser.parse_args(argv)

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cache_dir = cfg.get("cache_dir", "results/cache")
    if not os.path.isabs(cache_dir):
        cache_dir = os.path.join(PROJECT_ROOT, cache_dir)
    newton = cfg["newton"]
    test_path = cfg["test_data"]
    if not os.path.isabs(test_path):
        test_path = os.path.join(PROJECT_ROOT, test_path)
    data = GeneratedData.load(test_path)

    # Fixed cold start for SN (centre of the parameter box, same as baseline).
    P0_cold = math.sqrt(float(data.config.P_min) * float(data.config.P_max))
    T0_cold = 0.5 * (float(data.config.T_min) + float(data.config.T_max))
    pr = benchmark._real_pr()
    from baseline_knn import _cold_domain
    cold_domain = np.array(
        [_cold_domain(pr, T0_cold, P0_cold, float(z)) for z in data.z1], dtype=int
    )
    cold = {
        "P": np.full(len(data), P0_cold),
        "T": np.full(len(data), T0_cold),
        "beta": np.full(len(data), 0.5),
        "domain": cold_domain,
    }

    jobs: list[tuple[str, str, dict]] = []  # (name, kind, guess)
    for item in cfg.get("pinn", []):
        entry = benchmark.load_models([item["checkpoint"]])[0]
        guess = benchmark.predict_batches(entry, data)
        jobs.append((item["name"], "nn", guess))

    knn_cfg = cfg.get("knn", {})
    if knn_cfg.get("enabled", False):
        from baseline_knn import build_knn, knn_predict
        from train import load_checkpoint

        _, normalizer, _ = load_checkpoint(knn_cfg["checkpoint"], device="cpu")
        ref_path = knn_cfg["reference"]
        if not os.path.isabs(ref_path):
            ref_path = os.path.join(PROJECT_ROOT, ref_path)
        reference = GeneratedData.load(ref_path)
        tree = build_knn(reference, normalizer, knn_cfg["k"])
        knn, _ = knn_predict(tree, reference, normalizer, data, knn_cfg["k"])
        jobs.append((knn_cfg["name"], "nn", knn))

    sn_cfg = cfg.get("sn", {})
    if sn_cfg.get("enabled", False):
        jobs.append((sn_cfg["name"], "sn", cold))

    only = set(args.only) if args.only else None
    pool = mp.get_context("spawn").Pool(args.workers) if args.workers > 1 else None
    manifest = {}
    try:
        for name, kind, guess in jobs:
            if only is not None and name not in only:
                continue
            t0 = time.perf_counter()
            if kind == "sn":
                tasks = _sn_tasks(data, guess, newton)
                runs = _run(pool, benchmark.standalone_newton_task, tasks)
            else:
                tasks = _nn_tasks(data, guess, newton)
                runs = _run(pool, benchmark.neural_newton_task, tasks)
            rec = _assemble(data, guess, runs, is_sn=(kind == "sn"))
            npz_path, csv_path = _save(rec, name, cache_dir)
            summary = _summary(rec)
            summary["kind"] = kind
            summary["wall_seconds"] = round(time.perf_counter() - t0, 1)
            manifest[name] = summary
            print(
                f"[eval] {name:14s} kind={kind:2s} "
                f"f1={summary['f_div_1_percent']:.3f}% "
                f"f2={summary['f_div_2_percent']:.3f}% "
                f"emerg={summary['emergency_hits']} "
                f"mean_flash={summary['mean_flash_calls']:.1f} "
                f"({summary['wall_seconds']:.0f}s)",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    manifest_path = os.path.join(cache_dir, "manifest.json")
    os.makedirs(cache_dir, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print(f"[eval] manifest -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
