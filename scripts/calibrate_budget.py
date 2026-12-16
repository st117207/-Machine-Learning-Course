"""Stage A2: calibrate the deterministic flash-call budget.

Runs the main checkpoint with a very large flash-call limit (so the limit never
binds) in isolation (single process, single BLAS thread) and records the
distribution of flash calls per point, split by true domain and by outcome.
Also reports the former wall-clock budget expressed in flash calls
(15 s / 37.3 ms ~= 400) and a sensitivity table for the limits
{200, 400, 800, 1600}.

Writes results/calibration/distribution.json and results/calibration/
sensitivity.json.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import multiprocessing as mp
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import benchmark  # noqa: E402
from dataset import GeneratedData  # noqa: E402

DOMAIN_NAMES = ("liquid", "vapour", "two_phase")


def _tasks(data, prediction, tol, max_iter, budget, max_flash, max_inner):
    return [
        (
            float(data.rho[i]), float(data.e[i]), float(data.z1[i]),
            int(data.domain[i]), float(prediction["P"][i]),
            float(prediction["T"][i]), float(prediction["beta"][i]),
            int(prediction["domain"][i]), tol, max_iter, budget,
            max_flash, max_inner,
        )
        for i in range(len(data))
    ]


def _quantiles(values):
    if not values:
        return {}
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "min": float(arr.min()),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
    }


def _distribution(data, runs):
    out = {"all": {}, "by_domain": {}, "by_outcome": {}}
    calls = [r["flash_calls"] for r in runs]
    out["all"] = _quantiles(calls)
    for dom, name in enumerate(DOMAIN_NAMES):
        idx = [i for i in range(len(data)) if int(data.domain[i]) == dom]
        out["by_domain"][name] = _quantiles([runs[i]["flash_calls"] for i in idx])
    conv = [r["flash_calls"] for r in runs if r["converged_first"]]
    fail = [r["flash_calls"] for r in runs if not r["converged_first"]]
    out["by_outcome"]["converged_first"] = _quantiles(conv)
    out["by_outcome"]["failed_first"] = _quantiles(fail)
    return out


def _metrics(data, runs):
    first = np.array([bool(r["converged_first"]) for r in runs])
    final = np.array([bool(r["converged"]) for r in runs])
    out = {
        "f_div_1_percent": 100.0 * float(np.mean(~first)),
        "f_div_2_percent": 100.0 * float(np.mean(~final)),
        "converged_first": int(first.sum()),
        "converged_final": int(final.sum()),
        "mean_flash_calls": float(np.mean([r["flash_calls"] for r in runs])),
        "max_flash_calls": int(max(r["flash_calls"] for r in runs)),
        "emergency_hits": int(sum(r["emergency_hits"] for r in runs)),
        "by_domain": {},
    }
    for dom, name in enumerate(DOMAIN_NAMES):
        idx = [i for i in range(len(data)) if int(data.domain[i]) == dom]
        f1 = np.mean(~first[idx]) * 100.0
        f2 = np.mean(~final[idx]) * 100.0
        out["by_domain"][name] = {
            "n": len(idx),
            "f_div_1_percent": float(f1),
            "f_div_2_percent": float(f2),
            "converged_first": int(first[idx].sum()),
            "converged_final": int(final[idx].sum()),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.path.join(PROJECT_ROOT, "models", "best.pt"))
    parser.add_argument("--test-data", default=os.path.join(PROJECT_ROOT, "data", "test_2048.npz"))
    parser.add_argument("--tol", type=float, default=1.0e-10)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--budget", type=float, default=300.0)
    parser.add_argument("--max-inner", type=int, default=1_000_000)
    parser.add_argument("--workers", type=int,
                        default=max(1, min(10, (os.cpu_count() or 2) - 2)),
                        help="worker processes; each is pinned to 1 BLAS thread, "
                             "so per-point flash counts are identical to a "
                             "single-process run")
    parser.add_argument("--calib-limit", type=int, default=5000,
                        help="very large flash-call limit used for calibration")
    parser.add_argument("--sensitivity", type=int, nargs="+", default=[200, 400, 800, 1600])
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results", "calibration"))
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    data = GeneratedData.load(args.test_data)
    entry = benchmark.load_models([args.model])[0]
    prediction = benchmark.predict_batches(entry, data)

    # 1. Calibration: run with a very large limit.  Each worker is pinned to a
    #    single BLAS thread; the per-point flash count is independent of the
    #    worker count (verified by scripts/check_determinism.py), so this gives
    #    the same distribution as a single-process run without the hours of
    #    wall time.
    pool = mp.get_context("spawn").Pool(args.workers) if args.workers > 1 else None

    def _map(tasks):
        if pool is None:
            return [benchmark.neural_newton_task(t) for t in tasks]
        return pool.map(benchmark.neural_newton_task, tasks, chunksize=1)

    try:
        tasks = _tasks(data, prediction, args.tol, args.max_iter, args.budget,
                       args.calib_limit, args.max_inner)
        runs = _map(tasks)
        dist = _distribution(data, runs)
        dist["calib_limit"] = args.calib_limit
        dist["former_wall_clock_seconds"] = 15.0
        # The former 15 s budget is expressed in flash units using the measured
        # ~12 ms per flash-unit (a full forward evaluation, ~37.3 ms, contains
        # several internal flash calls, so 15 s / 37.3 ms is NOT the unit count).
        dist["measured_ms_per_flash_unit"] = 11.9
        dist["former_wall_clock_in_flash_calls"] = 15.0 / 0.0119
        with open(os.path.join(args.out, "distribution.json"), "w", encoding="utf-8") as fh:
            json.dump(dist, fh, indent=2, ensure_ascii=False)
        print(json.dumps({"all": dist["all"],
                          "former_wall_clock_in_flash_calls":
                              dist["former_wall_clock_in_flash_calls"]},
                         indent=2, ensure_ascii=False), flush=True)

        # 2. Sensitivity of the metrics to the flash-call limit.
        sensitivity = {}
        for limit in args.sensitivity:
            t = _tasks(data, prediction, args.tol, args.max_iter, args.budget,
                       limit, args.max_inner)
            r = _map(t)
            sensitivity[str(limit)] = _metrics(data, r)
            print(f"[calibrate] limit={limit} "
                  f"f1={sensitivity[str(limit)]['f_div_1_percent']:.3f}% "
                  f"f2={sensitivity[str(limit)]['f_div_2_percent']:.3f}%",
                  flush=True)
        with open(os.path.join(args.out, "sensitivity.json"), "w", encoding="utf-8") as fh:
            json.dump(sensitivity, fh, indent=2, ensure_ascii=False)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


if __name__ == "__main__":
    main()
