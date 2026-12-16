"""Stage B2: isolated timing study (separate from the deterministic evaluation).

Timing is deliberately *not* part of ``results/cache`` because it is inherently
machine- and load-dependent.  This script measures it in isolation:

* one process, one BLAS thread (``OMP/MKL/OPENBLAS_NUM_THREADS=1``);
* optionally pinned to a fixed CPU (``--cpu``), best-effort;
* ``--repeats`` repetitions of the full evaluation per checkpoint;
* median and IQR of the per-point wall time over converged points.

Output goes to ``results/timing/``.  No number from this file should be quoted
in the thesis without an explicit protocol caveat; the deterministic
``results/cache`` remains the source of truth for everything else.

Usage::

    python scripts/run_timing.py --repeats 5
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import math
import sys
import time

import numpy as np
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import benchmark  # noqa: E402
from dataset import GeneratedData  # noqa: E402


def _iqr(values: np.ndarray) -> tuple[float, float]:
    if values.size == 0:
        return math.nan, math.nan
    q1, q3 = np.percentile(values, [25, 75])
    return float(q1), float(q3)


def _maybe_pin(cpu: int | None) -> str | None:
    if cpu is None:
        return None
    try:
        import psutil  # type: ignore

        proc = psutil.Process()
        proc.cpu_affinity([cpu])
        return f"psutil affinity -> CPU {cpu}"
    except Exception:  # noqa: BLE001
        pass
    try:
        os.sched_setaffinity(0, {cpu})  # type: ignore[attr-defined]
        return f"sched_setaffinity -> CPU {cpu}"
    except Exception:  # noqa: BLE001
        return "CPU pinning unavailable"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.path.join(PROJECT_ROOT, "configs", "eval.yaml"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cpu", type=int, default=None)
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results", "timing"))
    args = parser.parse_args(argv)

    pin_note = _maybe_pin(args.cpu)
    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    newton = cfg["newton"]
    test_path = cfg["test_data"]
    if not os.path.isabs(test_path):
        test_path = os.path.join(PROJECT_ROOT, test_path)
    data = GeneratedData.load(test_path)

    os.makedirs(args.out, exist_ok=True)
    result = {
        "protocol": {
            "processes": 1,
            "blas_threads": 1,
            "cpu_pinning": pin_note,
            "repeats": args.repeats,
            "test_data": test_path,
            "note": "isolated timing; deterministic counts are in results/cache",
        },
        "methods": {},
    }

    for item in cfg.get("pinn", []):
        entry = benchmark.load_models([item["checkpoint"]])[0]
        guess = benchmark.predict_batches(entry, data)
        tasks = [
            (
                float(data.rho[i]), float(data.e[i]), float(data.z1[i]),
                int(data.domain[i]),
                float(guess["P"][i]), float(guess["T"][i]),
                float(guess["beta"][i]), int(guess["domain"][i]),
                newton["tol"], newton["max_iter"], newton["emergency_budget_s"],
                newton["max_flash_calls"], newton["max_inner_iter"],
            )
            for i in range(len(data))
        ]
        per_repeat_median = []
        per_repeat_ms = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            runs = [benchmark.neural_newton_task(t) for t in tasks]
            wall = time.perf_counter() - t0
            conv = [r["elapsed"] for r in runs if r["converged"]]
            per_repeat_median.append(float(np.median(conv)) if conv else math.nan)
            per_repeat_ms.append(1000.0 * wall / len(runs))
        med = np.array(per_repeat_median)
        ms = np.array(per_repeat_ms)
        q1, q3 = _iqr(med)
        mq1, mq3 = _iqr(ms)
        result["methods"][item["name"]] = {
            "kind": "nn",
            "median_elapsed_ms_converged": float(np.nanmedian(med)),
            "iqr_ms_converged": [q1, q3],
            "mean_ms_per_point": float(np.nanmean(ms)),
            "iqr_mean_ms_per_point": [mq1, mq3],
        }
        print(f"[timing] {item['name']:14s} "
              f"median={np.nanmedian(med):.1f} ms "
              f"mean/point={np.nanmean(ms):.1f} ms", flush=True)

    out_path = os.path.join(args.out, "timing.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(f"[timing] -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
