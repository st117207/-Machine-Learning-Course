"""Diagnostic for the A4 emergency-fuse anomaly (workers=10 hangs on 931-969).

Not part of the pipeline.  Answers, for reports/fix_determinism.md:

1. per point: worker PID, chunk index, wall ``elapsed``, ``process_time``,
   flash calls, which attempt, and in which inner loop the fuse fired;
2. ``threadpoolctl.threadpool_info()`` *inside a spawned worker* and whether
   OMP/MKL/OPENBLAS_NUM_THREADS were set before numpy was imported;
3. the same indices at workers = 1, 4, 10, comparing per-point elapsed;
4. (external) ``py-spy dump`` of a hung worker.

Usage::

    python scripts/diagnose_fuse.py --workers 1 4 10
    # while it runs, in another shell:
    py-spy dump --pid <worker pid>
"""

from __future__ import annotations

import os

_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _var in _ENV_VARS:
    os.environ[_var] = "1"

import argparse
import json
import multiprocessing as mp
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))


def _worker_context() -> dict:
    """Capture worker-side environment/threading facts (runs after numpy import)."""
    env = {k: os.environ.get(k) for k in _ENV_VARS}
    numpy_loaded = "numpy" in sys.modules
    try:
        from threadpoolctl import threadpool_info
        pools = threadpool_info()
    except Exception as exc:  # noqa: BLE001
        pools = [{"error": f"{type(exc).__name__}: {exc}"}]
    return {
        "pid": os.getpid(),
        "env_threads": env,
        "numpy_in_modules": numpy_loaded,
        "threadpools": pools,
    }


def _one_point(args) -> dict:
    (chunk, idx, rho, e, z1, true_domain, P0, T0, beta0, domain, tol, max_iter,
     budget, max_flash, max_inner) = args
    import neural_newton as nn
    from eos_pr import FlashCounter  # noqa: F401

    ctx = _worker_context()
    fuse_events = {"count": 0, "where": []}
    attempts = []
    orig_attempt = nn._attempt
    orig_check = nn.PengRobinson._check_deadline

    def traced_check(self, deadline, where):
        try:
            orig_check(self, deadline, where)
        except Exception as exc:  # noqa: BLE001
            fuse_events["count"] += 1
            fuse_events["where"].append(where)
            raise

    def traced_attempt(call, *a, **k):
        pr = nn._worker_model()
        fc0 = pr.counter.flash_calls if pr.counter else 0
        it0 = pr.counter.inner_iter if pr.counter else 0
        t0 = time.perf_counter()
        c0 = time.process_time()
        res, err = orig_attempt(call, *a, **k)
        pr = nn._worker_model()
        attempts.append({
            "call": getattr(call, "__name__", str(call)),
            "wall_s": round(time.perf_counter() - t0, 3),
            "cpu_s": round(time.process_time() - c0, 3),
            "flash": int((pr.counter.flash_calls if pr.counter else 0) - fc0),
            "inner": int((pr.counter.inner_iter if pr.counter else 0) - it0),
            "error": (err[:100] if err else None),
        })
        return res, err

    nn._attempt = traced_attempt
    nn.PengRobinson._check_deadline = traced_check
    try:
        t0 = time.perf_counter()
        c0 = time.process_time()
        result = nn.refine_point(
            (rho, e, z1, P0, T0, beta0, domain, tol, max_iter, budget,
             max_flash, max_inner)
        )
        wall = time.perf_counter() - t0
        cpu = time.process_time() - c0
    finally:
        nn._attempt = orig_attempt
        nn.PengRobinson._check_deadline = orig_check
    return {
        "chunk": int(chunk),
        "idx": int(idx),
        "pid": ctx["pid"],
        "true_domain": int(true_domain),
        "converged": bool(result.get("converged")),
        "flash_calls": int(result.get("flash_calls", -1)),
        "emergency_hits": int(result.get("emergency_hits", -1)),
        "stop_reason": result.get("stop_reason"),
        "wall_s": round(wall, 3),
        "cpu_s": round(cpu, 3),
        "fuse_events": fuse_events,
        "attempts": attempts,
        "env_threads": ctx["env_threads"],
        "numpy_in_modules": ctx["numpy_in_modules"],
        "threadpools": ctx["threadpools"],
    }


def _run_batch(tasks, workers, watchdog):
    pool = mp.get_context("spawn").Pool(workers)
    try:
        async_res = pool.map_async(_one_point, tasks, chunksize=1)
        try:
            return async_res.get(timeout=watchdog), None
        except mp.TimeoutError:
            pool.terminate()
            return None, f"WATCHDOG {watchdog}s exceeded at workers={workers}"
    finally:
        pool.close()
        pool.join()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices", type=int, nargs="+", default=list(range(931, 970)))
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4, 10])
    parser.add_argument("--max-flash", type=int, default=800)
    parser.add_argument("--max-inner", type=int, default=1_000_000)
    parser.add_argument("--budget", type=float, default=300.0)
    parser.add_argument("--watchdog", type=float, default=900.0)
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results", "diagnose_fuse.json"))
    args = parser.parse_args()

    import benchmark
    from dataset import GeneratedData

    data = GeneratedData.load(os.path.join(PROJECT_ROOT, "data", "test_2048.npz"))
    entry = benchmark.load_models([os.path.join(PROJECT_ROOT, "models", "best.pt")])[0]
    pred = benchmark.predict_batches(entry, data)

    tasks = [
        (
            k, int(i), float(data.rho[i]), float(data.e[i]), float(data.z1[i]),
            int(data.domain[i]), float(pred["P"][i]), float(pred["T"][i]),
            float(pred["beta"][i]), int(pred["domain"][i]),
            1.0e-10, 30, args.budget, args.max_flash, args.max_inner,
        )
        for k, i in enumerate(args.indices)
    ]

    report = {"indices": args.indices, "by_workers": {}}
    for workers in args.workers:
        print(f"\n[diag] ===== workers={workers} =====", flush=True)
        t0 = time.perf_counter()
        results, err = _run_batch(tasks, workers, args.watchdog)
        batch_wall = time.perf_counter() - t0
        if err:
            print(f"[diag] {err}", flush=True)
            report["by_workers"][workers] = {"error": err}
            continue
        report["by_workers"][workers] = {
            "batch_wall_s": round(batch_wall, 1),
            "points": results,
        }
        for r in sorted(results, key=lambda x: x["idx"]):
            where = ",".join(r["fuse_events"]["where"]) or "-"
            print(
                f"[diag] idx={r['idx']:4d} pid={r['pid']} chunk={r['chunk']:2d} "
                f"conv={r['converged']} flash={r['flash_calls']:4d} "
                f"emerg={r['emergency_hits']} wall={r['wall_s']:7.2f}s "
                f"cpu={r['cpu_s']:7.2f}s fuse={r['fuse_events']['count']}@{where}",
                flush=True,
            )
        if results:
            print(f"[diag] worker env_threads={results[0]['env_threads']}", flush=True)
            print(f"[diag] numpy_in_modules={results[0]['numpy_in_modules']}", flush=True)
            for p in results[0]["threadpools"]:
                print(f"[diag]   pool: {p.get('internal_api', p.get('user_api','?'))} "
                      f"num_threads={p.get('num_threads')}", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"\n[diag] -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
