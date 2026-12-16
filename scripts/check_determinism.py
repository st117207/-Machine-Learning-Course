"""Stage A4: deterministic-reproducibility check for the neural-Newton benchmark.

Runs the *same* checkpoint on the *same* test set with the deterministic
work budget (flash-call / iteration counters) and compares per-point results
across several repeats and several worker counts.  The convergence flag,
iteration count, flash-call count and the final ``(P, T)`` must agree bit for
bit across every combination; the script prints and stores a hash of the
per-point record and lists any disagreements.

It does not train anything and writes only under ``results/determinism/``.

Usage::

    python scripts/check_determinism.py --workers 1 4 10 --runs 3
"""

from __future__ import annotations

# Force single-threaded BLAS *before* numpy is imported so that the floating
# point reduction order is fixed and identical in every worker.
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import benchmark  # noqa: E402
from dataset import GeneratedData  # noqa: E402

# The per-point worker used by the benchmark.
_TASK = benchmark.neural_newton_task

DOMAIN_NAMES = ("liquid", "vapour", "two_phase")


def _tasks(data, prediction, tol, max_iter, budget, max_flash, max_inner):
    return [
        (
            float(data.rho[i]),
            float(data.e[i]),
            float(data.z1[i]),
            int(data.domain[i]),
            float(prediction["P"][i]),
            float(prediction["T"][i]),
            float(prediction["beta"][i]),
            int(prediction["domain"][i]),
            tol,
            max_iter,
            budget,
            max_flash,
            max_inner,
        )
        for i in range(len(data))
    ]


def _point_record(r: dict) -> dict:
    """The part of a point result that must be reproducible."""
    return {
        "converged": bool(r["converged"]),
        "converged_first": bool(r.get("converged_first", r["converged"])),
        "iterations": int(r["iterations"]),
        "flash_calls": int(r.get("flash_calls", -1)),
        "inner_iter": int(r.get("inner_iter", -1)),
        "emergency_hits": int(r.get("emergency_hits", -1)),
        "stop_reason": r.get("stop_reason"),
        "P": float(r["P"]),
        "T": float(r["T"]),
    }


def _hash_records(records: list[dict]) -> str:
    h = hashlib.sha256()
    for rec in records:
        # Round to 1e-12 relative to the magnitude for a stable hash while
        # still detecting any change above the tolerance.
        h.update(
            (
                f"{rec['converged']}|{rec['converged_first']}|"
                f"{rec['iterations']}|{rec['flash_calls']}|"
                f"{rec['inner_iter']}|{rec['stop_reason']}|"
                f"{rec['P']:.6e}|{rec['T']:.6e}\n"
            ).encode()
        )
    return h.hexdigest()


def _close(a: float, b: float, rtol: float, atol: float) -> bool:
    """Bit-for-bit equal, with NaN == NaN treated as equal (failed points)."""
    an = math.isnan(a)
    bn = math.isnan(b)
    if an or bn:
        return an and bn
    return bool(a == b)


def _compare(a: list[dict], b: list[dict], rtol: float = 1e-12,
             atol: float = 1e-12) -> dict:
    n = len(a)
    flags = iters = flashes = pt = 0
    for ra, rb in zip(a, b):
        if ra["converged"] != rb["converged"] or ra["converged_first"] != rb["converged_first"]:
            flags += 1
        if ra["iterations"] != rb["iterations"]:
            iters += 1
        if ra["flash_calls"] != rb["flash_calls"]:
            flashes += 1
        if not (
            _close(ra["P"], rb["P"], rtol, atol)
            and _close(ra["T"], rb["T"], rtol, atol)
        ):
            pt += 1
    return {
        "n": n,
        "flag_mismatches": flags,
        "iteration_mismatches": iters,
        "flash_mismatches": flashes,
        "pt_mismatches": pt,
    }


def _load_npz_records(path: str) -> list[dict]:
    """Reconstruct per-point records from a saved ``raw_w*_r*.npz``."""
    with np.load(path, allow_pickle=False) as d:
        n = d["converged"].shape[0]
        return [
            {
                "converged": bool(d["converged"][i]),
                "converged_first": bool(d["converged_first"][i]),
                "iterations": int(d["iterations"][i]),
                "flash_calls": int(d["flash_calls"][i]),
                "inner_iter": int(d["inner_iter"][i]),
                "emergency_hits": int(d["emergency_hits"][i]),
                "stop_reason": None,
                "P": float(d["P"][i]),
                "T": float(d["T"][i]),
            }
            for i in range(n)
        ]


def _canonical_stats(data, recs: list[dict]) -> dict:
    """Per-domain divergence ratios of the reference pass (bit-for-bit run)."""
    converged = np.array([r["converged"] for r in recs], dtype=bool)
    converged_first = np.array([r["converged_first"] for r in recs], dtype=bool)
    domain = np.asarray(data.domain)
    per_domain = {}
    for value, name in ((0, "liquid"), (1, "vapour"), (2, "two_phase")):
        mask = domain == value
        if not mask.any():
            continue
        per_domain[name] = {
            "n": int(mask.sum()),
            "converged_first": int(converged_first[mask].sum()),
            "converged_final": int(converged[mask].sum()),
            "f_div_1_percent": 100.0 * float(np.mean(~converged_first[mask])),
            "f_div_2_percent": 100.0 * float(np.mean(~converged[mask])),
        }
    return {
        "n": int(len(recs)),
        "converged_first": int(converged_first.sum()),
        "converged_final": int(converged.sum()),
        "f_div_1_percent": 100.0 * float(np.mean(~converged_first)),
        "f_div_2_percent": 100.0 * float(np.mean(~converged)),
        "per_domain": per_domain,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.path.join(PROJECT_ROOT, "models", "best.pt"))
    parser.add_argument("--test-data", default=os.path.join(PROJECT_ROOT, "data", "test_2048.npz"))
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4, 10])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tol", type=float, default=1.0e-10)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--budget", type=float, default=300.0,
                        help="CPU-time emergency fuse (s); must not fire")
    parser.add_argument("--max-flash", type=int, default=800)
    parser.add_argument("--max-inner", type=int, default=1_000_000)
    parser.add_argument("--extra-reference", default=None,
                        help="saved raw_w*_r*.npz to include as a reference "
                             "(e.g. a serial pass) for cross-comparison")
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results", "determinism"))
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    data = GeneratedData.load(args.test_data)
    entry = benchmark.load_models([args.model])[0]
    prediction = benchmark.predict_batches(entry, data)
    tasks = _tasks(data, prediction, args.tol, args.max_iter, args.budget,
                   args.max_flash, args.max_inner)

    results = {}  # (workers, run) -> list of point records
    if args.extra_reference:
        results[(0, 0)] = _load_npz_records(args.extra_reference)
    for workers in args.workers:
        pool = mp.get_context("spawn").Pool(workers) if workers > 1 else None
        try:
            for run in range(1, args.runs + 1):
                if pool is None:
                    raw = [_TASK(t) for t in tasks]
                else:
                    raw = pool.map(_TASK, tasks, chunksize=1)
                recs = [_point_record(r) for r in raw]
                h = _hash_records(recs)
                results[(workers, run)] = recs
                # Persist the raw P/T/flags so the comparison can be re-run
                # without repeating the expensive passes.
                np.savez_compressed(
                    os.path.join(args.out, f"raw_w{workers}_r{run}.npz"),
                    converged=np.array([x["converged"] for x in recs]),
                    converged_first=np.array([x["converged_first"] for x in recs]),
                    iterations=np.array([x["iterations"] for x in recs]),
                    flash_calls=np.array([x["flash_calls"] for x in recs]),
                    inner_iter=np.array([x["inner_iter"] for x in recs]),
                    emergency_hits=np.array([x["emergency_hits"] for x in recs]),
                    P=np.array([x["P"] for x in recs], dtype=float),
                    T=np.array([x["T"] for x in recs], dtype=float),
                )
                emerg = sum(r["emergency_hits"] for r in recs)
                print(
                    f"[determinism] workers={workers} run={run} "
                    f"hash={h[:16]} emergency_hits={emerg} "
                    f"converged_first={sum(r['converged_first'] for r in recs)}",
                    flush=True,
                )
        finally:
            if pool is not None:
                pool.close()
                pool.join()

    # Reference: the extra serial pass if provided, else first run of the
    # smallest worker count.
    ref_key = (0, 0) if (0, 0) in results else (args.workers[0], 1)
    ref = results[ref_key]
    comparisons = {}
    all_ok = True
    for key, recs in results.items():
        cmp = _compare(ref, recs)
        cmp["hash"] = _hash_records(recs)
        cmp["identical_to_ref"] = (
            cmp["flag_mismatches"] == 0
            and cmp["iteration_mismatches"] == 0
            and cmp["flash_mismatches"] == 0
            and cmp["pt_mismatches"] == 0
        )
        all_ok = all_ok and cmp["identical_to_ref"]
        comparisons[f"workers{key[0]}_run{key[1]}"] = cmp

    summary = {
        "model": args.model,
        "test_data": args.test_data,
        "max_flash_calls": args.max_flash,
        "max_inner_iter": args.max_inner,
        "emergency_budget_s": args.budget,
        "reference": f"workers{ref_key[0]}_run{ref_key[1]}",
        "all_identical": all_ok,
        "canonical": _canonical_stats(data, ref),
        "comparisons": comparisons,
    }
    with open(os.path.join(args.out, "determinism.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps({"all_identical": all_ok,
                      "hashes": {k: v["hash"][:16] for k, v in comparisons.items()}},
                     indent=2, ensure_ascii=False))
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
