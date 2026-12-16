"""Per-point logging for PINN-NN, baseline-NN and SN (T7e.2).

benchmark.py stores per-point convergence/iterations/elapsed inside its JSON
report, but NOT a per-point CSV, and it does not record: the true domain label,
P/T/beta errors, flash_calls, or the stop reason as per-point columns.

This module produces a SEPARATE per-point CSV without touching any existing
benchmark output. Columns (one row per test point per solver):

  solver, i, true_domain, pred_domain,
  converged_first, converged_final, iterations_first, iterations_final,
  P_err, T_err, beta_err, flash_calls, elapsed_s, stop_reason, fallback

P_err/T_err are relative errors vs the true (P, T) of the point; beta_err is the
absolute error vs the true beta.  Values for the first guess (network / cold
start) are reported by the caller separately (pred_domain).

Usage (small subset by default, does not train anything)::

    python scripts/per_point_log.py --n 30 --workers 4 \\
        --out work/out/per_point_log.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import benchmark  # noqa: E402
from dataset import GeneratedData  # noqa: E402


def _run_solver(kind, args_i):
    """Dispatch to the benchmark per-point task functions."""
    if kind == "sn":
        return benchmark.standalone_newton_task(args_i)
    return benchmark.neural_newton_task(args_i)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", default=os.path.join(PROJECT_ROOT, "data", "test_2048.npz"))
    p.add_argument("--pinn", default=os.path.join(PROJECT_ROOT, "models", "best.pt"))
    p.add_argument("--baseline", default=os.path.join(PROJECT_ROOT, "models", "baseline", "best.pt"))
    p.add_argument("--out", default=os.path.join(PROJECT_ROOT, "work", "out", "per_point_log.csv"))
    p.add_argument("--n", type=int, default=30, help="number of test points to process")
    p.add_argument("--idx-file", default=None,
                   help="text file with 0-based row positions (one per line); "
                   "overrides --n and selects those rows of --test")
    p.add_argument("--subset-idx", default=None,
                   help="alias for --idx-file (T12d run_matrix uses this name)")
    p.add_argument("--only-pinn", action="store_true",
                   help="write only the PINN-NN rows (the cell's own network); "
                   "baseline-NN rows are omitted. Implies --skip-sn.")
    p.add_argument("--skip-sn", action="store_true",
                   help="skip the standalone-Newton (SN) rows; write only the "
                   "PINN-NN and baseline-NN rows (network-only per-point log)")
    p.add_argument("--tol", type=float, default=benchmark.NEWTON_TOL)
    p.add_argument("--max-iter", type=int, default=30)
    p.add_argument("--newton-budget", type=float, default=300.0)
    p.add_argument("--max-flash", type=int, default=800)
    p.add_argument("--max-inner", type=int, default=1_000_000)
    args = p.parse_args(argv)

    # T12d aliases.
    if args.subset_idx and not args.idx_file:
        args.idx_file = args.subset_idx
    if args.only_pinn:
        args.skip_sn = True

    data = GeneratedData.load(args.test)
    if args.idx_file:
        with open(args.idx_file, "r", encoding="utf-8") as fh:
            listed = [int(line.strip()) for line in fh if line.strip()]
        rows_idx = [i for i in listed if 0 <= i < len(data)]
        n = len(rows_idx)
    else:
        rows_idx = list(range(min(args.n, len(data))))
        n = len(rows_idx)
    P0, T0 = benchmark.fixed_start(data)

    models = benchmark.load_models([args.pinn, args.baseline])
    preds = [benchmark.predict_batches(m, data) for m in models]
    pinn, base = preds[0], preds[1]

    rows = []
    for i in rows_idx:
        true_dom = int(data.domain[i])
        rho = float(data.rho[i]); e = float(data.e[i]); z1 = float(data.z1[i])
        Ptrue = float(data.P[i]); Ttrue = float(data.T[i]); btrue = float(data.beta[i])

        sn_task = (rho, e, z1, true_dom, P0, T0, args.tol, args.max_iter,
                   args.newton_budget, args.max_flash, args.max_inner)
        nn_task = (rho, e, z1, true_dom,
                   float(pinn["P"][i]), float(pinn["T"][i]), float(pinn["beta"][i]),
                   int(pinn["domain"][i]), args.tol, args.max_iter,
                   args.newton_budget, args.max_flash, args.max_inner)
        bn_task = (rho, e, z1, true_dom,
                   float(base["P"][i]), float(base["T"][i]), float(base["beta"][i]),
                   int(base["domain"][i]), args.tol, args.max_iter,
                   args.newton_budget, args.max_flash, args.max_inner)

        solvers = (("pinn_nn", nn_task), ("baseline_nn", bn_task))
        if args.only_pinn:
            solvers = (("pinn_nn", nn_task),)
        elif not args.skip_sn:
            solvers = (("sn", sn_task),) + solvers
        for kind, task in solvers:
            r = _run_solver("sn" if kind == "sn" else "nn", task)
            P = r.get("P", np.nan); T = r.get("T", np.nan); beta = r.get("beta", np.nan)
            P_err = abs(P - Ptrue) / max(abs(Ptrue), 1.0) if np.isfinite(P) else np.nan
            T_err = abs(T - Ttrue) / max(abs(Ttrue), 1.0) if np.isfinite(T) else np.nan
            beta_err = abs(beta - btrue) if np.isfinite(beta) else np.nan
            rows.append({
                "solver": kind, "i": i, "true_domain": true_dom,
                "pred_domain": int(r.get("domain", -1)),
                "converged_first": bool(r.get("converged_first", r.get("converged", False))),
                "converged_final": bool(r.get("converged_final", r.get("converged", False))),
                "iterations_first": int(r.get("iterations_first", r.get("iterations", 0))),
                "iterations_final": int(r.get("iterations_final", r.get("iterations", 0))),
                "P_err": P_err, "T_err": T_err, "beta_err": beta_err,
                "flash_calls": int(r.get("flash_calls", 0)),
                "elapsed_s": float(r.get("elapsed", np.nan)),
                "stop_reason": r.get("stop_reason", ""),
                "fallback": "" if r.get("fallback") is None else str(r.get("fallback")),
            })

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    cols = ["solver", "i", "true_domain", "pred_domain", "converged_first",
            "converged_final", "iterations_first", "iterations_final",
            "P_err", "T_err", "beta_err", "flash_calls", "elapsed_s",
            "stop_reason", "fallback"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    n_solvers = 1 if args.only_pinn else (2 if args.skip_sn else 3)
    print(f"[per_point_log] wrote {len(rows)} rows ({n} points x "
          f"{n_solvers} solvers) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
