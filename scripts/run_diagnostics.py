"""Stage C3: diagnostics on the canonical run (deterministic budget).

Recomputes, on the same main checkpoint and the same deterministic work budget
as ``scripts/run_eval.py``:

* conditioning ``kappa(J) = sigma_max/sigma_min`` at the Newton start, per
  domain and overall, and its Spearman correlation with convergence *within
  each domain* (uses the canonical convergence flags from
  ``results/cache/main.npz`` so kappa and convergence refer to the same run);
* the noise-robustness test (relative Gaussian noise 0.1 % and 1 % in ``rho``
  and ``e``) with deterministic Newton and per-domain convergence;
* the "local stability" self-consistency test on a stratified subset, whose
  exact composition is read from code (not from the thesis text), plus the
  domain-mismatch count.

Everything is written to ``results/diagnostics/`` as JSON.  Timing is not
recorded here.

Usage::

    python scripts/run_diagnostics.py --workers 10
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

import numpy as np
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import benchmark  # noqa: E402
from dataset import GeneratedData  # noqa: E402
from eos_pr import PengRobinson  # noqa: E402
import step2_diagnostics as diag  # noqa: E402

DOMAIN_NAMES = ("liquid", "vapour", "two_phase")


def _abs(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _task(i, data, pred, newton, rho=None, e=None):
    return (
        float(rho if rho is not None else data.rho[i]),
        float(e if e is not None else data.e[i]),
        float(data.z1[i]),
        int(data.domain[i]),
        float(pred["P"][i]), float(pred["T"][i]), float(pred["beta"][i]),
        int(pred["domain"][i]),
        newton["tol"], newton["max_iter"], newton["emergency_budget_s"],
        newton["max_flash_calls"], newton["max_inner_iter"],
    )


def _refine(pool, tasks):
    if pool is None:
        return [benchmark.neural_newton_task(t) for t in tasks]
    return pool.map(benchmark.neural_newton_task, tasks, chunksize=1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.path.join(PROJECT_ROOT, "configs", "tables.yaml"))
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--noise-n", type=int, default=512)
    parser.add_argument("--self-consistency-strata", type=int, default=40,
                        help="points per domain for the self-consistency subset")
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results", "diagnostics"))
    args = parser.parse_args(argv)

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    data = GeneratedData.load(_abs(cfg["test_data"]))
    newton = cfg["newton"]
    cache_dir = _abs(cfg["cache_dir"])
    os.makedirs(args.out, exist_ok=True)

    main_ckpt = _abs(cfg["checkpoints"]["main"])
    entry = benchmark.load_models([main_ckpt])[0]
    pred = benchmark.predict_batches(entry, data)
    true_domain = data.domain.astype(int)
    n = len(data)

    # Canonical convergence flags (same run as results/cache/main.npz).
    main_cache_path = os.path.join(cache_dir, f"{cfg['main']}.npz")
    with np.load(main_cache_path) as d:
        conv_canon = d["converged_final"].astype(bool)
    print(f"[diag] canonical converged: {int(conv_canon.sum())}/{n}", flush=True)

    pool = benchmark.mp.get_context("spawn").Pool(args.workers) if args.workers > 1 else None
    result = {"n": n, "checkpoint": main_ckpt}
    try:
        # ---- 1. conditioning --------------------------------------------
        print("[diag] conditioning ...", flush=True)
        rows = diag.conditioning_table(
            PengRobinson(), np.asarray(data.T), np.asarray(data.P),
            np.asarray(data.z1), true_domain, np.asarray(pred["P"]), np.asarray(pred["T"]),
        )
        cond_g = np.array([r["guess"]["cond"] if r.get("ok_guess") else np.nan for r in rows])
        lc = np.log10(cond_g)
        finite = np.isfinite(lc)
        cond = {
            "overall": {
                "n": int(finite.sum()),
                "median_log10_cond": float(np.median(lc[finite])),
                "median_cond": float(np.median(cond_g[finite])),
                "p90_log10_cond": float(np.percentile(lc[finite], 90)),
            },
            "per_domain": {},
            "spearman_within_domain": {},
        }
        try:
            from scipy.stats import spearmanr
        except Exception:  # noqa: BLE001
            spearmanr = None
        for dom, name in enumerate(DOMAIN_NAMES):
            m = finite & (true_domain == dom)
            if not m.any():
                continue
            cond["per_domain"][name] = {
                "n": int(m.sum()),
                "median_log10_cond": float(np.median(lc[m])),
                "median_cond": float(np.median(cond_g[m])),
                "p90_log10_cond": float(np.percentile(lc[m], 90)),
                "converged_percent": float(100.0 * conv_canon[m].mean()),
            }
            if spearmanr is not None and m.sum() > 2:
                sp = spearmanr(lc[m], conv_canon[m].astype(float))
                cond["spearman_within_domain"][name] = {
                    "rho": float(sp.statistic), "p": float(sp.pvalue), "n": int(m.sum()),
                }
        # overall (not within-domain) for reference
        if spearmanr is not None:
            sp = spearmanr(lc[finite], conv_canon[finite].astype(float))
            cond["spearman_overall"] = {"rho": float(sp.statistic), "p": float(sp.pvalue)}
        result["conditioning"] = cond
        print(json.dumps(cond["per_domain"], indent=2, ensure_ascii=False), flush=True)

        # ---- 2. noise robustness ----------------------------------------
        print("[diag] noise ...", flush=True)
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(n, size=min(args.noise_n, n), replace=False))
        rho = np.asarray(data.rho)[idx]
        e = np.asarray(data.e)[idx]
        z1 = np.asarray(data.z1)[idx]
        td = true_domain[idx]
        cases = []
        for label, sigma in (("clean", 0.0), ("sigma_0.1pct", 1.0e-3), ("sigma_1pct", 1.0e-2)):
            rho_i = rho * (1.0 + sigma * rng.standard_normal(rho.shape))
            e_i = e * (1.0 + sigma * rng.standard_normal(e.shape))
            pred_i = diag._predict_noisy(entry, rho_i, e_i, z1)
            tasks = [
                (
                    float(rho_i[j]), float(e_i[j]), float(z1[j]), int(td[j]),
                    float(pred_i["P"][j]), float(pred_i["T"][j]),
                    float(pred_i["beta"][j]), int(pred_i["domain"][j]),
                    newton["tol"], newton["max_iter"], newton["emergency_budget_s"],
                    newton["max_flash_calls"], newton["max_inner_iter"],
                )
                for j in range(len(rho_i))
            ]
            runs = _refine(pool, tasks)
            conv = np.array([bool(r["converged"]) for r in runs])
            conf = np.array([bool(r.get("converged_first", False)) for r in runs])
            mae_P = float(np.mean(np.abs(pred_i["P"] - np.asarray(data.P)[idx])))
            mae_T = float(np.mean(np.abs(pred_i["T"] - np.asarray(data.T)[idx])))
            f_div_dom = {}
            for d, name in enumerate(DOMAIN_NAMES):
                m = td == d
                f_div_dom[name] = float(100.0 * (1.0 - conv[m].mean())) if m.any() else None
            cases.append({
                "label": label, "sigma": sigma, "n": int(len(idx)),
                "accuracy_percent": float(100.0 * np.mean(pred_i["domain"] == td)),
                "mae_P_bar": mae_P / 1.0e5, "mae_T_K": mae_T,
                "converged_final_percent": float(100.0 * conv.mean()),
                "converged_first_percent": float(100.0 * conf.mean()),
                "f_div_by_domain": f_div_dom,
                "emergency_hits": int(sum(r.get("emergency_hits", 0) for r in runs)),
            })
            print(f"  {label}: acc {cases[-1]['accuracy_percent']:.2f}% "
                  f"MAE P {cases[-1]['mae_P_bar']:.2f} bar conv {cases[-1]['converged_final_percent']:.2f}%",
                  flush=True)
        result["noise"] = {"n": int(len(idx)), "seed": 0, "cases": cases}

        # ---- 3. self-consistency on a stratified subset -----------------
        # Composition read from code: <strata> per true domain, deterministic
        # seed, plus the unique points whose FIRST attempt failed in the
        # canonical run (reported explicitly, not folded into a magic total).
        print("[diag] self-consistency ...", flush=True)
        sub_rng = np.random.default_rng(cfg["subset"]["seed"])
        chosen = []
        composition = {}
        for dom, name in enumerate(DOMAIN_NAMES):
            pool_dom = np.where(true_domain == dom)[0]
            k = min(args.self_consistency_strata, len(pool_dom))
            pick = sub_rng.choice(pool_dom, size=k, replace=False)
            chosen.append(pick)
            composition[name] = int(k)
        subset = np.sort(np.concatenate(chosen))
        # small perturbation of the exact state (P0=1.001P, T0=0.999T)
        perturbed = {
            "P": np.asarray(data.P) * 1.001,
            "T": np.asarray(data.T) * 0.999,
            "beta": np.asarray(data.beta),
            "domain": true_domain,
        }
        tasks = [
            (
                float(data.rho[i]), float(data.e[i]), float(data.z1[i]), int(true_domain[i]),
                float(perturbed["P"][i]), float(perturbed["T"][i]),
                float(perturbed["beta"][i]), int(perturbed["domain"][i]),
                newton["tol"], newton["max_iter"], newton["emergency_budget_s"],
                newton["max_flash_calls"], newton["max_inner_iter"],
            )
            for i in subset
        ]
        runs = _refine(pool, tasks)
        conv = np.array([bool(r["converged"]) for r in runs])
        dP = np.array([abs(r["P"] - data.P[i]) / abs(data.P[i]) * 100.0
                       if r["converged"] else np.nan for r, i in zip(runs, subset)])
        dT = np.array([abs(r["T"] - data.T[i]) / abs(data.T[i]) * 100.0
                       if r["converged"] else np.nan for r, i in zip(runs, subset)])
        mism = np.array([int(r.get("domain", -1)) != int(true_domain[i])
                         for r, i in zip(runs, subset)])
        result["self_consistency"] = {
            "strata_per_domain": composition,
            "subset_n": int(len(subset)),
            "converged_percent": float(100.0 * conv.mean()),
            "median_dP_percent": float(np.nanmedian(dP)),
            "median_dT_percent": float(np.nanmedian(dT)),
            "p95_dP_percent": float(np.nanpercentile(dP, 95)),
            "p95_dT_percent": float(np.nanpercentile(dT, 95)),
            "domain_mismatch": int(mism.sum()),
            "emergency_hits": int(sum(r.get("emergency_hits", 0) for r in runs)),
        }
        print(json.dumps(result["self_consistency"], indent=2, ensure_ascii=False), flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    out_path = os.path.join(args.out, "diagnostics_canonical.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(f"[diag] -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
