"""Step 3 diagnostics: Newton self-consistency, test-set accounting, noise deltas.

No training is performed; the main checkpoint is only evaluated (forward pass)
and the existing Newton solver is reused.

Outputs
-------
runs/step3_checks.json    -- machine-readable summary
runs/step3_tables.tex     -- LaTeX fragments (accounting table, noise deltas)

Usage::

    python runs/step3_checks.py            # all checks, test points reused
    python runs/step3_checks.py --quick    # skip the slow self-consistency run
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
for path in (PROJECT_ROOT, os.path.join(PROJECT_ROOT, "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

DEFAULT_DATA = os.path.join(PROJECT_ROOT, "data", "test_2048.npz")
DEFAULT_MODEL = os.path.join(PROJECT_ROOT, "models", "best.pt")
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "runs")
TOL = 1.0e-10
MAX_ITER = 30
BUDGET = 300.0


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _pct(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _int(value: int) -> str:
    return f"{value:,}".replace(",", "\\,")


def run_checks(args: argparse.Namespace) -> dict[str, Any]:
    from benchmark import boundary_mask, neural_newton_task, predict_batches
    from dataset import GeneratedData
    from eos_pr import PengRobinson
    from train import load_checkpoint

    data = GeneratedData.load(args.data)
    n = len(data)
    model, normalizer, checkpoint = load_checkpoint(args.model, device="cpu")
    pred = predict_batches({"path": args.model, "model": model, "normalizer": normalizer,
                            "checkpoint": checkpoint}, data)

    true_domain = data.domain
    pred_domain = pred["domain"].astype(int)
    pred_ok = pred_domain == true_domain

    # ------------------------------------------------------------------
    # 1. Baseline Neural-Newton run (the solver used in the thesis)
    # ------------------------------------------------------------------
    tasks = [
        (float(data.rho[i]), float(data.e[i]), float(data.z1[i]), int(true_domain[i]),
         float(pred["P"][i]), float(pred["T"][i]), float(pred["beta"][i]),
         int(pred_domain[i]), TOL, MAX_ITER, BUDGET)
        for i in range(n)
    ]
    print(f"[step3] base Neural-Newton run over {n} points")
    started = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        runs = pool.map(neural_newton_task, tasks, chunksize=4)
    print(f"[step3] base run done in {time.perf_counter() - started:.0f} s")

    converged_final = np.array([bool(r.get("converged")) for r in runs])
    converged_first = np.array([bool(r.get("converged_first")) for r in runs])
    P_out = np.array([float(r.get("P", math.nan)) for r in runs])
    T_out = np.array([float(r.get("T", math.nan)) for r in runs])
    usable = converged_final & np.isfinite(P_out) & np.isfinite(T_out)

    # ------------------------------------------------------------------
    # 2. Initial guess errors (network output) on converged / failed points
    # ------------------------------------------------------------------
    dP0 = 100.0 * np.abs(pred["P"] - data.P) / data.P
    dT0 = 100.0 * np.abs(pred["T"] - data.T) / data.T
    # Signed guess errors (solver-side sign) and start-point condition number
    sP0 = 100.0 * (pred["P"] - data.P) / data.P
    sT0 = 100.0 * (pred["T"] - data.T) / data.T
    cond_guess = None
    cond_path = os.path.join(args.out, "conditioning_points.json")
    if os.path.exists(cond_path):
        with open(cond_path, encoding="utf-8") as handle:
            cond_guess = np.array(json.load(handle)["log10_cond_guess"], dtype=float)

    def _stats(values: np.ndarray, mask: np.ndarray) -> dict[str, float]:
        v = values[mask & np.isfinite(values)]
        if v.size == 0:
            return {}
        return {
            "n": int(v.size),
            "median": float(np.median(v)),
            "mean": float(np.mean(v)),
            "p90": float(np.percentile(v, 90)),
        }

    guess_stats = {
        "dP0": {
            "converged": _stats(dP0, usable),
            "failed": _stats(dP0, ~converged_final),
            "first_attempt_failed": _stats(dP0, ~converged_first),
        },
        "dT0": {
            "converged": _stats(dT0, usable),
            "failed": _stats(dT0, ~converged_final),
            "first_attempt_failed": _stats(dT0, ~converged_first),
        },
    }
    # By domain and by predicted domain
    by_domain: dict[str, Any] = {}
    for name, dom in (("liquid", 0), ("vapour", 1), ("two_phase", 2)):
        m = true_domain == dom
        by_domain[name] = {
            "n": int(m.sum()),
            "converged": int((m & usable).sum()),
            "failed": int((m & ~converged_final).sum()),
            "dP0_converged": _stats(dP0, m & usable),
            "dP0_failed": _stats(dP0, m & ~converged_final),
            "dT0_converged": _stats(dT0, m & usable),
            "dT0_failed": _stats(dT0, m & ~converged_final),
        }

    # Absolute initial errors in pressure (bar) for the liquid failures
    liquid_failed = (true_domain == 0) & ~converged_final
    abs_dP0_bar = np.abs(pred["P"] - data.P) / 1.0e5
    guess_stats["abs_dP0_bar"] = {
        "liquid_failed": _stats(abs_dP0_bar, liquid_failed),
        "liquid_converged": _stats(abs_dP0_bar, (true_domain == 0) & usable),
        "all_failed": _stats(abs_dP0_bar, ~converged_final),
        "all_converged": _stats(abs_dP0_bar, usable),
    }
    # Signed guess errors and start-point conditioning, liquid domain only
    liquid = true_domain == 0
    guess_stats["signed"] = {
        "liquid_converged": {
            "sP0": _stats(sP0, liquid & usable),
            "sT0": _stats(sT0, liquid & usable),
        },
        "liquid_failed": {
            "sP0": _stats(sP0, liquid & ~converged_final),
            "sT0": _stats(sT0, liquid & ~converged_final),
        },
        "all_converged": {"sP0": _stats(sP0, usable), "sT0": _stats(sT0, usable)},
        "all_failed": {"sP0": _stats(sP0, ~converged_final),
                       "sT0": _stats(sT0, ~converged_final)},
    }
    if cond_guess is not None and cond_guess.shape[0] == n:
        guess_stats["conditioning_guess"] = {
            "liquid_converged": _stats(cond_guess, liquid & usable),
            "liquid_failed": _stats(cond_guess, liquid & ~converged_final),
        }

    # ------------------------------------------------------------------
    # 3. |e| on problematic (failed) points
    # ------------------------------------------------------------------
    abs_e = np.abs(data.e)
    energy_stats = {
        "all": {
            "min": float(abs_e.min()),
            "p05": float(np.percentile(abs_e, 5)),
            "median": float(np.median(abs_e)),
        },
        "failed": {
            "n": int((~converged_final).sum()),
            "min": float(abs_e[~converged_final].min()) if (~converged_final).any() else None,
            "median": float(np.median(abs_e[~converged_final])) if (~converged_final).any() else None,
            "n_below_1e4": int((abs_e[~converged_final] < 1.0e4).sum()),
        },
        "n_abs_e_below_1e4": int((abs_e < 1.0e4).sum()),
        "n_abs_e_below_1e3": int((abs_e < 1.0e3).sum()),
        "n_abs_e_below_1e5": int((abs_e < 1.0e5).sum()),
        "scale_floor_share_below_1e5_percent": float(100.0 * (abs_e < 1.0e5).mean()),
    }
    # share of points where scale = max(|e|, 1) actually differs from |e|
    energy_stats["scale_equals_target_share_percent"] = float(
        100.0 * np.mean((np.abs(data.e) > 1.0) & (np.abs(data.rho) > 1.0))
    )

    # ------------------------------------------------------------------
    # 4. Post-Newton deltas P, T (all converged) and |delta| in bar / K
    # ------------------------------------------------------------------
    relP = 100.0 * np.abs(P_out - data.P) / data.P
    relT = 100.0 * np.abs(T_out - data.T) / data.T

    def _dist(values: np.ndarray, mask: np.ndarray) -> dict[str, float]:
        v = values[mask]
        if v.size == 0:
            return {"n": 0}
        return {
            "n": int(v.size),
            "median": float(np.median(v)),
            "p95": float(np.percentile(v, 95)),
            "max": float(np.max(v)),
        }

    post_newton = {
        "rel_P_percent": _dist(relP, usable),
        "rel_T_percent": _dist(relT, usable),
    }

    # ------------------------------------------------------------------
    # 5. Self-consistency: Newton started from the true state + 1e-3
    #    perturbation (relative), on one-phase points and on points where
    #    the first attempt failed.  Checks that R = F(u) - d -> 0, i.e. that
    #    the solver returns to the true state instead of a wrong root.
    # ------------------------------------------------------------------
    pr = PengRobinson()
    self_consistency: dict[str, Any] = {}
    if not args.quick:
        rng = np.random.default_rng(3)
        first_failed = ~converged_first
        # Perturbation direction: relative, of order 1e-3 (P +0.1 %, T -0.1 %)
        eps = args.self_eps
        sign_P, sign_T = 1.0, -1.0
        strata = {
            "first_attempt_failed": np.where(first_failed)[0],
            "liquid": np.where((true_domain == 0) & converged_final)[0],
            "vapour": np.where((true_domain == 1) & converged_final)[0],
            "two_phase": np.where((true_domain == 2) & converged_final)[0],
            "two_phase_boundary": np.where(
                (true_domain == 2) & converged_final & boundary_mask(data.beta)
            )[0],
        }
        sample_by_stratum = {
            name: rng.choice(idx, size=min(args.self_n_per_stratum, idx.size), replace=False)
            for name, idx in strata.items()
        }
        sample = np.unique(np.concatenate(list(sample_by_stratum.values())))
        stratum_of = {}
        for name, idx in sample_by_stratum.items():
            for i in idx:
                stratum_of.setdefault(int(i), []).append(name)
        rows = []
        print(f"[step3] self-consistency on {len(sample)} points")
        for i in sample:
            z = np.array([float(data.z1[i]), 1.0 - float(data.z1[i])])
            P_t, T_t = float(data.P[i]), float(data.T[i])
            P_s = P_t * (1.0 + sign_P * eps)
            T_s = T_t * (1.0 + sign_T * eps)
            dom = int(true_domain[i])
            if dom == 2:
                res = pr.invert_two_phase_pt(float(data.rho[i]), float(data.e[i]), z,
                                             P_s, T_s, tol=TOL, max_iter=MAX_ITER,
                                             time_budget=BUDGET)
            else:
                res = pr.invert_single_phase(float(data.rho[i]), float(data.e[i]), z,
                                             P_s, T_s, tol=TOL, max_iter=MAX_ITER)
            rows.append({
                "index": int(i),
                "domain": dom,
                "strata": stratum_of.get(int(i), []),
                "first_attempt_failed": bool(first_failed[i]),
                "abs_e": float(abs_e[i]),
                "converged": bool(res.converged),
                "iterations": int(res.iterations),
                "residual": float(res.residual),
                "rel_P_percent": float(100.0 * abs(res.P - P_t) / P_t),
                "rel_T_percent": float(100.0 * abs(res.T - T_t) / T_t),
                "domain_ok": int(res.domain) == dom,
            })
        arr_conv = np.array([r["converged"] for r in rows])
        arr_dom = np.array([r["domain_ok"] for r in rows])
        arr_rP = np.array([r["rel_P_percent"] for r in rows])
        arr_rT = np.array([r["rel_T_percent"] for r in rows])
        arr_it = np.array([r["iterations"] for r in rows if r["converged"]], dtype=float)
        self_consistency = {
            "n": len(rows),
            "converged": int(arr_conv.sum()),
            "converged_percent": float(100.0 * arr_conv.mean()),
            "domain_ok": int(arr_dom.sum()),
            "median_rel_P_percent": float(np.median(arr_rP[arr_conv])) if arr_conv.any() else None,
            "median_rel_T_percent": float(np.median(arr_rT[arr_conv])) if arr_conv.any() else None,
            "max_rel_P_percent": float(np.max(arr_rP[arr_conv])) if arr_conv.any() else None,
            "max_rel_T_percent": float(np.max(arr_rT[arr_conv])) if arr_conv.any() else None,
            "mean_iterations": float(arr_it.mean()) if arr_it.size else None,
            "one_phase": {
                "n": int((np.array([r["domain"] for r in rows]) != 2).sum()),
                "converged": int(arr_conv[np.array([r["domain"] for r in rows]) != 2].sum()),
            },
            "first_failed": {
                "n": int(np.array([r["first_attempt_failed"] for r in rows]).sum()),
                "converged": int(arr_conv[np.array([r["first_attempt_failed"] for r in rows])].sum()),
            },
            "by_stratum": {},
            "rows": rows,
        }
        for name in strata:
            m = np.array([name in r["strata"] for r in rows])
            if not m.any():
                continue
            self_consistency["by_stratum"][name] = {
                "n": int(m.sum()),
                "converged": int(arr_conv[m].sum()),
                "converged_percent": float(100.0 * arr_conv[m].mean()),
                "domain_ok": int(arr_dom[m].sum()),
                "same_state": int((m & arr_conv & arr_dom).sum()),
                "median_rel_P_percent": float(np.median(arr_rP[m & arr_conv]))
                if (m & arr_conv).any() else None,
                "median_rel_T_percent": float(np.median(arr_rT[m & arr_conv]))
                if (m & arr_conv).any() else None,
            }

    # ------------------------------------------------------------------
    # 6. Noise experiment: repeat the existing diagnostic on n=512 and add
    #    post-Newton delta P, delta T.
    # ------------------------------------------------------------------
    noise: dict[str, Any] = {}
    if not args.quick:
        noise = run_noise_check(args, data, pred, pr)

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n": int(n),
        "solver": {"tolerance": TOL, "max_iter": MAX_ITER, "budget_seconds": BUDGET},
        "baseline": {
            "converged_first": int(converged_first.sum()),
            "converged_first_percent": float(100.0 * converged_first.mean()),
            "converged_final": int(converged_final.sum()),
            "converged_final_percent": float(100.0 * converged_final.mean()),
            "failed": int((~converged_final).sum()),
            "classifier_errors": int((~pred_ok).sum()),
        },
        "by_domain": by_domain,
        "guess_errors": guess_stats,
        "energy": energy_stats,
        "post_newton": post_newton,
        "self_consistency": self_consistency,
        "noise": noise,
        "checkpoint": {"epoch": int(checkpoint.get("epoch", -1))},
    }
    return summary


def run_noise_check(args: argparse.Namespace, data, pred, pr) -> dict[str, Any]:
    """Repeat the existing n=512 noise diagnostic and add post-Newton deltas.

    Mirrors ``src/step2_diagnostics.py``: the noise is added to ``(rho, e)``,
    the network is re-evaluated on the perturbed inputs (so the initial guess
    also changes) and the same Neural-Newton solver is applied.
    """
    from benchmark import neural_newton_task
    from step2_diagnostics import _predict_noisy

    import torch  # noqa: F401 - only used through _predict_noisy
    from train import load_checkpoint

    model, normalizer, checkpoint = load_checkpoint(args.model, device="cpu")
    entry = {"path": args.model, "model": model, "normalizer": normalizer,
             "checkpoint": checkpoint}

    rng = np.random.default_rng(0)
    n = len(data)
    idx = np.sort(rng.choice(n, size=args.noise_n, replace=False))
    rho = np.asarray(data.rho)[idx]
    e = np.asarray(data.e)[idx]
    z1 = np.asarray(data.z1)[idx]
    td = np.asarray(data.domain)[idx]
    out: dict[str, Any] = {"n": int(len(idx)), "seed": 0, "cases": []}
    for label, sigma in (("clean", 0.0), ("0.1", 1.0e-3), ("1", 1.0e-2)):
        rho_i = rho * (1.0 + sigma * rng.standard_normal(rho.shape))
        e_i = e * (1.0 + sigma * rng.standard_normal(e.shape))
        pred_i = _predict_noisy(entry, rho_i, e_i, z1)
        tasks = [
            (float(rho_i[j]), float(e_i[j]), float(z1[j]), int(td[j]),
             float(pred_i["P"][j]), float(pred_i["T"][j]), float(pred_i["beta"][j]),
             int(pred_i["domain"][j]), TOL, MAX_ITER, BUDGET)
            for j in range(len(rho_i))
        ]
        print(f"[step3] noise {label}: refining {len(tasks)} points")
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers) as pool:
            runs = pool.map(neural_newton_task, tasks, chunksize=4)
        conv = np.array([bool(r.get("converged")) for r in runs])
        P_out = np.array([float(r.get("P", math.nan)) for r in runs])
        T_out = np.array([float(r.get("T", math.nan)) for r in runs])
        ok = conv & np.isfinite(P_out) & np.isfinite(T_out)
        relP = 100.0 * np.abs(P_out[ok] - data.P[idx][ok]) / data.P[idx][ok]
        relT = 100.0 * np.abs(T_out[ok] - data.T[idx][ok]) / data.T[idx][ok]
        out["cases"].append({
            "label": label,
            "sigma": sigma,
            "converged_percent": float(100.0 * conv.mean()),
            "post_newton_rel_P_percent": {
                "n": int(ok.sum()),
                "median": float(np.median(relP)) if ok.any() else None,
                "p95": float(np.percentile(relP, 95)) if ok.any() else None,
                "max": float(np.max(relP)) if ok.any() else None,
            },
            "post_newton_rel_T_percent": {
                "n": int(ok.sum()),
                "median": float(np.median(relT)) if ok.any() else None,
                "p95": float(np.percentile(relT, 95)) if ok.any() else None,
                "max": float(np.max(relT)) if ok.any() else None,
            },
        })
    return out


def latex_fragments(summary: dict[str, Any]) -> str:
    b = summary["baseline"]
    dom = summary["by_domain"]
    n = summary["n"]
    lines = [
        "% Auto-generated by runs/step3_checks.py -- do not edit by hand.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption{Учёт тестовой выборки ($n=2048$) для основного запуска seed~0: "
        r"категории сошедшихся и несошедшихся точек}"
        r"\label{tab:accounting}",
        r"\begin{tabular}{@{}lcc@{}}",
        r"\toprule",
        r"Категория & Точек & Доля, \% \\",
        r"\midrule",
        r"Всего тестовых точек & " + _int(n) + r" & 100,00 \\",
        r"Сошлось с первой попытки & " + _int(b["converged_first"]) + r" & "
        + _pct(b["converged_first_percent"]) + r" \\",
        r"Сошлось после повторов & " + _int(b["converged_final"]) + r" & "
        + _pct(b["converged_final_percent"]) + r" \\",
        r"Не сошлось (вне статистики $\delta P$, $\delta T$) & " + _int(b["failed"]) + r" & "
        + _pct(100.0 * b["failed"] / n) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\parbox{\textwidth}{\footnotesize «Сошлось»~--- достигнута относительная невязка "
        r"$(\rho,e)$ ниже $10^{-10}$ в пределах $30$ итераций и $800$ флеш-вызовов на точку. "
        r"По доменам сошлось: жидкость " + _int(dom["liquid"]["converged"]) + r" из "
        + _int(dom["liquid"]["n"]) + r", пар " + _int(dom["vapour"]["converged"]) + r" из "
        + _int(dom["vapour"]["n"]) + r", двухфазные " + _int(dom["two_phase"]["converged"])
        + r" из " + _int(dom["two_phase"]["n"]) + r".}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Step 3 checks")
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--self-n", type=int, default=96,
                        help="kept for backward compatibility; see --self-n-per-stratum")
    parser.add_argument("--self-n-per-stratum", type=int, default=40)
    parser.add_argument("--self-eps", type=float, default=1.0e-3,
                        help="relative perturbation of (P, T) around the true state")
    parser.add_argument("--noise-n", type=int, default=512)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    summary = run_checks(args)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "step3_checks.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out, "step3_tables.tex"), "w", encoding="utf-8") as handle:
        handle.write(latex_fragments(summary))
    print(json.dumps({k: summary[k] for k in ("baseline", "guess_errors", "energy",
                                               "self_consistency", "noise")},
                     indent=1, ensure_ascii=False)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
