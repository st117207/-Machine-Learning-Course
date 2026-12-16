"""Step-2 diagnostics for the main checkpoint (seed 0): no retraining.

Computes, on the independent test set (2048 points):

* the 3x3 confusion matrix of the phase-domain classifier;
* the condition number ``kappa(J) = sigma_max / sigma_min`` of the Jacobian
  ``d(rho, e)/d(P, T)`` (single phase) and ``d(rho, e)/d(P, beta)``
  (two-phase) at the *exact* test states, together with the corresponding
  sigma_min normalised by the row norms (a scale-free conditioning measure);
* a noise-robustness inference test: network predictions and Neural-Newton
  convergence for relative input noise of 0.1 % and 1 % in ``rho`` and ``e``.

The Newton refinement reuses the production task from :mod:`benchmark`, so the
convergence numbers are directly comparable to the main benchmark.

Writes ``runs/diagnostics.json`` and ``runs/diagnostics_tables.tex``; plots are
produced by :mod:`step2_plots`.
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

DOMAIN_NAMES = ("liquid", "vapour", "two_phase")


# ---------------------------------------------------------------------------
# Condition number of the forward Jacobian
# ---------------------------------------------------------------------------


def _conditioning_point(args: tuple[float, float, float, int, float, float]) -> dict[str, Any]:
    """Conditioning of one test state (runs in a worker process).

    Two Jacobians are evaluated:

    * at the exact state ``(T, P)`` -- ``J_true``;
    * at the point where the network initial guess actually starts Newton,
      ``(T_guess, P_guess)`` -- ``J_guess``.  This is the matrix the solver
      factorises on its first iteration, so it is the one to correlate with
      convergence.
    """
    T, P, z1, domain, P_guess, T_guess = args
    from eos_pr import PengRobinson

    pr = PengRobinson()
    z = np.array([z1, 1.0 - z1])

    def _cond(J: np.ndarray) -> dict[str, float] | None:
        if not np.all(np.isfinite(J)):
            return None
        sv = np.linalg.svd(J, compute_uv=False)
        smin, smax = float(sv[-1]), float(sv[0])
        if not (smin > 0.0):
            return None
        row = np.linalg.norm(J, axis=1, keepdims=True)
        Js = J / np.where(row > 0.0, row, 1.0)
        sv_s = np.linalg.svd(Js, compute_uv=False)
        return {
            "cond": smax / smin,
            "smin": smin,
            "smax": smax,
            "cond_scaled": float(sv_s[0] / sv_s[-1]),
            "smin_scaled": float(sv_s[-1]),
        }

    out: dict[str, Any] = {"ok": False, "ok_guess": False}
    try:
        if int(domain) == 2:
            J_true = pr.jacobian_two_phase(float(T), float(P), z)
        else:
            J_true = pr.jacobian_single_phase(float(T), float(P), z)
        res_true = _cond(J_true)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "ok_guess": False, "error": f"{type(exc).__name__}: {exc}"[:120]}
    if res_true is None:
        return {"ok": False, "ok_guess": False, "error": "singular Jacobian at exact state"}
    out.update({"ok": True, "true": res_true})

    # Jacobian at the Newton starting point, in the same formulation the
    # solver uses for the predicted domain.
    try:
        Pg = float(P_guess)
        Tg = float(T_guess)
        if not (np.isfinite(Pg) and np.isfinite(Tg) and Pg > 0.0 and Tg > 0.0):
            raise ValueError("non-finite guess")
        Pg = min(max(Pg, 1.0e2), 1.0e9)
        Tg = min(max(Tg, 50.0), 1500.0)
        if int(domain) == 2:
            state = pr.flash(Tg, Pg, z)
            if state.domain != 2:
                raise ValueError("guess outside two-phase region")
            J_guess = pr.jacobian_two_phase(Tg, Pg, z)
        else:
            J_guess = pr.jacobian_single_phase(Tg, Pg, z)
        res_guess = _cond(J_guess)
        if res_guess is not None:
            out.update({"ok_guess": True, "guess": res_guess})
    except Exception as exc:  # noqa: BLE001
        out["guess_error"] = f"{type(exc).__name__}: {exc}"[:120]
    return out


def conditioning_table(
    pr: Any, T: np.ndarray, P: np.ndarray, z1: np.ndarray, domain: np.ndarray,
    P_guess: np.ndarray, T_guess: np.ndarray,
) -> list[dict[str, Any]]:
    tasks = [
        (float(T[i]), float(P[i]), float(z1[i]), int(domain[i]),
         float(P_guess[i]), float(T_guess[i]))
        for i in range(len(T))
    ]
    workers = max(1, min(10, (os.cpu_count() or 2) - 2))
    pool = mp.get_context("spawn").Pool(workers) if workers > 1 else None
    try:
        if pool is None:
            rows = [_conditioning_point(t) for t in tasks]
        else:
            rows = pool.map(_conditioning_point, tasks, chunksize=8)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return rows


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def _quantiles(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {}
    return {
        "n": int(values.size),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "p10": float(np.percentile(values, 10)),
        "p90": float(np.percentile(values, 90)),
        "max": float(np.max(values)),
    }


def confusion_matrix(true_domain: np.ndarray, pred_domain: np.ndarray) -> list[list[int]]:
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(true_domain, pred_domain):
        cm[int(t), int(p)] += 1
    return cm.tolist()


def _refine(tasks: list[tuple[Any, ...]], workers: int) -> list[dict[str, Any]]:
    from benchmark import neural_newton_task

    pool = mp.get_context("spawn").Pool(workers) if workers > 1 else None
    try:
        if pool is None:
            runs = [neural_newton_task(t) for t in tasks]
        else:
            runs = pool.map(neural_newton_task, tasks, chunksize=1)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return runs


def _refine_summary(runs: list[dict[str, Any]], true_domain: np.ndarray) -> dict[str, Any]:
    conv = np.array([bool(r["converged"]) for r in runs])
    first = np.array([bool(r.get("converged_first", False)) for r in runs])
    return {
        "n": int(len(runs)),
        "converged_final": int(conv.sum()),
        "converged_final_percent": float(100.0 * conv.mean()),
        "converged_first": int(first.sum()),
        "converged_first_percent": float(100.0 * first.mean()),
        "per_domain": {
            DOMAIN_NAMES[d]: {
                "n": int((true_domain == d).sum()),
                "converged_final_percent": float(100.0 * conv[true_domain == d].mean()),
            }
            for d in range(3)
            if (true_domain == d).any()
        },
    }


def _build_tasks(
    data: Any, pred: dict[str, np.ndarray], rho: np.ndarray, e: np.ndarray,
    tol: float, max_iter: int, budget: float,
) -> list[tuple[Any, ...]]:
    return [
        (
            float(rho[i]),
            float(e[i]),
            float(data.z1[i]),
            int(data.domain[i]),
            float(pred["P"][i]),
            float(pred["T"][i]),
            float(pred["beta"][i]),
            int(pred["domain"][i]),
            tol,
            max_iter,
            budget,
        )
        for i in range(len(rho))
    ]


def _predict_noisy(entry: dict[str, Any], rho: np.ndarray, e: np.ndarray, z1: np.ndarray) -> dict[str, np.ndarray]:
    """Network prediction on perturbed inputs, using the benchmark code path."""
    import torch

    class _View:
        pass

    view = _View()
    view.rho = rho
    view.e = e
    view.z1 = z1
    normalizer = entry["normalizer"]
    inputs = normalizer.transform_inputs(rho, e, z1)
    tensor = torch.as_tensor(inputs, dtype=torch.float32)
    params_all, proba_all = [], []
    with torch.no_grad():
        for start in range(0, len(rho), 4096):
            params, logits = entry["model"](tensor[start:start + 4096])
            params_all.append(params.numpy())
            proba_all.append(torch.softmax(logits, dim=1).numpy())
    params = np.concatenate(params_all)
    proba = np.concatenate(proba_all)
    P, T, beta = normalizer.inverse_targets(params)
    return {
        "P": P,
        "T": T,
        "beta": np.clip(beta, 0.0, 1.0),
        "domain": proba.argmax(axis=1),
        "domain_confidence": proba.max(axis=1),
    }


# ---------------------------------------------------------------------------
# LaTeX tables
# ---------------------------------------------------------------------------


def latex_tables(summary: dict[str, Any]) -> str:
    cm = summary["confusion"]
    lines = [
        r"% Auto-generated by src/step2_diagnostics.py -- do not edit by hand.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption{Матрица ошибок классификатора фазовых доменов основного чекпоинта (seed~0) на тестовой выборке ($n=2048$)}",
        r"\label{tab:confusion}",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r"Истинный домен $\backslash$ предсказанный & жидкость & пар & двухфазный \\",
        r"\midrule",
    ]
    names = ("жидкость", "пар", "двухфазный")
    for i, row in enumerate(cm):
        cells = []
        for j, value in enumerate(row):
            text = f"{value:,}".replace(",", r"\,")
            if i == j:
                text = r"\textbf{" + text + "}"
            cells.append(text)
        lines.append(names[i] + " & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\parbox{\linewidth}{\footnotesize Жирным выделена диагональ (верные решения). "
        r"Точность: $\mathrm{acc} = "
        + f"{summary['classifier']['accuracy_percent']:.2f}"
        + r"$~\%, макро-$F_1 = "
        + f"{summary['classifier']['macro_f1_percent']:.2f}"
        + r"$~\% (включая двухфазный домен).}",
        r"\end{table}",
        "",
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Число обусловленности $\kappa(J)=\sigma_{\max}(J)/\sigma_{\min}(J)$ якобиана на тестовых точках (в стартовой точке Neural-Newton) и доля расхождений по интервалам $\log_{10}\kappa$}",
        r"\label{tab:conditioning}",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Интервал $\log_{10}\kappa$ & Точек & Доля, \% & Сошлось, \% & $\log_{10}\kappa$ (медиана) & $\log_{10}\kappa^{\mathrm{scal}}$ \\",
        r"\midrule",
    ]
    for band in summary["conditioning"].get("bands", []):
        lo = band["lo"]
        hi = band["hi"]
        label = f"$[{lo:.0f},\\,{hi:.0f})$" if hi is not None else rf"$\geq {lo:.0f}$"
        lines.append(
            label
            + f" & {band['n']} & {band['share_percent']:.1f}"
            + f" & {band['converged_percent']:.1f}"
            + f" & {band['median_log10_cond']:.2f}"
            + f" & {band['median_log10_cond_scaled']:.2f}"
            + r" \\"
        )
    cnd = summary["conditioning"].get("overall", {})
    lines += [
        r"\midrule",
        f"Все точки & {cnd.get('n', 0)} & 100.0"
        f" & {cnd.get('converged_percent', float('nan')):.1f}"
        f" & {cnd.get('median_log10_cond', float('nan')):.2f}"
        f" & {cnd.get('median_log10_cond_scaled', float('nan')):.2f}"
        + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\parbox{\linewidth}{\footnotesize В однофазной области $J=\partial(\rho,e)/\partial(P,T)$, "
        r"в двухфазной~--- $\partial(\rho,e)/\partial(P,\beta)$ при вычислении $T$ из условия насыщения. "
        r"$\kappa$ вычисляется в точке, из которой Neural-Newton начинает итерации (выход сети); "
        r"$\log_{10}\kappa^{\mathrm{scal}}$~--- то же для якобиана с нормированными строками $\rho$ и $e$ "
        r"(у них разные единицы), поэтому эта величина масштабно-независима. "
        r"«Сошлось»~--- доля точек интервала, где Neural-Newton достиг невязки $10^{-10}$ за 30 итераций "
        r"и 800 флеш-вызовов (детерминированный критерий останова; прогон независимый, в пределах "
        r"статистического разброса совпадает с таблицей~\ref{tab:newton}).}",
        r"\end{table}",
        "",
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption{Число обусловленности якобиана и сходимость Neural-Newton по фазовым доменам (основной чекпоинт, seed~0, тестовая выборка)}",
        r"\label{tab:conditioning-domain}",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Домен & Точек & $\log_{10}\kappa$ (медиана) & p90 $\log_{10}\kappa$ & Сошлось, \% & Отказов \\",
        r"\midrule",
    ]
    _dn = {"liquid": "жидкость", "vapour": "пар", "two_phase": "двухфазный"}
    for key, name in _dn.items():
        block = summary["conditioning"].get("per_domain", {}).get(key)
        if not block:
            continue
        failures = int(round(block["n"] * (1.0 - block["converged_percent"] / 100.0)))
        import math as _math
        log_s = block.get("median_log10_cond_scaled")
        if log_s is None:
            log_s = _math.log10(block["median_cond_scaled"])
        lines.append(
            name
            + f" & {block['n']}"
            + f" & {block['median_log10_cond']:.2f}"
            + f" & {_math.log10(block['p90_cond']):.2f}"
            + f" & {block['converged_percent']:.1f}"
            + f" & {failures}"
            + r" \\"
        )
    cvf = summary["conditioning"].get("converged_vs_failed", {})
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\parbox{\linewidth}{\footnotesize p90~--- 90-й перцентиль; «отказов»~--- число точек домена, "
        r"на которых Neural-Newton не достиг невязки $10^{-10}$ за 30 итераций и 800 флеш-вызовов. "
        r"$\log_{10}\kappa$ вычислен в стартовой точке (выход сети); "
        r"двухфазные точки, для которых стартовая точка сети оказалась вне двухфазной области, "
        r"в статистику $\kappa$ не вошли.}",
        r"\end{table}",
        "",
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption{Чувствительность инференса основного чекпоинта к относительному шуму во входных данных (подвыборка $n=512$ из тестовой выборки, без дообучения)}",
        r"\label{tab:noise}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Шум $\sigma$ & Acc, \% & MAE $P$, бар & MAE $T$, К & \multicolumn{3}{c}{$f_{\mathrm{div}}$, \% по домену} \\",
        r"\cmidrule(lr){5-7}",
        r" & & & & жидкость & пар & двухфазный \\",
        r"\midrule",
    ]
    for case in summary["noise"].get("cases", []):
        lines.append(
            f"{case['label']}"
            + f" & {case['accuracy_percent']:.2f}"
            + f" & {case['mae_P_bar']:.2f}"
            + f" & {case['mae_T_K']:.2f}"
            + " & " + " & ".join(case["f_div_by_domain"]) + r" \\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\parbox{\linewidth}{\footnotesize Шум добавляется независимо к $\rho$ и $e$: "
        r"$\rho' = \rho(1+\sigma\xi_1)$, $e' = e(1+\sigma\xi_2)$, $\xi_{1,2}\sim\mathcal{N}(0,1)$, "
        r"seed~0; подвыборка $512$ точек из тестовой выборки. Для каждого уровня запускается тот же "
        r"Neural-Newton (допуск $10^{-10}$, лимит 30 итераций и 800 флеш-вызовов на точку); "
        r"$f_{\mathrm{div}}$~--- доля точек домена, не сошедшихся после повторов.}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Step-2 diagnostics")
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--newton-budget", type=float, default=300.0)
    parser.add_argument("--tol", type=float, default=1.0e-10)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--noise-n", type=int, default=512, help="points used for the noise test")
    parser.add_argument("--skip-noise", action="store_true")
    parser.add_argument("--skip-conditioning", action="store_true")
    args = parser.parse_args(argv)

    from benchmark import predict_batches
    from dataset import GeneratedData
    from train import load_checkpoint
    from eos_pr import PengRobinson

    data = GeneratedData.load(args.data)
    n = len(data)
    model, normalizer, checkpoint = load_checkpoint(args.model, device="cpu")
    entry = {"path": args.model, "model": model, "normalizer": normalizer, "checkpoint": checkpoint}
    print(f"[step2] loaded {args.model} ({n} test points)")

    pred = predict_batches(entry, data)
    true_domain = np.asarray(data.domain)
    pred_domain = np.asarray(pred["domain"])

    # -- 1. confusion matrix -------------------------------------------------
    cm = np.asarray(confusion_matrix(true_domain, pred_domain))
    per_class: dict[str, Any] = {}
    f1_values = []
    for d, name in enumerate(DOMAIN_NAMES):
        tp = cm[d][d]
        fn = sum(cm[d][j] for j in range(3) if j != d)
        fp = sum(cm[i][d] for i in range(3) if i != d)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_class[name] = {
            "n": int(tp + fn),
            "precision_percent": 100.0 * precision,
            "recall_percent": 100.0 * recall,
            "f1_percent": 100.0 * f1,
        }
    accuracy = float(np.trace(cm) / cm.sum()) if np.sum(cm) else 0.0

    # Where the errors sit: two-phase labels near the boundary, and their
    # proximity to the true boundary band.
    two = true_domain == 2
    err_any = pred_domain != true_domain
    beta = np.asarray(data.beta)
    band = two & ((beta < 0.15) | (beta > 0.85))
    err_two = err_any & two
    error_analysis = {
        "errors_total": int(err_any.sum()),
        "two_phase_errors": int(err_two.sum()),
        "two_phase_errors_near_boundary": int((err_two & band).sum()),
        "two_phase_band_n": int(band.sum()),
        "two_phase_band_error_rate_percent": float(100.0 * (err_two & band).sum() / max(band.sum(), 1)),
        "two_phase_interior_error_rate_percent": float(
            100.0 * (err_two & ~band).sum() / max((two & ~band).sum(), 1)
        ),
        "confidence_errors": {
            "median_confidence_correct": float(np.median(pred["domain_confidence"][~err_any])),
            "median_confidence_wrong": float(np.median(pred["domain_confidence"][err_any]))
            if err_any.any() else float("nan"),
        },
    }
    classifier = {
        "accuracy_percent": 100.0 * accuracy,
        "macro_f1_percent": 100.0 * float(np.mean(f1_values)),
        "per_class": per_class,
    }
    print(f"[step2] confusion matrix:\n{np.array(cm)}")
    print(f"[step2] accuracy {classifier['accuracy_percent']:.2f} %, macro-F1 {classifier['macro_f1_percent']:.2f} %")

    # -- 2. conditioning + convergence --------------------------------------
    conditioning: dict[str, Any] = {}
    if not args.skip_conditioning:
        print("[step2] computing Jacobian conditioning (exact and guess points) ...")
        started = time.perf_counter()
        rows = conditioning_table(
            PengRobinson(), np.asarray(data.T), np.asarray(data.P),
            np.asarray(data.z1), true_domain, np.asarray(pred["P"]), np.asarray(pred["T"]),
        )
        print(f"[step2] conditioning done in {time.perf_counter() - started:.0f} s")
        ok = np.array([bool(r["ok"]) for r in rows])
        ok_g = np.array([bool(r.get("ok_guess")) for r in rows])
        cond = np.array([r["true"]["cond"] if r["ok"] else np.nan for r in rows])
        cond_s = np.array([r["true"]["cond_scaled"] if r["ok"] else np.nan for r in rows])
        condg = np.array(
            [r["guess"]["cond"] if r.get("ok_guess") else np.nan for r in rows]
        )
        condg_s = np.array(
            [r["guess"]["cond_scaled"] if r.get("ok_guess") else np.nan for r in rows]
        )

        tasks = _build_tasks(data, pred, np.asarray(data.rho), np.asarray(data.e),
                             args.tol, args.max_iter, args.newton_budget)
        print(f"[step2] refining {len(tasks)} points (base run) with {args.workers} workers ...")
        started = time.perf_counter()
        base_runs = _refine(tasks, args.workers)
        print(f"[step2] base refinement done in {time.perf_counter() - started:.0f} s")
        conv = np.array([bool(r["converged"]) for r in base_runs])
        conv_first = np.array([bool(r.get("converged_first", False)) for r in base_runs])

        lc = np.log10(condg)          # conditioning at the Newton start
        lct = np.log10(cond)          # conditioning at the exact state
        finite = np.isfinite(lc)
        bands = []
        edges = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, None]
        for k in range(len(edges) - 1):
            lo, hi = edges[k], edges[k + 1]
            m = finite & (lc >= lo) & ((lc < hi) if hi is not None else True)
            if not m.any():
                continue
            bands.append({
                "lo": lo,
                "hi": hi,
                "n": int(m.sum()),
                "share_percent": float(100.0 * m.sum() / max(finite.sum(), 1)),
                "converged_percent": float(100.0 * conv[m].mean()),
                "converged_first_percent": float(100.0 * conv_first[m].mean()),
                "median_cond": float(np.median(condg[m])),
                "median_cond_scaled": float(np.median(condg_s[m])),
                "median_log10_cond": float(np.median(lc[m])),
                "median_log10_cond_scaled": float(np.median(np.log10(condg_s[m]))),
            })
        conditioning = {
            "n_ok": int(ok.sum()),
            "n_failed": int((~ok).sum()),
            "n_ok_guess": int(ok_g.sum()),
            "overall": {
                "n": int(finite.sum()),
                "median_cond": float(np.median(condg[finite])),
                "p90_cond": float(np.percentile(condg[finite], 90)),
                "median_log10_cond": float(np.median(lc[finite])),
                "median_cond_scaled": float(np.median(condg_s[finite])),
                "median_log10_cond_scaled": float(np.median(np.log10(condg_s[finite]))),
                "median_cond_true": float(np.median(cond[np.isfinite(cond)])),
                "median_log10_cond_true": float(np.median(lct[np.isfinite(lct)])),
                "median_cond_scaled_true": float(np.median(cond_s[np.isfinite(cond_s)])),
                "converged_percent": float(100.0 * conv[finite].mean()),
            },
            "bands": bands,
            "per_domain": {},
            "converged_vs_failed": {},
        }
        for d, name in enumerate(DOMAIN_NAMES):
            m = finite & (true_domain == d)
            if m.any():
                conditioning["per_domain"][name] = {
                    "n": int(m.sum()),
                    "median_cond": float(np.median(condg[m])),
                    "p90_cond": float(np.percentile(condg[m], 90)),
                    "median_log10_cond": float(np.median(lc[m])),
                    "median_cond_scaled": float(np.median(condg_s[m])),
                    "converged_percent": float(100.0 * conv[m].mean()),
                }
        for tag, mask in (("converged", finite & conv), ("failed", finite & ~conv)):
            conditioning["converged_vs_failed"][tag] = {
                "n": int(mask.sum()),
                "median_log10_cond": float(np.median(lc[mask])) if mask.any() else float("nan"),
                "median_log10_cond_scaled": float(np.median(np.log10(condg_s[mask])))
                if mask.any() else float("nan"),
            }
        # Spearman correlation between log10 kappa (at start) and convergence.
        try:
            from scipy.stats import spearmanr
            rho_corr = spearmanr(lc[finite], conv[finite].astype(float))
            conditioning["spearman_log10_cond_vs_converged"] = {
                "rho": float(rho_corr.statistic),
                "p": float(rho_corr.pvalue),
            }
        except Exception:  # noqa: BLE001
            pass
        per_point = {
            "log10_cond_guess": lc.tolist(),
            "log10_cond_true": lct.tolist(),
            "log10_cond_scaled_guess": np.log10(condg_s).tolist(),
            "domain": true_domain.tolist(),
            "converged": conv.tolist(),
            "converged_first": conv_first.tolist(),
        }
        with open(os.path.join(args.out, "conditioning_points.json"), "w", encoding="utf-8") as fh:
            json.dump(per_point, fh)
        base_summary = _refine_summary(base_runs, true_domain)
        print(f"[step2] base converged {base_summary['converged_final_percent']:.2f} %")

    # -- 3. noise robustness -------------------------------------------------
    noise: dict[str, Any] = {}
    if not args.skip_noise:
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(n, size=min(args.noise_n, n), replace=False))
        rho = np.asarray(data.rho)[idx]
        e = np.asarray(data.e)[idx]
        z1 = np.asarray(data.z1)[idx]
        td = true_domain[idx]
        cases = []
        for label, sigma in (("чистый вход", 0.0), (r"$\sigma=0.1$~\%", 1.0e-3), (r"$\sigma=1$~\%", 1.0e-2)):
            rho_i = rho * (1.0 + sigma * rng.standard_normal(rho.shape))
            e_i = e * (1.0 + sigma * rng.standard_normal(e.shape))
            pred_i = _predict_noisy(entry, rho_i, e_i, z1)
            # Build tasks on the perturbed subset (local indices, not global).
            tasks = [
                (
                    float(rho_i[j]),
                    float(e_i[j]),
                    float(z1[j]),
                    int(td[j]),
                    float(pred_i["P"][j]),
                    float(pred_i["T"][j]),
                    float(pred_i["beta"][j]),
                    int(pred_i["domain"][j]),
                    args.tol,
                    args.max_iter,
                    args.newton_budget,
                )
                for j in range(len(rho_i))
            ]
            print(f"[step2] noise {label}: refining {len(tasks)} points ...")
            started = time.perf_counter()
            runs = _refine(tasks, args.workers)
            print(f"[step2] noise {label}: done in {time.perf_counter() - started:.0f} s")
            conv = np.array([bool(r["converged"]) for r in runs])
            conf = np.array([bool(r.get("converged_first", False)) for r in runs])
            mae_P = float(np.mean(np.abs(pred_i["P"] - np.asarray(data.P)[idx])))
            mae_T = float(np.mean(np.abs(pred_i["T"] - np.asarray(data.T)[idx])))
            f_div_dom = []
            for d in range(3):
                m = td == d
                f_div_dom.append(
                    f"{100.0 * (1.0 - conv[m].mean()):.1f}" if m.any() else "---"
                )
            cases.append({
                "label": label,
                "sigma": sigma,
                "n": int(len(idx)),
                "accuracy_percent": float(100.0 * np.mean(pred_i["domain"] == td)),
                "mae_P_bar": mae_P / 1.0e5,
                "mae_T_K": mae_T,
                "converged_final_percent": float(100.0 * conv.mean()),
                "converged_first_percent": float(100.0 * conf.mean()),
                "f_div_by_domain": f_div_dom,
            })
            print(f"  acc {cases[-1]['accuracy_percent']:.2f} %, "
                  f"MAE P {cases[-1]['mae_P_bar']:.2f} bar, MAE T {cases[-1]['mae_T_K']:.2f} K, "
                  f"conv {cases[-1]['converged_final_percent']:.2f} %")
        noise = {
            "n": int(len(idx)),
            "seed": 0,
            "cases": cases,
            "converged_base_percent": cases[0]["converged_final_percent"],
        }

    summary: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": os.path.abspath(args.model),
        "data": os.path.abspath(args.data),
        "n": int(n),
        "classifier": classifier,
        "confusion": cm.tolist(),
        "error_analysis": error_analysis,
        "conditioning": conditioning,
        "noise": noise,
    }
    # Preserve sections produced by earlier runs when they were skipped here.
    prev_path = os.path.join(args.out, "diagnostics.json")
    if (args.skip_conditioning or args.skip_noise) and os.path.exists(prev_path):
        with open(prev_path, encoding="utf-8") as fh:
            prev = json.load(fh)
        if args.skip_conditioning and prev.get("conditioning"):
            summary["conditioning"] = prev["conditioning"]
        if args.skip_noise and prev.get("noise"):
            summary["noise"] = prev["noise"]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "diagnostics.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(args.out, "diagnostics_tables.tex"), "w", encoding="utf-8") as fh:
        fh.write(latex_tables(summary))
    print(f"[step2] saved {os.path.join(args.out, 'diagnostics.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
