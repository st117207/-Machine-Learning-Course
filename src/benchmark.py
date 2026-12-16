"""Benchmark of the PINN-CNNN against its ablation and the standalone Newton.

The script reproduces the structure of the benchmark section of Iben et al.
(2021):

Ablation study
    ``models/best.pt`` (PINN-CNNN, trained with the fugacity penalty) versus
    ``models/baseline_no_pinn.pt`` (baseline CNNN, ``lambda_pinn = 0``,
    otherwise identical architecture, seed and data).  Domain accuracy,
    regression errors overall, per domain and near the phase boundary, the
    fugacity residual of the raw network prediction and the first-guess
    divergence ratio.

Standalone Newton
    The classical cold-start Newton method (fixed initial guess in the middle
    of the parameter box, Table 2 of the paper) against the Neural-Newton
    initialisation on the same test points: divergence ratios ``f_div^1`` and
    ``f_div^2``, mean iteration counts, timings, the ratio-to-forward (RTF) and
    the memory footprint of the network weights.

Figures
    ``convergence_map.png``, ``pinn_vs_baseline_error.png`` and
    ``batch_inference_scaling.png`` are written to ``runs/plots/`` and copied
    to ``thesis/images/``.

All numbers are stored in ``runs/benchmark_results.json`` and the LaTeX tables
are printed at the end.

Usage::

    python src/benchmark.py                    # full experiment
    python src/benchmark.py --skip-grid        # skip the (P, T) convergence map
    python src/benchmark.py --max-points 64    # quick smoke test
    python src/benchmark.py --render-figures   # redraw figures from the JSON
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:  # package import
    from .dataset import (
        DOMAIN_LIQUID,
        DOMAIN_TWO_PHASE,
        DOMAIN_VAPOR,
        GeneratedData,
        ThermoDataset,
    )
    from .benchmark_tables import build_tables
    from .loss import DifferentiablePR
    from .neural_newton import refine_point
    from .train import load_checkpoint
except ImportError:  # script import
    from dataset import (
        DOMAIN_LIQUID,
        DOMAIN_TWO_PHASE,
        DOMAIN_VAPOR,
        GeneratedData,
        ThermoDataset,
    )
    from benchmark_tables import build_tables
    from loss import DifferentiablePR
    from neural_newton import refine_point
    from train import load_checkpoint

NEWTON_TOL = 1.0e-10
NEWTON_MAX_ITER = 30
DOMAIN_NAMES = ("liquid", "vapour", "two-phase")
BOUNDARY_BAND = 0.15


# ---------------------------------------------------------------------------
# Network evaluation
# ---------------------------------------------------------------------------


def load_models(paths: Sequence[str]) -> list[dict[str, Any]]:
    models = []
    for path in paths:
        model, normalizer, checkpoint = load_checkpoint(path, device="cpu")
        models.append(
            {
                "path": path,
                "model": model,
                "normalizer": normalizer,
                "checkpoint": checkpoint,
            }
        )
    return models


def predict_batches(
    entry: dict[str, Any],
    data: GeneratedData,
    batch_size: int = 4096,
) -> dict[str, np.ndarray]:
    """Network predictions for every point of ``data``, in physical units."""
    import torch

    normalizer = entry["normalizer"]
    inputs = normalizer.transform_inputs(data.rho, data.e, data.z1)
    tensor = torch.as_tensor(inputs, dtype=torch.float32)

    params_all: list[np.ndarray] = []
    proba_all: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(data), batch_size):
            params, logits = entry["model"](tensor[start : start + batch_size])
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


def _compact_predictions(prediction: dict[str, np.ndarray]) -> dict[str, list]:
    """Raw predictions stored with the results (float32 keeps the file small)."""
    return {
        name: np.asarray(prediction[name], dtype=np.float32).tolist()
        for name in ("P", "T", "beta", "domain")
    }


# ---------------------------------------------------------------------------
# Fugacity residual of the raw network prediction
# ---------------------------------------------------------------------------


def _ln_fugacity(
    eos: DifferentiablePR, T: float, P: float, x1: float, root: str
) -> np.ndarray:
    import torch

    with torch.no_grad():
        ln_phi = eos.ln_phi(
            torch.tensor([T], dtype=torch.float64),
            torch.tensor([P], dtype=torch.float64),
            torch.tensor([x1], dtype=torch.float64),
            root,
        ).numpy()[0]
    x1 = float(np.clip(x1, 1.0e-7, 1.0 - 1.0e-7))
    return np.log(np.array([x1, 1.0 - x1])) + ln_phi


_REAL_PR: Any = None


def _real_pr():
    global _REAL_PR
    if _REAL_PR is None:
        from eos_pr import PengRobinson

        _REAL_PR = PengRobinson()
    return _REAL_PR


def fugacity_task(args: tuple[Any, ...]) -> tuple[str, float]:
    """One point of the fugacity residual study.

    Returns ``(status, residual)`` with ``status`` in
    ``{"ok", "single_phase", "failed"}``.  ``args`` is
    ``(T, P, z1, x1, y1[, root_solver])``; the optional last element selects the
    compressibility-root solver (``"bracketed"`` by default).
    """
    root_solver = "bracketed"
    if len(args) == 6:
        T, P, z1, x1, y1, root_solver = args
    else:
        (T, P, z1, x1, y1) = args
    from eos_pr import COMPONENTS as _COMPONENTS  # noqa: F401  (import cost probe)
    eos = DifferentiablePR(root_solver=root_solver)
    pr = _real_pr()
    z = np.array([z1, 1.0 - z1])
    if not (np.isfinite(P) and np.isfinite(T) and P > 0.0 and T > 0.0):
        return "failed", math.nan
    try:
        state = pr.flash(T, P, z)
    except Exception:  # noqa: BLE001
        return "failed", math.nan
    if state.domain != DOMAIN_TWO_PHASE:
        return "single_phase", math.nan
    try:
        lnfL = _ln_fugacity(eos, T, P, x1, "liquid")
        lnfV = _ln_fugacity(eos, T, P, y1, "vapour")
    except Exception:  # noqa: BLE001
        return "failed", math.nan
    return "ok", float(np.max(np.abs(lnfL - lnfV)))


def fugacity_residual(
    prediction: dict[str, np.ndarray],
    data: GeneratedData,
    workers: int,
    pool: Any,
    root_solver: str = "bracketed",
) -> dict[str, Any]:
    """Equilibrium residual of the raw prediction at the true compositions.

    The equilibrium phase compositions ``x1`` and ``y1`` are taken from the
    exact dataset labels (teacher forcing, as in the physics loss), so the
    residual measures exactly what the physics penalty sees: the consistency of
    the predicted ``(P, T)`` with the vapour-liquid equilibrium.  A tiny value
    on the true state is checked separately and reported as a reference.
    ``root_solver`` selects the compressibility-root solver (``"bracketed"``
    default; ``"legacy"`` reproduces the historical p90 = 3.111).
    """
    two_phase = np.where(data.domain == DOMAIN_TWO_PHASE)[0]
    tasks = [
        (
            float(prediction["T"][i]),
            float(prediction["P"][i]),
            float(data.z1[i]),
            float(data.x1[i]),
            float(data.y1[i]),
            root_solver,
        )
        for i in two_phase
    ]
    if workers <= 1:
        pairs = [fugacity_task(task) for task in tasks]
    else:
        pairs = pool.map(fugacity_task, tasks, chunksize=32)

    status = np.array([p[0] for p in pairs], dtype=object)
    residual = np.array([p[1] for p in pairs], dtype=float)
    ok = status == "ok"

    # Reference: residual evaluated at the exact solution.
    ref_tasks = [
        (float(data.T[i]), float(data.P[i]), float(data.z1[i]),
         float(data.x1[i]), float(data.y1[i]), root_solver)
        for i in two_phase[:50]
    ]
    ref_status, ref_residual = zip(*[fugacity_task(t) for t in ref_tasks]) if ref_tasks else ([], [])
    reference = [
        r for s, r in zip(ref_status, ref_residual)
        if s == "ok" and math.isfinite(r)
    ]

    def _summary(values: np.ndarray) -> dict[str, Any]:
        values = values[np.isfinite(values)]
        if values.size == 0:
            return {"n": 0}
        return {
            "n": int(values.size),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)),
            "p99": float(np.percentile(values, 99)),
            "max": float(np.max(values)),
        }

    return {
        "indices": [int(i) for i in two_phase],
        "n_two_phase": int(two_phase.size),
        "valid": int(ok.sum()),
        "valid_percent": 100.0 * float(ok.mean()) if ok.size else None,
        "out_of_two_phase": int(np.sum(status == "single_phase")),
        "failed": int(np.sum(status == "failed")),
        "residual": _summary(residual[ok]),
        "residual_at_exact_solution": _summary(np.asarray(reference, dtype=float)),
        "raw": {"status": status.tolist(), "residual": residual.tolist()},
    }


# ---------------------------------------------------------------------------
# Regression metrics
# ---------------------------------------------------------------------------


def boundary_mask(beta: np.ndarray) -> np.ndarray:
    """Points with ``0 < beta < 0.15`` or ``0.85 < beta < 1``."""
    return ((beta > 0.0) & (beta < BOUNDARY_BAND)) | (
        (beta > 1.0 - BOUNDARY_BAND) & (beta < 1.0)
    )


def _mae(values: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(values - target))) if values.size else float("nan")


def regression_metrics(
    prediction: dict[str, np.ndarray], data: GeneratedData
) -> dict[str, Any]:
    correct = prediction["domain"] == data.domain
    confusion = np.zeros((3, 3), dtype=int)
    for true, pred in zip(data.domain, prediction["domain"]):
        confusion[int(true), int(pred)] += 1

    def block(mask: np.ndarray) -> dict[str, Any]:
        if not mask.any():
            return {"n": 0}
        return {
            "n": int(mask.sum()),
            "domain_accuracy_percent": 100.0 * float(np.mean(correct[mask])),
            "mae_P_Pa": _mae(prediction["P"][mask], data.P[mask]),
            "mae_P_bar": _mae(prediction["P"][mask], data.P[mask]) / 1.0e5,
            "mae_T_K": _mae(prediction["T"][mask], data.T[mask]),
            "mae_beta": _mae(prediction["beta"][mask], data.beta[mask]),
            "mapE_P_percent": float(
                100.0
                * np.mean(np.abs(prediction["P"][mask] - data.P[mask]) / data.P[mask])
            ),
        }

    near = boundary_mask(data.beta) & (data.domain == DOMAIN_TWO_PHASE)
    everything = np.ones(len(data), dtype=bool)
    return {
        "domain_accuracy_percent": 100.0 * float(np.mean(correct)),
        "confusion_matrix": confusion.tolist(),
        "overall": block(everything),
        "liquid": block(data.domain == DOMAIN_LIQUID),
        "vapour": block(data.domain == DOMAIN_VAPOR),
        "two_phase": block(data.domain == DOMAIN_TWO_PHASE),
        "near_boundary": block(near),
    }


# ---------------------------------------------------------------------------
# Standalone Newton and Neural-Newton on the test set
# ---------------------------------------------------------------------------


def fixed_start(data: GeneratedData) -> tuple[float, float]:
    """Cold start in the middle of the parameter box (Table 2 of the paper)."""
    P0 = math.sqrt(data.config.P_min * data.config.P_max)
    T0 = 0.5 * (data.config.T_min + data.config.T_max)
    return float(P0), float(T0)


def standalone_newton_task(args: tuple[Any, ...]) -> dict[str, Any]:
    """SN with a fixed cold start: first attempt and the domain retries.

    The classical method starts from the same point for every test point (the
    centre of the parameter box, Table 2 of the paper).  Its first attempt uses
    the phase domain of that start; if it diverges, the remaining domain
    implementations are tried in turn, exactly like the CNNN domain retry.
    ``converged_first`` refers to the first attempt with the cold-start domain,
    ``converged_final`` to the best result after all retries.

    A converged state is accepted only if the phase at the solution matches the
    true phase of the test point: Newton started in the single-phase branch can
    otherwise converge to a spurious single-phase state with the same
    ``(rho, e)``, which is not a valid inversion.
    """
    (rho, energy, z1, true_domain, P0, T0, tol, max_iter, budget,
     *extra) = args
    # Deterministic work limits (flash calls / inner iterations).  The
    # ``budget`` field is a CPU-time emergency fuse only; it never decides
    # convergence.
    max_flash_calls = (
        int(extra[0]) if len(extra) > 0 and extra[0] is not None
        else None
    )
    max_inner_iter = (
        int(extra[1]) if len(extra) > 1 and extra[1] is not None
        else None
    )
    from eos_pr import FlashCounter

    pr = _real_pr()
    counter = FlashCounter()
    pr.counter = counter
    pr.max_flash_calls = None
    pr.max_inner_iter = max_inner_iter
    z = np.array([z1, 1.0 - z1])
    start = time.perf_counter()
    # Shares of the deterministic flash budget per attempt: first attempt gets
    # 60 %, each retry gets up to 50 % of the total, mirroring the NN split.

    def _cap(share: float) -> int | None:
        if max_flash_calls is None:
            return None
        remaining_total = max_flash_calls - counter.flash_calls
        if remaining_total <= 0:
            return counter.flash_calls
        allowed = max(1, int(round(share * max_flash_calls)))
        return counter.flash_calls + min(remaining_total, allowed)

    def attempt(domain: int, share: float = 0.60) -> dict[str, Any]:
        # Re-arm the counter for every attempt (it is detached during the
        # validation flash so validation never consumes the work budget).
        pr.counter = counter
        pr.max_inner_iter = max_inner_iter
        pr.max_flash_calls = _cap(share)
        try:
            if domain == DOMAIN_TWO_PHASE:
                result = pr.invert_two_phase_pt(
                    rho, energy, z, P0, T0, tol=tol, max_iter=max_iter,
                    time_budget=budget,
                )
            else:
                result = pr.invert_single_phase(
                    rho, energy, z, P0, T0, tol=tol, max_iter=max_iter
                )
            residual_ok = bool(result.converged and result.residual < tol)
            domain_ok = int(result.domain) == int(true_domain)
            # The validation flash must not consume the deterministic budget.
            pr.counter = None
            pr.max_flash_calls = None
            pr.max_inner_iter = None
            valid = residual_ok and domain_ok and _solution_is_valid(
                pr, rho, energy, result.P, result.T, z, true_domain, tol
            )
            return {
                "domain": int(domain),
                "solution_domain": int(result.domain),
                "converged": valid,
                "residual_ok": residual_ok,
                "iterations": int(result.iterations) if valid else 0,
            }
        except Exception:  # noqa: BLE001
            return {"domain": int(domain), "converged": False, "iterations": 0}

    # The cold-start domain probe must not consume the per-point work budget.
    pr.counter = None
    pr.max_flash_calls = None
    try:
        start_hint = int(pr.flash(T0, P0, z).domain)
        start_domain = attempt(start_hint)
    except Exception:  # noqa: BLE001
        start_domain = {"domain": DOMAIN_LIQUID, "converged": False, "iterations": 0}

    final = start_domain
    if not start_domain["converged"]:
        for domain in (DOMAIN_TWO_PHASE, DOMAIN_LIQUID, DOMAIN_VAPOR):
            if domain == start_domain["domain"]:
                continue
            record = attempt(domain, share=0.50)
            final = record
            if record["converged"]:
                break
    elapsed = time.perf_counter() - start
    emergency_hits = int(counter.emergency_hits)
    usage = {
        "flash_calls": int(counter.flash_calls),
        "inner_iter": int(counter.inner_iter),
        "emergency_hits": emergency_hits,
    }
    # Detach so the shared EOS object is not left armed.
    pr.counter = None
    pr.max_flash_calls = None
    pr.max_inner_iter = None
    out = {
        "converged_first": bool(start_domain["converged"]),
        "converged_final": bool(final["converged"]),
        "iterations_first": int(start_domain["iterations"]),
        "iterations_final": int(final["iterations"]) if final["converged"] else 0,
        "elapsed": elapsed,
        "stop_reason": (
            "emergency_fuse" if emergency_hits > 0
            else ("converged" if final["converged"] else "iteration_limit")
        ),
    }
    out.update(usage)
    return out


def neural_newton_task(args: tuple[Any, ...]) -> dict[str, Any]:
    """Neural-Newton with the raw network prediction as the first guess."""
    (rho, energy, z1, true_domain, P0, T0, beta0, domain, tol, max_iter,
     budget, *extra) = args
    start = time.perf_counter()
    result = refine_point(
        (rho, energy, z1, P0, T0, beta0, domain, tol, max_iter, budget, *extra)
    )
    result["elapsed"] = time.perf_counter() - start
    domain_ok = int(result["domain"]) == int(true_domain)
    result["domain_ok"] = domain_ok
    if result["converged"]:
        pr = _real_pr()
        # The validation flash must not consume the deterministic flash budget
        # of the solver: detach any counter left armed on the shared EOS object.
        pr.counter = None
        pr.max_flash_calls = None
        pr.max_inner_iter = None
        result["solution_ok"] = _solution_is_valid(
            pr, rho, energy, result["P"], result["T"],
            np.array([z1, 1.0 - z1]), true_domain, tol,
        )
    else:
        result["solution_ok"] = False
    result["converged_first"] = bool(
        result["converged"] and result["fallback"] is None
        and result["solution_ok"]
    )
    # A solution in the wrong phase (or a spurious root) is a failure.
    result["converged"] = bool(result["converged"] and result["solution_ok"])
    # Normalise the iteration keys to the SN convention: the number of
    # iterations of the attempt that produced the final state.
    result["iterations_first"] = int(result["iterations"])
    result["iterations_final"] = int(result["iterations"])
    return result


def _solution_is_valid(
    pr: Any,
    rho: float,
    energy: float,
    P: float,
    T: float,
    z: np.ndarray,
    true_domain: int,
    tol: float,
) -> bool:
    """Check a candidate ``(P, T)`` against the data through the forward flash.

    A Newton formulation can converge to a state with the right ``(rho, e)``
    but the wrong phase, or to a metastable single-phase root that happens to
    share ``(rho, e)`` with a two-phase mixture.  Re-evaluating the *exact*
    forward flash at the candidate state is the only formulation-independent
    test of a valid inversion.
    """
    if not (np.isfinite(P) and np.isfinite(T) and P > 0.0 and T > 0.0):
        return False
    try:
        state = pr.flash(float(T), float(P), z)
    except Exception:  # noqa: BLE001
        return False
    if not state.success or int(state.domain) != int(true_domain):
        return False
    d_rho = abs(float(state.rho) - rho) / max(abs(rho), 1.0)
    d_e = abs(float(state.e) - energy) / max(abs(energy), 1.0)
    return bool(max(d_rho, d_e) < max(tol, 1.0e-8))


def _forward_task(args: tuple[Any, ...]) -> float:
    """RTF denominator: one forward flash at the true state."""
    (P, T, z1) = args
    pr = _real_pr()
    start = time.perf_counter()
    pr.flash(T, P, np.array([z1, 1.0 - z1]))
    return time.perf_counter() - start


def _ratio_to_forward(
    elapsed: np.ndarray, forward: np.ndarray, converged: np.ndarray
) -> float:
    mask = converged & np.isfinite(elapsed) & (forward > 0.0)
    if not mask.any():
        return float("nan")
    return float(np.mean(elapsed[mask] / forward[mask]))


def per_domain_summary(
    runs: list[dict[str, Any]],
    data: GeneratedData,
    forward: np.ndarray,
    key_final: str = "converged",
) -> dict[str, Any]:
    """Divergence ratio, iterations and RTF restricted to one true domain."""
    out: dict[str, Any] = {}
    forward_mean = float(np.mean(forward))
    for domain, name in zip(
        (DOMAIN_LIQUID, DOMAIN_VAPOR, DOMAIN_TWO_PHASE), DOMAIN_NAMES
    ):
        mask = data.domain == domain
        subset = [r for r, m in zip(runs, mask) if m]
        if not subset:
            continue
        first = np.array([bool(r["converged_first"]) for r in subset])
        final = np.array([bool(r[key_final]) for r in subset])
        iterations = np.array(
            [r.get("iterations_final", r.get("iterations", 0)) for r in subset],
            dtype=float,
        )
        elapsed = np.array([r["elapsed"] for r in subset], dtype=float)
        out[name] = {
            "n": int(len(subset)),
            "f_div_1_percent": 100.0 * float(np.mean(~first)),
            "f_div_2_percent": 100.0 * float(np.mean(~final)),
            "mean_iterations_converged": (
                float(np.mean(iterations[final])) if final.any() else None
            ),
            "mean_elapsed_ms": 1000.0 * float(np.mean(elapsed)),
            "rtf": _ratio_to_forward(
                elapsed, np.full(elapsed.shape, forward_mean), final
            ),
        }
    return out


def _newton_by_true_domain(
    newton: dict[str, Any], data: GeneratedData
) -> dict[str, Any]:
    """Divergence ratios and timings of SN and NN per *true* phase domain.

    The Neural-Newton branch is chosen from the network's predicted domain, so
    the cost of a point depends on whether the network already knows the phase;
    splitting the statistics by the true domain shows where the time is spent.
    """
    out: dict[str, Any] = {}
    for key in ("standalone_newton", "neural_newton"):
        branch = newton.get(key)
        per_point = branch.get("per_point") if branch else None
        if not per_point:
            continue
        first = np.asarray(per_point["converged_first"], dtype=bool)
        final = np.asarray(per_point["converged_final"], dtype=bool)
        elapsed = np.asarray(per_point["elapsed"], dtype=float)
        iterations = np.asarray(per_point["iterations"], dtype=float)
        block: dict[str, Any] = {}
        for domain, name in zip(
            (DOMAIN_LIQUID, DOMAIN_VAPOR, DOMAIN_TWO_PHASE), DOMAIN_NAMES
        ):
            mask = data.domain == domain
            if not mask.any():
                continue
            block[name] = {
                "n": int(mask.sum()),
                "f_div_1_percent": 100.0 * float(np.mean(~first[mask])),
                "f_div_2_percent": 100.0 * float(np.mean(~final[mask])),
                "median_elapsed_ms": 1000.0 * float(np.median(elapsed[mask])),
                "mean_elapsed_ms": 1000.0 * float(np.mean(elapsed[mask])),
                "mean_iterations_converged": (
                    float(np.mean(iterations[mask & final]))
                    if (mask & final).any()
                    else None
                ),
            }
        out[key] = block
    return out


def iteration_study(
    tasks_sn: list[tuple[Any, ...]] | None,
    tasks_nn: list[tuple[Any, ...]],
    tasks_fwd: list[tuple[Any, ...]],
    data: GeneratedData,
    workers: int,
    repeats: int,
    budget: float,
    tasks_nn_baseline: list[tuple[Any, ...]] | None = None,
) -> dict[str, Any]:
    """Run SN and NN on the test points and derive the RTF statistics.

    ``tasks_sn=None`` skips the standalone-Newton block (``--nn-only``); the
    ``standalone_newton`` entry of the result is then ``None``.
    ``tasks_nn_baseline`` optionally runs the same Neural-Newton refinement
    from the *baseline* network prediction; only its first-guess divergence
    ratio is used (the ablation ``f_div^1`` column).
    """
    pool = mp.get_context("spawn").Pool(workers) if workers > 1 else None
    try:
        if pool is None:
            sn = (
                [standalone_newton_task(t) for t in tasks_sn]
                if tasks_sn is not None
                else None
            )
            nn = [neural_newton_task(t) for t in tasks_nn]
            nn_base = (
                [neural_newton_task(t) for t in tasks_nn_baseline]
                if tasks_nn_baseline is not None
                else None
            )
        else:
            sn = (
                pool.map(standalone_newton_task, tasks_sn, chunksize=1)
                if tasks_sn is not None
                else None
            )
            nn = pool.map(neural_newton_task, tasks_nn, chunksize=1)
            nn_base = (
                pool.map(neural_newton_task, tasks_nn_baseline, chunksize=1)
                if tasks_nn_baseline is not None
                else None
            )

        forward_samples = []
        for _ in range(repeats):
            if pool is None:
                forward_samples.extend(_forward_task(t) for t in tasks_fwd)
            else:
                forward_samples.extend(pool.map(_forward_task, tasks_fwd, chunksize=8))
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    forward = np.asarray(forward_samples, dtype=float)
    # The median is far more robust than the mean: a few stability tests near
    # the critical region can take an order of magnitude longer.
    forward_mean = float(np.median(forward))

    def summarize(
        runs: list[dict[str, Any]], uses_final: bool
    ) -> dict[str, Any]:
        first = np.array([bool(r["converged_first"]) for r in runs])
        final = np.array(
            [
                bool(r["converged_final"])
                if uses_final
                else bool(r["converged"])
                for r in runs
            ]
        )
        iters_final = np.array([r["iterations_final"] for r in runs], dtype=float)
        iters_first = np.array([r["iterations_first"] for r in runs], dtype=float)
        elapsed = np.array([r["elapsed"] for r in runs], dtype=float)
        # Deterministic work-limit stops: a point whose flash-call budget was
        # exhausted (or the CPU emergency fuse fired) is counted here.  This
        # replaces the former wall-clock "timed out" statistic, which was
        # machine dependent.
        work_limit_stops = np.array(
            [
                r.get("stop_reason") in ("flash_limit", "emergency_fuse")
                for r in runs
            ]
        )
        emergency_hits = sum(
            int(r.get("emergency_hits", 0) or 0) for r in runs
        )
        # Timing statistics are reported over successful inversions only: a
        # point that burns the whole per-point budget would otherwise dominate
        # the mean and make the RTF meaningless.
        success_time = elapsed[final] if final.any() else np.array([math.nan])
        return {
            "n": int(len(runs)),
            "f_div_1_percent": 100.0 * float(np.mean(~first)),
            "f_div_2_percent": 100.0 * float(np.mean(~final)),
            "converged_first": int(first.sum()),
            "converged_final": int(final.sum()),
            "flash_limit_percent": 100.0 * float(np.mean(work_limit_stops)),
            "flash_limit_points": int(work_limit_stops.sum()),
            "emergency_hits": int(emergency_hits),
            "mean_iterations_converged": float(np.mean(iters_final[final]))
            if final.any()
            else None,
            "mean_iterations_first": float(np.mean(iters_first[first]))
            if first.any()
            else None,
            "mean_elapsed_ms": 1000.0 * float(np.nanmean(success_time)),
            "median_elapsed_ms": 1000.0 * float(np.nanmedian(success_time)),
            "total_elapsed_seconds": float(np.sum(elapsed)),
            "rtf": _ratio_to_forward(
                elapsed, np.full(elapsed.shape, forward_mean), final
            ),
            "per_point": {
                "converged_first": first.tolist(),
                "converged_final": final.tolist(),
                "iterations": iters_final.tolist(),
                "iterations_first": iters_first.tolist(),
                "elapsed": elapsed.tolist(),
            },
        }

    if tasks_sn is not None:
        sn_report = summarize(sn, uses_final=True)
        sn_report["by_true_domain"] = per_domain_summary(
            sn, data, forward, "converged_final"
        )
    else:
        sn_report = None
    nn_report = summarize(nn, uses_final=False)
    nn_report["by_true_domain"] = per_domain_summary(nn, data, forward, "converged")
    result = {
        "standalone_newton": sn_report,
        "sn_skipped": tasks_sn is None,
        "neural_newton": nn_report,
        "forward": {
            "n_measurements": int(forward.size),
            # ``seconds`` is the reference used for RTF (median, robust).
            "seconds": forward_mean,
            "mean_seconds": float(np.mean(forward)),
            "median_seconds": float(np.median(forward)),
            "std_seconds": float(np.std(forward)),
        },
    }
    if nn_base is not None:
        base_report = summarize(nn_base, uses_final=False)
        result["neural_newton_baseline"] = base_report
    return result


# ---------------------------------------------------------------------------
# Inference timing (Figure 8 analogue)
# ---------------------------------------------------------------------------


def measure_inference(
    entry: dict[str, Any],
    batch_sizes: Sequence[int],
    repeats: int = 5,
    collect_single: bool = True,
) -> dict[str, Any]:
    """Forward-pass time of one network for several batch sizes.

    ``collect_single`` collects the per-call times of the ``N = 1`` case; it is
    enabled for a single network only, because the timer resolution is too
    coarse to pool the samples of several networks.
    """
    import torch

    normalizer = entry["normalizer"]
    rng = np.random.default_rng(2024)
    rho = np.exp(rng.uniform(-1.0, 4.0, size=max(batch_sizes)))
    energy = rng.uniform(-3.0e5, 3.0e5, size=max(batch_sizes))
    z1 = rng.uniform(0.05, 0.95, size=max(batch_sizes))
    inputs = normalizer.transform_inputs(rho, energy, z1)

    model = entry["model"]
    rows = []
    single_samples: list[float] = []
    for size in batch_sizes:
        tensor = torch.as_tensor(inputs[:size], dtype=torch.float32)
        with torch.no_grad():
            for _ in range(2):  # warm-up
                model(tensor)
            samples = []
            for _ in range(repeats):
                start = time.perf_counter()
                model(tensor)
                samples.append(time.perf_counter() - start)
        samples = np.asarray(samples)
        if size == 1 and collect_single:
            # ``N = 1`` costs ~100 us, close to the ~1 us timer resolution, so
            # many more repetitions are needed for a stable median.
            with torch.no_grad():
                extra = []
                for _ in range(max(repeats, 200)):
                    start = time.perf_counter()
                    model(tensor)
                    extra.append(time.perf_counter() - start)
            single_samples = extra
        rows.append(
            {
                "batch_size": int(size),
                "mean_seconds": float(np.mean(samples)),
                "median_seconds": float(np.median(samples)),
                "per_point_ms": 1000.0 * float(np.mean(samples)) / size,
            }
        )
    if single_samples:
        single_point_seconds = float(np.median(np.asarray(single_samples)))
    else:
        single_point_seconds = float(
            next(r["median_seconds"] for r in rows if r["batch_size"] == 1)
        )
    return {
        "batch_sizes": rows,
        "single_point_seconds": single_point_seconds,
    }


def weight_memory(entry: dict[str, Any]) -> dict[str, Any]:
    """Weights of the network and the equivalent size of a lookup table."""
    state = entry["checkpoint"]["model_state_dict"]
    total_elements = int(sum(t.numel() for t in state.values() if t.is_floating_point()))
    # Linear layers only: trunk, regression head, classification head.
    float_bytes = int(sum(t.numel() * t.element_size() for t in state.values()))
    return {
        "n_parameters": total_elements,
        "float32_bytes": float_bytes,
        "float32_kib": float_bytes / 1024.0,
    }


def lookup_memory(data: GeneratedData, resolution: int) -> dict[str, Any]:
    """Memory of a dense (log P, T, z) lookup table of the same resolution.

    The network is a compression of the tabulated inverse map
    ``(rho, e, z1) -> (P, T, beta)``.  The table needs ``resolution^3`` entries
    with the two physically stored fields ``(rho, e)`` as float32; the network
    stores its weights once.
    """
    entries = int(resolution) ** 3
    bytes_needed = entries * 2 * 4  # (rho, e) as float32
    return {
        "resolution": int(resolution),
        "entries": entries,
        "float32_bytes": bytes_needed,
        "float32_kib": bytes_needed / 1024.0,
        "float32_mib": bytes_needed / 1024.0**2,
    }


# ---------------------------------------------------------------------------
# Convergence map on a regular (P, T) grid, z1 = 0.7 (Figure 7 analogue)
# ---------------------------------------------------------------------------


_MAP_PR: Any = None


def _map_model():
    global _MAP_PR
    if _MAP_PR is None:
        from eos_pr import PengRobinson

        _MAP_PR = PengRobinson()
    return _MAP_PR


def convergence_map_task(args: tuple[Any, ...]) -> tuple[int, int, int, int]:
    """One grid cell.

    Returns ``(true_domain, sn_iterations, nn_iterations, sn_solution_domain)``
    with ``-1`` marking a failure (divergence, wrong phase or timeout).
    """
    (z1, P, T, start_P, start_T, nn_P, nn_T, nn_beta, nn_domain,
     tol, max_iter, budget) = args
    z = np.array([z1, 1.0 - z1])
    pr = _map_model()
    try:
        state = pr.flash(T, P, z)
    except Exception:  # noqa: BLE001
        return -1, -1, -1, -1
    true_domain = int(state.domain)

    # --- Standalone Newton from the fixed cold start ---------------------
    # The formulation is chosen from the phase of the cold start (the same for
    # every test point), not from the true phase of the cell.
    sn_iters = -1
    sn_domain = -1
    try:
        hint = int(pr.flash(start_T, start_P, z).domain)
        if hint == DOMAIN_TWO_PHASE:
            result = pr.invert_two_phase_pt(
                state.rho, state.e, z, start_P, start_T, tol=tol,
                max_iter=max_iter, time_budget=budget,
            )
        else:
            result = pr.invert_single_phase(
                state.rho, state.e, z, start_P, start_T, tol=tol,
                max_iter=max_iter,
            )
        pr.counter = None
        pr.max_flash_calls = None
        pr.max_inner_iter = None
        if (
            result.converged
            and result.residual < tol
            and int(result.domain) == true_domain
            and _solution_is_valid(
                pr, state.rho, state.e, result.P, result.T, z, true_domain, tol
            )
        ):
            sn_iters, sn_domain = int(result.iterations), int(result.domain)
    except Exception:  # noqa: BLE001
        sn_iters = -1

    # --- Neural-Newton from the network prediction ------------------------
    nn_iters = -1
    try:
        result = refine_point(
            (state.rho, state.e, z1, nn_P, nn_T, nn_beta, nn_domain, tol,
             max_iter, budget)
        )
        if (
            result["converged"]
            and int(result["domain"]) == true_domain
            and _solution_is_valid(
                pr, state.rho, state.e, result["P"], result["T"], z,
                true_domain, tol,
            )
        ):
            nn_iters = int(result["iterations"])
    except Exception:  # noqa: BLE001
        nn_iters = -1
    return true_domain, sn_iters, nn_iters, sn_domain


def build_convergence_map(
    args: argparse.Namespace,
    entry: dict[str, Any],
    data: GeneratedData,
) -> dict[str, Any]:
    """Regular (log P, T) grid at ``z1``: SN iterations and NN iterations.

    The network predicts ``(P, T, beta, domain)`` for every cell in one batched
    forward pass; each cell is then inverted twice: once by the Standalone
    Newton from the fixed cold start and once by Neural-Newton from the
    prediction.  The exact forward flash is computed in the workers, so the
    grid construction itself is cheap.
    """
    log_p = np.linspace(
        math.log10(data.config.P_min), math.log10(data.config.P_max), args.grid_np
    )
    temperatures = np.linspace(
        data.config.T_min, data.config.T_max, args.grid_nt
    )
    P0, T0 = fixed_start(data)
    z1 = float(args.grid_z1)

    log_p_mesh, T_mesh = np.meshgrid(log_p, temperatures, indexing="ij")
    P_values = (10.0**log_p_mesh).ravel()
    T_values = T_mesh.ravel()
    z_values = np.full(P_values.size, z1)

    # The network only needs the thermodynamic inputs; for each grid cell the
    # exact equilibrium state (rho, e) is obtained from the forward flash, so
    # the network guess is the one it would give for a real sample.
    normalizer = entry["normalizer"]
    z = np.array([z1, 1.0 - z1])
    pr = _map_model()
    rho = np.empty(P_values.size)
    energy = np.empty(P_values.size)
    for index, (pressure, temperature) in enumerate(zip(P_values, T_values)):
        state = pr.flash(float(temperature), float(pressure), z)
        rho[index], energy[index] = state.rho, state.e

    import torch

    inputs = torch.as_tensor(
        normalizer.transform_inputs(rho, energy, z_values), dtype=torch.float32
    )
    with torch.no_grad():
        params, logits = entry["model"](inputs)
    nn_P, nn_T, nn_beta = normalizer.inverse_targets(params.numpy())
    nn_domain = logits.argmax(dim=1).numpy()

    tasks = [
        (
            z1,
            float(P_values[i]),
            float(T_values[i]),
            P0,
            T0,
            float(nn_P[i]),
            float(nn_T[i]),
            float(np.clip(nn_beta[i], 1e-6, 1.0 - 1e-6)),
            int(nn_domain[i]),
            args.tol,
            args.max_iter,
            args.grid_budget,
        )
        for i in range(P_values.size)
    ]
    workers = max(1, args.workers)
    grid_start = time.perf_counter()
    if workers > 1:
        with mp.get_context("spawn").Pool(workers) as pool:
            outcomes = pool.map(convergence_map_task, tasks, chunksize=1)
    else:
        outcomes = [convergence_map_task(task) for task in tasks]
    print(
        f"[benchmark] convergence map: {len(tasks)} cells in "
        f"{time.perf_counter() - grid_start:.1f} s"
    )

    true_domain = np.array([o[0] for o in outcomes], dtype=int)
    sn = np.array([o[1] for o in outcomes], dtype=int)
    nn = np.array([o[2] for o in outcomes], dtype=int)
    shape = (log_p.size, temperatures.size)
    grid = {
        "logP": log_p.tolist(),
        "T": temperatures.tolist(),
        "true": true_domain.reshape(shape).tolist(),
        "sn": sn.reshape(shape).tolist(),
        "nn": nn.reshape(shape).tolist(),
        "sn_f_div_percent": 100.0 * float(np.mean(sn < 0)),
        "nn_f_div_percent": 100.0 * float(np.mean(nn < 0)),
        "sn_mean_iterations": float(np.mean(sn[sn >= 0])) if (sn >= 0).any() else None,
        "nn_mean_iterations": float(np.mean(nn[nn >= 0])) if (nn >= 0).any() else None,
    }
    return grid


# ---------------------------------------------------------------------------
# LaTeX tables
# ---------------------------------------------------------------------------


def _fmt(value: Any, spec: str, missing: str = "---") -> str:
    """Format a number for LaTeX, printing ``---`` for missing values."""
    if value is None:
        return missing
    try:
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            return missing
    except (TypeError, ValueError):
        pass
    return format(value, spec)


def latex_tables(results: dict[str, Any]) -> dict[str, str]:
    """Build the LaTeX tables (booktabs) from the benchmark dictionary."""
    return build_tables(results)


# ---------------------------------------------------------------------------


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "DejaVu Serif",
                "Times New Roman",
                "Liberation Serif",
            ],
            "mathtext.fontset": "dejavuserif",
            "font.size": 9.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.5,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )
    return plt


def _cell_edges(centres: np.ndarray) -> np.ndarray:
    """Cell edges for ``shading="auto"`` pcolormesh coordinates."""
    centres = np.asarray(centres, dtype=float)
    edges = np.empty(centres.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (centres[:-1] + centres[1:])
    edges[0] = centres[0] - 0.5 * (centres[1] - centres[0])
    edges[-1] = centres[-1] + 0.5 * (centres[-1] - centres[-2])
    return edges


def plot_convergence_map(
    grid: dict[str, Any],
    path: str,
    title: str,
    cold_start: tuple[float, float] | None = None,
) -> None:
    """Two-panel iteration map of SN (cold start) and NN, like Figure 7."""
    from matplotlib.colors import BoundaryNorm
    from matplotlib.ticker import MaxNLocator

    plt = _style()
    logP = np.asarray(grid["logP"])
    T = np.asarray(grid["T"])
    sn = np.asarray(grid["sn"], dtype=float)
    nn = np.asarray(grid["nn"], dtype=float)
    true_domain = np.asarray(grid["true"], dtype=int)

    both = np.concatenate([sn[sn >= 0], nn[nn >= 0]])
    vmax = int(max(1, np.ceil(np.percentile(both, 98)))) if both.size else 10
    bounds = np.arange(0, vmax + 2)
    cmap = plt.get_cmap("viridis", len(bounds) - 1)
    norm = BoundaryNorm(bounds, cmap.N)

    # The phase envelope is drawn as a boundary of the true two-phase region.
    two_phase = (true_domain == DOMAIN_TWO_PHASE).astype(float)

    fig, axes = plt.subplots(
        1, 2, figsize=(10.0, 4.2), sharey=True, constrained_layout=True
    )
    for axis, values, panel_title in zip(
        axes,
        (sn, nn),
        (
            "Standalone Newton, фиксированный холодный старт",
            "Neural-Newton, начальное приближение PINN-Neural-Newton",
        ),
    ):
        shown = np.ma.masked_less(values, 0.0)
        image = axis.pcolormesh(
            logP, T, shown, cmap=cmap, norm=norm, shading="auto", rasterized=True
        )
        # Diverged cells are drawn as hatched rectangles aligned with the
        # pcolormesh cells (contourf would treat the centres as nodes and
        # leave misaligned slivers).
        diverged = values < 0
        if diverged.any():
            from matplotlib.patches import Rectangle

            x_edges = _cell_edges(logP)
            y_edges = _cell_edges(T)
            for j in range(diverged.shape[0]):
                for i in range(diverged.shape[1]):
                    if not diverged[j, i]:
                        continue
                    axis.add_patch(
                        Rectangle(
                            (x_edges[i], y_edges[j]),
                            x_edges[i + 1] - x_edges[i],
                            y_edges[j + 1] - y_edges[j],
                            facecolor=(0.86, 0.86, 0.86),
                            edgecolor=(0.35, 0.35, 0.35),
                            hatch="xxx",
                            linewidth=0.0,
                            zorder=2,
                        )
                    )
        axis.contour(
            logP,
            T,
            two_phase,
            levels=[0.5],
            colors="black",
            linewidths=1.1,
            zorder=3,
        )
        if cold_start is not None:
            axis.plot(
                [math.log10(cold_start[0])],
                [cold_start[1]],
                marker="*",
                markersize=11,
                color="red",
                markeredgecolor="black",
                linestyle="none",
                zorder=4,
                label="холодный старт",
            )
            axis.legend(loc="upper right", framealpha=0.9)
        axis.set_title(panel_title)
        axis.set_xlabel(r"$\log_{10}(P/\mathrm{Pa})$")
        axis.set_ylim(T.min(), T.max())
        axis.xaxis.set_major_locator(MaxNLocator(6))
    axes[0].set_ylabel(r"$T$, K")
    fig.suptitle(title, fontsize=10)
    cbar = fig.colorbar(image, ax=axes, pad=0.02, fraction=0.035)
    cbar.set_label("Число итераций Ньютона")
    fig.savefig(path)
    plt.close(fig)


def _median_label(values: np.ndarray, kind: str) -> str:
    """Median of a plotted series in the units of the axis."""
    median = float(np.median(values))
    if kind.startswith("fug"):
        return rf"$10^{{{median:.2f}}}$"
    return f"{median:.4f}"


def _render_figures() -> None:
    """Rebuild the figures from a saved ``benchmark_results.json``."""
    import argparse

    parser = argparse.ArgumentParser(description=_render_figures.__doc__)
    parser.add_argument("--results", default=os.path.join(
        PROJECT_ROOT, "runs", "benchmark_results.json"))
    parser.add_argument("--plots-dir", default=os.path.join(
        PROJECT_ROOT, "runs", "plots"))
    parser.add_argument("--thesis-dir", default=os.path.join(
        PROJECT_ROOT, "thesis", "images"))
    options = parser.parse_args([a for a in sys.argv[2:]])

    with open(options.results, encoding="utf-8") as handle:
        results = json.load(handle)
    data = GeneratedData.load(results["test_set"]["path"])
    predictions = {
        key: {
            name: np.asarray(entry["predictions"][name], dtype=float)
            for name in ("P", "T", "beta", "domain")
        }
        for key, entry in results["ablation"].items()
    }
    fugacity = {key: entry["fugacity"] for key, entry in results["ablation"].items()}
    near = boundary_mask(data.beta) & (data.domain == DOMAIN_TWO_PHASE)
    for key, entry in fugacity.items():
        indices = np.asarray(entry["indices"], dtype=int)
        values = np.asarray(entry.get("residual_per_point", []), dtype=float)
        mask = (
            np.isfinite(values) & near[indices]
            if values.shape == indices.shape
            else np.zeros(indices.shape, dtype=bool)
        )
        entry["near_boundary"] = {
            "n": int(mask.sum()),
            "median": float(np.median(values[mask])) if mask.any() else None,
        }

    plots = {
        "convergence_map": os.path.join(options.plots_dir, "convergence_map.png"),
        "pinn_vs_baseline_error": os.path.join(
            options.plots_dir, "pinn_vs_baseline_error.png"),
        "batch_inference_scaling": os.path.join(
            options.plots_dir, "batch_inference_scaling.png"),
    }
    grid = results.get("convergence_map")
    if grid:
        plot_convergence_map(
            grid,
            plots["convergence_map"],
            title=(
                "Сходимость обращения уравнения состояния, "
                f"$z_1={results['grid_settings']['z1']}$; фиксированный старт "
                f"$\\log_{{10}}P_0={results['grid_settings']['log10_P0']:.2f}$, "
                f"$T_0={results['grid_settings']['T0']:.0f}$ K"
            ),
            cold_start=(
                results["grid_settings"]["P0"],
                results["grid_settings"]["T0"],
            ),
        )
    plot_error_distributions(
        predictions, fugacity, data, plots["pinn_vs_baseline_error"])
    plot_batch_scaling(
        results["inference"]["pinn"],
        results["inference"]["baseline"],
        results["timing"],
        plots["batch_inference_scaling"],
    )
    print("\n".join(plots.values()))


def plot_error_distributions(
    predictions: dict[str, dict[str, np.ndarray]],
    fugacity: dict[str, dict[str, Any]],
    data: GeneratedData,
    path: str,
) -> None:
    """Ablation figure: fugacity residuals and beta errors, all vs near boundary.

    Histograms are normalised to the fraction of points per bin, so panels with
    different sample sizes stay directly comparable.
    """
    plt = _style()
    near = boundary_mask(data.beta) & (data.domain == DOMAIN_TWO_PHASE)
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.2))
    combos = (("pinn", "PINN-Neural-Newton", "#2b6cb0"), ("baseline", "Baseline", "#c05621"))

    def fugacity_values(key: str, part: str) -> np.ndarray:
        entry = fugacity[key]
        indices = np.asarray(entry["indices"], dtype=int)
        if "raw" in entry:
            values = np.asarray(entry["raw"]["residual"], dtype=float)
            status = np.asarray(entry["raw"]["status"], dtype=object)
            values = np.where(status == "ok", values, np.nan)
        else:
            values = np.asarray(entry.get("residual_per_point", []), dtype=float)
            if values.shape != indices.shape:
                values = np.full(indices.shape, np.nan)
        if part == "near":
            values = np.where(near[indices], values, np.nan)
        values = values[np.isfinite(values)]
        return np.log10(np.clip(values, 1e-8, None))

    panels = (
        (axes[0, 0], "fug_all", "Двухфазные точки: невязка фугитивностей", "all"),
        (axes[0, 1], "fug_near", "Невязка фугитивностей вблизи границы", "near"),
        (axes[1, 0], "beta_near", r"$|\Delta\beta|$ вблизи фазовой границы", "near"),
        (axes[1, 1], "beta_all", r"$|\Delta\beta|$, все двухфазные точки", "all"),
    )
    for axis, kind, title, part in panels:
        if kind.startswith("fug"):
            series = {key: fugacity_values(key, part) for key, _, _ in combos}
        else:
            mask = near if part == "near" else data.domain == DOMAIN_TWO_PHASE
            series = {
                key: np.abs(predictions[key]["beta"][mask] - data.beta[mask])
                for key, _, _ in combos
            }
        usable = [v for v in series.values() if v.size]
        pooled = np.concatenate(usable) if usable else np.array([])
        if pooled.size == 0:
            axis.text(
                0.5, 0.5, "поточечные невязки отсутствуют в отчёте",
                ha="center", va="center", transform=axis.transAxes, fontsize=9,
            )
            axis.set_title(title)
            axis.set_axis_off()
            continue
        lo, hi = float(pooled.min()), float(pooled.max())
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            hi = lo + 1e-6
        bins = np.linspace(lo, hi, 41)
        for key, label, color in combos:
            values = series[key]
            if values.size == 0:
                continue
            axis.hist(
                values,
                bins=bins,
                weights=np.full(values.size, 1.0 / values.size),
                alpha=0.55,
                color=color,
                label=(
                    f"{label} (n={values.size}, "
                    f"медиана = {_median_label(values, kind):s})"
                ),
                histtype="stepfilled",
                linewidth=1.2,
            )
            axis.axvline(
                float(np.median(values)), color=color, linestyle="--",
                linewidth=1.0, alpha=0.8,
            )
        axis.set_xlabel(
            r"$\log_{10}\max_i|\ln f_i^L-\ln f_i^V|$"
            if kind.startswith("fug")
            else r"$|\Delta\beta|$"
        )
        axis.set_ylabel("доля точек")
        axis.set_title(title)
        axis.grid(True, alpha=0.3)
        axis.set_ylim(0.0, axis.get_ylim()[1] * 1.45)
        axis.legend(fontsize=8, loc="upper right")
    fig.suptitle("Абляция: PINN-Neural-Newton против Baseline")
    fig.subplots_adjust(
        left=0.08, right=0.985, bottom=0.09, top=0.88,
        hspace=0.52, wspace=0.24,
    )
    fig.savefig(path)
    plt.close(fig)


def plot_batch_scaling(
    pinned: dict[str, Any],
    baseline: dict[str, Any],
    timing: dict[str, Any],
    path: str,
) -> None:
    """Inference time vs batch size (Figure 8) and the RTF bars."""
    plt = _style()
    fig, axes = plt.subplots(
        1, 2, figsize=(10.2, 4.1), constrained_layout=True
    )

    axis = axes[0]
    for entry, label, color, marker in (
        (pinned, "PINN-Neural-Newton", "#2b6cb0", "o"),
        (baseline, "Baseline", "#c05621", "s"),
    ):
        rows = entry["batch_sizes"]
        sizes = np.array([r["batch_size"] for r in rows])
        times = np.array([r["mean_seconds"] for r in rows])
        axis.plot(sizes, 1000.0 * times, marker=marker, color=color, label=label)
        single = entry["single_point_seconds"]
        axis.plot(
            sizes, 1000.0 * single * np.ones_like(sizes), linestyle=":",
            color=color, linewidth=1.0,
            label=f"{label}: одна точка ({1000.0 * single:.2f} мс)",
        )
    forward_ms = 1000.0 * timing["forward_seconds"]
    axis.axhline(
        forward_ms,
        color="#2f855a",
        linestyle="-.",
        linewidth=1.2,
        label=f"прямой флеш ({forward_ms:.1f} мс)",
    )
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xlabel("размер батча")
    axis.set_ylabel("время инференса, мс")
    axis.set_title("Время инференса сети от размера батча")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(fontsize=7, ncol=1, loc="upper left", framealpha=0.9)

    axis = axes[1]
    labels = [
        "SN\n(холодный старт)",
        "NN\nтолько сеть",
        "NN\nсеть, батч",
        "NN +\nНьютон",
    ]
    values = [
        timing["sn_rtf"],
        timing["nn_single_rtf"],
        timing["nn_batch_rtf"],
        timing["nn_hybrid_rtf"],
    ]
    colors = ["#718096", "#2b6cb0", "#4c8eda", "#38a169"]
    # With --nn-only the SN ratio is None; plot the remaining RTF bars only.
    present = [i for i, v in enumerate(values) if v is not None]
    bar_vals = [values[i] for i in present]
    bar_labels = [labels[i] for i in present]
    bar_colors = [colors[i] for i in present]
    positions = list(range(len(bar_vals)))
    axis.bar(positions, bar_vals, color=bar_colors)
    axis.set_yscale("log")
    axis.set_xticks(positions)
    axis.set_xticklabels(bar_labels, fontsize=8.5)
    axis.set_xlim(-0.65, len(bar_vals) - 0.35)
    axis.set_ylabel("RTF = время обращения / время флеша")
    axis.set_title("Показатель RTF (меньше — лучше)")
    for index, value in zip(positions, bar_vals):
        if value >= 10.0:
            text = f"{value:.0f}"
        else:
            exponent = int(math.floor(math.log10(value)))
            mantissa = value / (10.0 ** exponent)
            text = rf"${mantissa:.1f}\cdot10^{{{exponent}}}$"
        axis.text(index, value * 1.35, text, ha="center", fontsize=8)
    axis.grid(True, which="both", axis="y", alpha=0.3)
    axis.set_ylim(top=max(bar_vals) * 5.0)
    fig.suptitle("Батчевый инференс и RTF (аналог рис. 8)")
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


class _worker_pool:
    """Context manager that creates a spawn pool only when it is worth it."""

    def __init__(self, workers: int) -> None:
        self.workers = workers
        self.pool = None

    def __enter__(self):
        if self.workers > 1:
            self.pool = mp.get_context("spawn").Pool(self.workers)
            return self.pool
        return None

    def __exit__(self, *exc_info) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None



def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pinn", type=str,
                        default=os.path.join(PROJECT_ROOT, "models", "best.pt"))
    parser.add_argument("--baseline", type=str,
                        default=os.path.join(PROJECT_ROOT, "models", "baseline_no_pinn.pt"))
    parser.add_argument("--test-data", type=str,
                        default=os.path.join(PROJECT_ROOT, "data", "test_2048.npz"))
    parser.add_argument("--out", type=str,
                        default=os.path.join(PROJECT_ROOT, "runs", "benchmark_results.json"))
    parser.add_argument("--root-solver", type=str, default="bracketed",
                        choices=("legacy", "bracketed"),
                        help="compressibility-root solver for the fugacity "
                        "residual: legacy = fixed-start Newton (historical, "
                        "p90 = 3.111); bracketed = guaranteed min/max (default)")
    parser.add_argument("--plots-dir", type=str,
                        default=os.path.join(PROJECT_ROOT, "runs", "plots"))
    parser.add_argument("--thesis-dir", type=str,
                        default=os.path.join(PROJECT_ROOT, "thesis", "images"))
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--max-points", type=int, default=0,
                        help="evaluate on a random subset (0 = all)")
    parser.add_argument("--idx-file", type=str, default=None,
                        help="text file with 0-based test indices (one per line) "
                        "to restrict the evaluation; combined with --max-points "
                        "it keeps the first N of the listed indices")
    parser.add_argument("--nn-only", action="store_true",
                        help="skip the standalone-Newton (SN) comparison block "
                        "and report only the network / Neural-Newton columns")
    parser.add_argument("--tol", type=float, default=NEWTON_TOL)
    parser.add_argument("--max-iter", type=int, default=NEWTON_MAX_ITER)
    parser.add_argument("--newton-budget", type=float, default=300.0)
    parser.add_argument("--max-flash", type=int, default=800,
                        help="deterministic cap on forward (flash) calls per point")
    parser.add_argument("--max-inner", type=int, default=1_000_000,
                        help="deterministic cap on inner flash iterations per point")
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--skip-grid", action="store_true")
    parser.add_argument("--grid-z1", type=float, default=0.7)
    parser.add_argument("--grid-np", type=int, default=31)
    parser.add_argument("--grid-nt", type=int, default=31)
    parser.add_argument("--grid-budget", type=float, default=300.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()

    print(f"[benchmark] loading test set {args.test_data}")
    data = GeneratedData.load(args.test_data)
    if args.idx_file:
        with open(args.idx_file, "r", encoding="utf-8") as fh:
            listed = [int(line.strip()) for line in fh if line.strip()]
        # Indices are positions in the FULL test set.  The npz given via
        # --test-data is the extracted subset (row k == full[idx[k]]), so the
        # selection is simply np.take(subset, listed): every listed index is a
        # POSITION in the given npz.  When the given npz IS the full set the
        # same np.take yields the full rows directly.
        subset = np.array([i for i in listed if 0 <= i < len(data)], dtype=int)
        print(f"[benchmark] --idx-file {args.idx_file}: take {subset.size} rows "
              f"from a {len(data)}-point npz (indices are npz row positions)")
        if subset.size == 0:
            print(f"[benchmark] --idx-file {args.idx_file} selected no valid indices")
            return 2
        if args.max_points and args.max_points < subset.size:
            subset = subset[: args.max_points]
        data = GeneratedData(
            rho=data.rho[subset], e=data.e[subset], z1=data.z1[subset],
            P=data.P[subset], T=data.T[subset], beta=data.beta[subset],
            domain=data.domain[subset], x1=data.x1[subset], y1=data.y1[subset],
            normalizer=data.normalizer, config=data.config,
        )
        print(f"[benchmark] --idx-file {args.idx_file}: {len(data)} points")
    elif args.max_points and args.max_points < len(data):
        rng = np.random.default_rng(1234)
        subset = np.sort(rng.choice(len(data), size=args.max_points, replace=False))
        data = GeneratedData(
            rho=data.rho[subset], e=data.e[subset], z1=data.z1[subset],
            P=data.P[subset], T=data.T[subset], beta=data.beta[subset],
            domain=data.domain[subset], x1=data.x1[subset], y1=data.y1[subset],
            normalizer=data.normalizer, config=data.config,
        )
    print(
        f"[benchmark] {len(data)} points: liquid {int((data.domain == 0).sum())}, "
        f"vapour {int((data.domain == 1).sum())}, two-phase {int((data.domain == 2).sum())}"
    )

    models = load_models([args.pinn, args.baseline])
    names = {"pinn": models[0], "baseline": models[1]}
    for key, entry in names.items():
        print(
            f"[benchmark] {key}: {os.path.basename(entry['path'])} "
            f"(epoch {entry['checkpoint']['epoch']}, "
            f"lambda_pinn={entry['checkpoint'].get('train_args', {}).get('lambda_pinn')})"
        )

    predictions = {key: predict_batches(entry, data) for key, entry in names.items()}

    workers = max(1, args.workers)

    # --- 1. ablation -------------------------------------------------------
    print("[benchmark] ablation: metrics and fugacity residuals")
    regression = {key: regression_metrics(predictions[key], data) for key in names}
    with _worker_pool(workers) as pool:
        fugacity = {
            key: fugacity_residual(predictions[key], data, workers, pool, args.root_solver)
            for key in names
        }
    # The near-boundary fugacity summary.
    near = boundary_mask(data.beta) & (data.domain == DOMAIN_TWO_PHASE)
    for key in names:
        entry = fugacity[key]
        # ``indices`` is a JSON round-tripped Python list: force an integer
        # dtype, otherwise an empty list becomes float64 and cannot index.
        indices = np.asarray(entry["indices"], dtype=int)
        status = np.asarray(entry["raw"]["status"], dtype=object)
        values = np.asarray(entry["raw"]["residual"], dtype=float)
        mask = (status == "ok") & near[indices]
        entry["near_boundary"] = {
            "n": int(mask.sum()),
            "median": float(np.median(values[mask])) if mask.any() else None,
        }

    # --- 2. Newton comparison ----------------------------------------------
    P0, T0 = fixed_start(data)
    print(f"[benchmark] cold start P0={P0:.3e} Pa, T0={T0:.1f} K")
    nn_only = bool(getattr(args, "nn_only", False))
    if nn_only:
        print("[benchmark] --nn-only: standalone-Newton (SN) block skipped")
        tasks_sn = None
    else:
        tasks_sn = [
            (float(data.rho[i]), float(data.e[i]), float(data.z1[i]),
             int(data.domain[i]), P0, T0, args.tol, args.max_iter,
             args.newton_budget, args.max_flash, args.max_inner)
            for i in range(len(data))
        ]
    tasks_nn = [
        (float(data.rho[i]), float(data.e[i]), float(data.z1[i]),
         int(data.domain[i]),
         float(predictions["pinn"]["P"][i]), float(predictions["pinn"]["T"][i]),
         float(predictions["pinn"]["beta"][i]),
         int(predictions["pinn"]["domain"][i]),
         args.tol, args.max_iter, args.newton_budget,
         args.max_flash, args.max_inner)
        for i in range(len(data))
    ]
    tasks_nn_baseline = [
        (float(data.rho[i]), float(data.e[i]), float(data.z1[i]),
         int(data.domain[i]),
         float(predictions["baseline"]["P"][i]),
         float(predictions["baseline"]["T"][i]),
         float(predictions["baseline"]["beta"][i]),
         int(predictions["baseline"]["domain"][i]),
         args.tol, args.max_iter, args.newton_budget,
         args.max_flash, args.max_inner)
        for i in range(len(data))
    ]
    probe = np.linspace(0, len(data) - 1, num=min(32, len(data)), dtype=int)
    tasks_fwd = [
        (float(data.P[i]), float(data.T[i]), float(data.z1[i])) for i in probe
    ]
    print(f"[benchmark] Newton: {'NN-only (SN skipped)' if nn_only else 'SN and NN'} "
          f"on {len(data)} points, {workers} workers")
    newton = iteration_study(
        tasks_sn,
        tasks_nn,
        tasks_fwd,
        data,
        workers,
        args.timing_repeats,
        args.newton_budget,
        tasks_nn_baseline=tasks_nn_baseline,
    )

    # --- 3. timing and memory ----------------------------------------------
    print("[benchmark] inference timing and memory")
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    pinned_timing = measure_inference(names["pinn"], batch_sizes)
    baseline_timing = measure_inference(
        names["baseline"], batch_sizes, collect_single=False
    )
    forward_time = newton["forward"]["seconds"]
    largest = pinned_timing["batch_sizes"][-1]
    nn_single = pinned_timing["single_point_seconds"]
    timing = {
        "sn_rtf": newton["standalone_newton"]["rtf"] if newton.get("standalone_newton") else None,
        "sn_skipped": bool(newton.get("sn_skipped")),
        "nn_single_rtf": nn_single / forward_time if forward_time else None,
        # Batch inference: the per-point network time at the largest batch
        # is the meaningful RTF; the total batch time is kept separately.
        "nn_batch_rtf": largest["per_point_ms"] / (1000.0 * forward_time)
        if forward_time
        else None,
        "nn_batch_total_rtf": largest["mean_seconds"] / forward_time
        if forward_time
        else None,
        "nn_hybrid_rtf": newton["neural_newton"]["rtf"],
        "batch_size": largest["batch_size"],
        "forward_seconds": forward_time,
    }
    memory = {
        "network": weight_memory(names["pinn"]),
        "lookup": lookup_memory(data, 64),
    }

    # --- 4. convergence map -------------------------------------------------
    grid = None
    if not args.skip_grid:
        print("[benchmark] convergence map on the (P, T) grid")
        grid = build_convergence_map(args, names["pinn"], data)

    # --- 5. figures --------------------------------------------------------
    os.makedirs(args.plots_dir, exist_ok=True)
    plots = {
        "convergence_map": os.path.join(args.plots_dir, "convergence_map.png"),
        "pinn_vs_baseline_error": os.path.join(args.plots_dir, "pinn_vs_baseline_error.png"),
        "batch_inference_scaling": os.path.join(args.plots_dir, "batch_inference_scaling.png"),
    }
    if grid is not None:
        plot_convergence_map(
            grid,
            plots["convergence_map"],
            title=(
                "Convergence of Newton inversion, "
                f"$z_1={args.grid_z1}$; fixed start "
                f"$\\log_{{10}}P_0={math.log10(P0):.2f}$, $T_0={T0:.0f}$ K"
            ),
            cold_start=(P0, T0),
        )
    plot_error_distributions(predictions, fugacity, data, plots["pinn_vs_baseline_error"])
    plot_batch_scaling(
        pinned_timing,
        baseline_timing,
        timing,
        plots["batch_inference_scaling"],
    )
    os.makedirs(args.thesis_dir, exist_ok=True)
    for name, path in plots.items():
        # A preview of the same folder holds the file open on Windows.
        if os.path.abspath(args.thesis_dir) == os.path.abspath(args.plots_dir):
            continue
        if os.path.exists(path):
            shutil.copy2(path, os.path.join(args.thesis_dir, os.path.basename(path)))

    # --- 6. report ---------------------------------------------------------
    results = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "checkpoints": {
            key: {
                "path": os.path.abspath(entry["path"]),
                "epoch": int(entry["checkpoint"]["epoch"]),
                "lambda_pinn": entry["checkpoint"].get("train_args", {}).get("lambda_pinn"),
                "val_score": entry["checkpoint"].get("metrics", {}).get("val_score"),
            }
            for key, entry in names.items()
        },
        "test_set": {
            "path": os.path.abspath(args.test_data),
            "n": int(len(data)),
            "two_phase_fraction": float(np.mean(data.domain == DOMAIN_TWO_PHASE)),
            "boundary_band": BOUNDARY_BAND,
            "newton_tolerance": args.tol,
            "idx_file": os.path.abspath(args.idx_file) if args.idx_file else None,
            "nn_only": bool(args.nn_only),
        },
        "ablation": {
            key: {
                "regression": regression[key],
                "predictions": _compact_predictions(predictions[key]),
                "fugacity": fugacity[key],
                "fugacity_near_boundary": fugacity[key]["near_boundary"],
                "newton_first": {
                    # First-guess divergence of the Neural-Newton started from
                    # *this* network's prediction.
                    "f_div_1_percent": newton[
                        "neural_newton" if key == "pinn" else "neural_newton_baseline"
                    ]["f_div_1_percent"],
                    "mean_iterations_converged": newton[
                        "neural_newton" if key == "pinn" else "neural_newton_baseline"
                    ]["mean_iterations_converged"],
                },
            }
            for key in names
        },
        "newton": newton,
        "timing": timing,
        "inference": {"pinn": pinned_timing, "baseline": baseline_timing},
        "memory": memory,
        "newton_by_true_domain": _newton_by_true_domain(newton, data),
        "convergence_map": grid,
        "grid_settings": {
            "z1": args.grid_z1,
            "n_p": args.grid_np,
            "n_t": args.grid_nt,
            "skipped": grid is None,
            # Cold start of the standalone Newton (also marks the map).
            "P0": float(P0),
            "T0": float(T0),
            "log10_P0": float(math.log10(P0)),
        },
        "plots": {name: os.path.abspath(path) for name, path in plots.items()},
        "elapsed_seconds": time.perf_counter() - started,
    }

    # The raw per-point residuals are only needed for the figure above.
    for key in ("pinn", "baseline"):
        results["ablation"][key]["fugacity"].pop("raw", None)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, default=float)

    # --- 7. console summary ------------------------------------------------
    pinn = results["ablation"]["pinn"]
    base = results["ablation"]["baseline"]
    print("=" * 78)
    print(f"Ablation (n = {len(data)})")
    print("=" * 78)
    for label, entry in (("PINN-CNNN", pinn), ("Baseline ", base)):
        reg = entry["regression"]
        print(
            f"{label}: domain acc {reg['domain_accuracy_percent']:.2f} %, "
            f"MAE P {reg['overall']['mae_P_bar']:.3f} bar, "
            f"T {reg['overall']['mae_T_K']:.3f} K, beta {reg['overall']['mae_beta']:.4f}, "
            f"fugacity median {entry['fugacity']['residual'].get('median', float('nan')):.3f}, "
            f"f_div^1 {entry['newton_first']['f_div_1_percent']:.2f} %"
        )
    print("=" * 78)
    print(f"Newton (tol = {args.tol:g})")
    print("=" * 78)
    for label, entry in (
        ("SN", results["newton"].get("standalone_newton")),
        ("NN", results["newton"]["neural_newton"]),
    ):
        if entry is None:
            print(f"{label}: skipped (--nn-only)")
            continue
        iterations = entry["mean_iterations_converged"]
        print(
            f"{label}: f_div^1 {entry['f_div_1_percent']:.2f} %, "
            f"f_div^2 {entry['f_div_2_percent']:.2f} %, "
            f"iterations {iterations:.2f} (converged points), "
            f"time {entry['mean_elapsed_ms']:.2f} ms"
        )
    sn_rtf_txt = f"{timing['sn_rtf']:.2f}" if timing.get("sn_rtf") is not None else "skipped"
    print(
        f"forward flash: {results['newton']['forward']['seconds'] * 1e6:.1f} us; "
        f"RTF SN {sn_rtf_txt}, RTF NN {timing['nn_single_rtf']:.3f}, "
        f"RTF batch {timing['nn_batch_rtf']:.3f}"
    )
    print("=" * 78)
    print("LaTeX tables")
    print("=" * 78)
    tables = latex_tables(results)
    print(tables["all"])
    tables_path = os.path.join(
        os.path.dirname(args.out) or ".", "benchmark_tables.tex"
    )
    os.makedirs(os.path.dirname(tables_path) or ".", exist_ok=True)
    with open(tables_path, "w", encoding="utf-8") as handle:
        handle.write(
            "% Requires \\usepackage{booktabs}\n\n" + tables["all"] + "\n"
        )
    print(f"[benchmark] LaTeX:   {tables_path}")
    for name in ("ablation", "newton", "memory"):
        with open(
            os.path.join(os.path.dirname(tables_path), f"{name}_table.tex"),
            "w",
            encoding="utf-8",
        ) as handle:
            handle.write(tables[name] + "\n")
    print(f"\n[benchmark] results: {args.out}")
    print(f"[benchmark] plots:   {args.plots_dir}")
    return 0


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--render-figures":
    _render_figures()
    raise SystemExit(0)


if __name__ == "__main__":
    sys.exit(main())
