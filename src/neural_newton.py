"""Neural-Newton refinement of the network initial guess.

The multi-task network maps conservative variables ``(rho, e, z1)`` to an
approximate state.  This module takes that approximation as the starting point
of the classical Newton inversion from :mod:`eos_pr` and reports whether the
refinement converged.

Single-phase points are solved in the variables ``(P, T)``.  Two-phase points
are first solved in ``(P, beta)`` with the cheap forward-difference Jacobian,
because temperature is then obtained from the saturation condition and no flash
is needed per iteration.  The ``(P, beta)`` formulation can, however, converge
to a wrong vapour-fraction branch when the network guess is far from the
solution, so a failed attempt is retried with the robust ``(P, T)``
formulation, whose forward map is a standard isothermal PT flash.

The branch is selected from the *predicted* domain, i.e. exactly what the
trained model would do in an online simulation.

Safeguards
----------
A network initial guess can lie outside the two-phase region or in the wrong
phase entirely.  Before the ``(P, T)`` retry, a guess outside the two-phase
region is re-seeded from a nearby two-phase state (a small flash scan around
the guess).  Every point is bounded by *deterministic* work limits -- a fixed
Newton iteration cap plus a hard cap on the number of forward (flash) calls per
point and per attempt -- so a degenerate point can never loop forever and the
outcome never depends on the machine speed or on the number of workers.
Results record which fallback was used (``fallback`` is one of ``"beta"``,
``"pt"`` or ``"reseed"``), so the raw and the safeguarded convergence rates can
both be reported.

The module deliberately has no PyTorch dependency, so worker processes started
with ``multiprocessing`` stay lightweight.
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

try:  # package import
    from .eos_pr import DOMAIN_TWO_PHASE, FlashCounter, PengRobinson
except ImportError:  # script import
    from eos_pr import DOMAIN_TWO_PHASE, FlashCounter, PengRobinson


_DEFAULT_TOL = 1.0e-10
_DEFAULT_MAX_ITER = 30
# Deterministic work budget per point, in flash-call units.  Chosen from the
# isolated call-count distribution (scripts/calibrate_budget.py): the number of
# flash units needed to converge has p95 ≈ 328, p99 ≈ 375 and max ≈ 456 on the
# main checkpoint, so a limit of 800 never binds for a point that converges.
_DEFAULT_MAX_FLASH_CALLS = 800
# Deterministic cap on successive-substitution / TPD iterations.  Generous
# enough that it never binds in practice (see the calibration distribution in
# scripts/calibrate_budget.py); it exists so that a pathological point cannot
# loop forever without any wall-clock dependency.
_DEFAULT_MAX_INNER_ITER = 1_000_000
# CPU-time *emergency* fuse only (seconds of ``time.process_time()``).  It must
# never fire in a normal run; its firings are counted in
# ``counter.emergency_hits`` and reported as ``stop_reason="emergency_fuse"``.
# It is deliberately *not* wall-clock: a busy machine cannot make it fire.
_DEFAULT_EMERGENCY_BUDGET = 300.0

_PR: PengRobinson | None = None


def _worker_model() -> PengRobinson:
    """Lazily create one EOS object per worker process."""
    global _PR
    if _PR is None:
        _PR = PengRobinson()
    return _PR


def _failure(exc: BaseException | None = None) -> dict[str, Any]:
    return {
        "converged": False,
        "residual": math.inf,
        "P": math.nan,
        "T": math.nan,
        "beta": math.nan,
        "iterations": 0,
        "domain": -1,
        "fallback": None,
        "safeguard": False,
        "error": None
        if exc is None
        else f"{type(exc).__name__}: {exc}"[:160],
    }


def _clip_guess(P0: float, T0: float, beta0: float) -> tuple[float, float, float]:
    """Keep the network output inside numerically meaningful bounds."""
    P0 = float(P0)
    if not math.isfinite(P0) or P0 <= 0.0:
        P0 = 1.0e5
    P0 = min(max(P0, 1.0e2), 1.0e9)

    T0 = float(T0)
    if not math.isfinite(T0):
        T0 = 400.0
    T0 = min(max(T0, 50.0), 1500.0)

    beta0 = float(beta0)
    if not math.isfinite(beta0):
        beta0 = 0.5
    beta0 = min(max(beta0, 1.0e-6), 1.0 - 1.0e-6)
    return P0, T0, beta0


def _solved(result: Any, tol: float) -> bool:
    if result is None:
        return False
    residual = float(result.residual)
    return bool(result.converged and math.isfinite(residual) and residual < tol)


def _better(candidate: Any, best: Any, tol: float) -> bool:
    """Return True if ``candidate`` is a more convincing answer than ``best``.

    A converged result always wins.  Otherwise the smaller relative residual
    wins, provided it is at least an order of magnitude below the tolerance
    (this filters out states on a wrong vapour-fraction branch, whose residual
    typically stalls around 1 %).
    """
    if candidate is None:
        return False
    residual = float(candidate.residual)
    if not math.isfinite(residual):
        return False
    if _solved(candidate, tol):
        return True
    if residual >= 0.1 * tol:
        return False
    if best is None:
        return True
    return residual < float(best.residual)


def _attempt(call, *args, **kwargs) -> tuple[Any, str | None]:
    try:
        return call(*args, **kwargs), None
    except Exception as exc:  # noqa: BLE001 - reported as a failed attempt
        return None, f"{type(exc).__name__}: {exc}"


def _in_two_phase(pr: PengRobinson, P: float, T: float, z: np.ndarray) -> bool:
    try:
        return pr.flash(T, P, z).domain == DOMAIN_TWO_PHASE
    except Exception:  # noqa: BLE001
        return False


def refine_point(task: tuple[Any, ...]) -> dict[str, Any]:
    """Refine a single test point.

    ``task = (rho, e, z1, P0, T0, beta0, predicted_domain, tol, max_iter,
    budget)`` optionally followed by ``max_flash_calls`` and ``max_inner_iter``.
    The trailing fields are optional so that older 10-tuple tasks keep working.

    The convergence criterion is *deterministic*: the number of Newton
    iterations (``max_iter``) and the total number of flash calls
    (``max_flash_calls``) are machine-independent work limits.  ``budget`` is
    only a CPU-time emergency fuse; its firings are reported in
    ``emergency_hits`` and must be zero in a normal run.

    Returns a dictionary with the convergence flag, the final relative residual
    and the refined ``(P, T, beta)``.  ``fallback`` names the method that
    produced the final result (``None`` if the first attempt succeeded,
    ``"beta"`` for the ``(P, beta)`` formulation, ``"pt"`` for the ``(P, T)``
    retry, ``"reseed"`` if that retry also needed a re-seeded two-phase guess
    and ``"two-phase"`` if a misclassified single-phase point was solved as a
    two-phase state).  ``stop_reason`` records why the refinement stopped
    (``"converged"``, ``"iteration_limit"``, ``"flash_limit"`` or
    ``"emergency_fuse"``).  All thermodynamic exceptions are caught and
    reported as a failed refinement, so one bad point cannot abort a batch.
    """
    (
        rho,
        energy,
        z1,
        P0,
        T0,
        beta0,
        predicted_domain,
        tol,
        max_iter,
        budget,
        *extra,
    ) = task

    max_flash_calls = (
        int(extra[0]) if len(extra) > 0 and extra[0] is not None
        else _DEFAULT_MAX_FLASH_CALLS
    )
    max_inner_iter = (
        int(extra[1]) if len(extra) > 1 and extra[1] is not None
        else _DEFAULT_MAX_INNER_ITER
    )

    rho = float(rho)
    energy = float(energy)
    z1 = float(min(max(z1, 1.0e-6), 1.0 - 1.0e-6))
    z = np.array([z1, 1.0 - z1], dtype=float)

    P0, T0, beta0 = _clip_guess(P0, T0, beta0)
    tol = float(tol) if tol is not None else _DEFAULT_TOL
    max_iter = int(max_iter) if max_iter is not None else _DEFAULT_MAX_ITER
    budget = float(budget) if budget else _DEFAULT_EMERGENCY_BUDGET

    pr = _worker_model()
    # Attach a fresh deterministic counter and the work limits for this point.
    counter = FlashCounter()
    pr.counter = counter
    pr.max_inner_iter = max_inner_iter
    # The flash-call cap is applied cumulatively across the attempts; the
    # per-attempt shares (0.60 / 0.35 / 0.50) become caps in flash units,
    # mirroring the former wall-clock split without any timing dependence.
    base_calls = counter.flash_calls

    def cap_for(share: float) -> int:
        """Absolute flash-call cap for the next attempt.

        The attempt may use at most ``share`` of the point budget, but never
        more than what is left of the point budget, so the total number of
        flash calls for the point stays bounded by ``max_flash_calls``.  This
        mirrors the former split of the wall-clock budget without any timing
        dependence.
        """
        remaining_total = max_flash_calls - counter.flash_calls
        if remaining_total <= 0:
            return counter.flash_calls  # already exhausted: no further work
        allowed = max(1, int(round(share * max_flash_calls)))
        return counter.flash_calls + min(remaining_total, allowed)

    errors: list[str] = []
    fallback: str | None = None
    stop_reason = "converged"
    result = None

    def keep(candidate, tag: str | None) -> None:
        nonlocal result, fallback
        if _better(candidate, result, tol):
            result, fallback = candidate, tag

    def run(call, args, tag, share, **kwargs):
        """Run one attempt with a deterministic flash-call cap."""
        nonlocal stop_reason
        pr.max_flash_calls = cap_for(share)
        candidate, error = _attempt(
            call, *args, tol=tol, max_iter=max_iter, time_budget=budget, **kwargs
        )
        if error is not None:
            if "FlashBudgetExceeded" in error:
                stop_reason = "flash_limit"
            else:
                errors.append(error)
        keep(candidate, tag)
        return candidate

    if int(predicted_domain) == DOMAIN_TWO_PHASE:
        # 1. Cheap (P, beta) formulation (60 % of the flash-call budget).
        run(
            pr.invert_two_phase,
            (rho, energy, z, P0, beta0),
            None,
            0.60,
            T_guess=T0,
            fast_jacobian=True,
        )
        # 2. Robust (P, T) formulation from the same guess (35 %).
        if not _solved(result, tol):
            run(pr.invert_two_phase_pt, (rho, energy, z, P0, T0), "pt", 0.35)
        # 3. Re-seed from a nearby two-phase state and retry (P, T) (50 %).
        if not _solved(result, tol) and not _in_two_phase(pr, P0, T0, z):
            seed = pr.newton_seed(rho, energy, z, P0, T0, beta0)
            if seed is not None:
                run(
                    pr.invert_two_phase_pt,
                    (rho, energy, z, seed[0], seed[1]),
                    "reseed",
                    0.50,
                )
    else:
        # 1. Single-phase (P, T) formulation.
        pr.max_flash_calls = cap_for(1.0)
        candidate, error = _attempt(
            pr.invert_single_phase, rho, energy, z, P0, T0,
            tol=tol, max_iter=max_iter,
        )
        if error is not None:
            if "FlashBudgetExceeded" in error:
                stop_reason = "flash_limit"
            else:
                errors.append(error)
        keep(candidate, None)
        # 2. The point may have been misclassified: try the two-phase branch.
        if not _solved(result, tol):
            run(pr.invert_two_phase_pt, (rho, energy, z, P0, T0), "two-phase", 0.90)

    converged = _solved(result, tol)
    if converged:
        stop_reason = "converged"
    elif stop_reason == "converged":
        # No budget stop was recorded but the point did not converge.
        stop_reason = "iteration_limit"
    if counter.emergency_hits > 0:
        stop_reason = "emergency_fuse"

    usage = {
        "flash_calls": int(counter.flash_calls),
        "inner_iter": int(counter.inner_iter),
        "emergency_hits": int(counter.emergency_hits),
    }
    # Detach the counter so the shared worker EOS object is not left armed.
    pr.counter = None
    pr.max_flash_calls = None
    pr.max_inner_iter = None

    if result is None or not math.isfinite(float(result.P)):
        failed = _failure()
        failed["error"] = (errors[-1] if errors else "no state reached")[:160]
        failed["fallback"] = fallback
        failed["safeguard"] = fallback is not None
        failed.update(usage)
        failed["stop_reason"] = stop_reason
        return failed

    residual = float(result.residual)
    if not math.isfinite(residual):
        residual = math.inf
    if not converged and not errors:
        errors.append("residual>=tol")
    out = {
        "converged": converged,
        "residual": residual,
        "P": float(result.P),
        "T": float(result.T) if result.T is not None else math.nan,
        "beta": float(result.beta) if result.beta is not None else math.nan,
        "iterations": int(result.iterations),
        "domain": int(result.domain),
        "fallback": fallback,
        "safeguard": fallback is not None,
        "error": None if converged else (errors[-1] if errors else "residual>=tol"),
    }
    out.update(usage)
    out["stop_reason"] = stop_reason
    return out


def refine_batch(
    tasks: list[tuple[Any, ...]],
    workers: int = 1,
    verbose: bool = True,
    progress_every: int = 100,
) -> list[dict[str, Any]]:
    """Refine many points, optionally in parallel worker processes."""
    if not tasks:
        return []
    if workers <= 1 or len(tasks) == 1:
        results = []
        for index, task in enumerate(tasks, start=1):
            results.append(refine_point(task))
            if verbose and (index % progress_every == 0 or index == len(tasks)):
                print(f"[newton] {index}/{len(tasks)} points refined (serial)")
        return results

    results: list[dict[str, Any] | None] = [None] * len(tasks)
    try:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(refine_point, task): index
                for index, task in enumerate(tasks)
            }
            done = 0
            for future in as_completed(futures):
                index = futures[future]
                try:
                    results[index] = future.result()
                except Exception as exc:  # noqa: BLE001
                    results[index] = _failure(exc)
                done += 1
                if verbose and (
                    done % progress_every == 0 or done == len(tasks)
                ):
                    print(f"[newton] {done}/{len(tasks)} points refined")
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"[newton] parallel refinement failed ({exc}); using serial mode")
        return refine_batch(tasks, workers=1, verbose=verbose)

    return [item if item is not None else _failure() for item in results]


if __name__ == "__main__":  # small manual smoke test
    from eos_pr import DOMAIN_TWO_PHASE as TWO_PHASE

    model = PengRobinson()
    composition = np.array([0.7, 0.3])
    state = model.flash(400.0, 50.0e5, composition)
    test_task = (
        state.rho,
        state.e,
        float(composition[0]),
        state.P * 1.01,
        state.T,
        state.beta + 0.01,
        TWO_PHASE,
        1.0e-10,
        30,
        60.0,
    )
    print(refine_point(test_task))
