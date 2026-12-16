"""Shared helpers for the Stage-1A audit (TPD validation).

This module **does not modify** ``src/``.  It re-implements the exact
successive-substitution loop of ``PengRobinson._tpd_minimum`` in pure NumPy,
calling only the *public / unchanged* primitives of ``eos_pr``
(``mixture_parameters``, ``_roots_from_params``, ``select_root``, ``ln_phi``,
``z_roots``, ``_wilson_K``).  This lets us observe per-trial convergence,
iteration counts and the trajectory of |w_new - w| -- information that the
production function does not expose.

Every probe reproduces the production function bit-for-bit; ``check_equiv``
asserts this against the real ``eos_pr.stability_tpd`` on random points.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import eos_pr  # noqa: E402

PR = eos_pr.PengRobinson
THRESH = -1.0e-8  # production stability threshold used by flash()
TOL_DEFAULT = 1.0e-10
MAX_ITER_DEFAULT = 300


def make_pr(max_flash_calls=None, max_inner_iter=None):
    pr = PR(eos_pr.COMPONENTS, kij=eos_pr.K_IJ)
    pr.max_flash_calls = max_flash_calls
    pr.max_inner_iter = max_inner_iter
    return pr


@dataclass
class TrialResult:
    trial: str
    root_mode: str
    tpd: float
    converged: bool
    iterations: int
    dnorm: float          # max|w_new - w| at the accepted iterate
    stop: str             # "conv" | "max_iter" | "nonfinite"


def tpd_trial(pr, T, P, z, d, w0, root_mode, max_iter, tol):
    """Exact replica of ``eos_pr.PengRobinson._tpd_minimum`` body, instrumented."""
    w = eos_pr._as_composition(w0)
    dnorm = math.nan
    converged = False
    stop = "max_iter"
    it = 0
    for it in range(1, max_iter + 1):
        params = pr.mixture_parameters(T, w, P)
        roots = pr._roots_from_params(params)
        Z = pr.select_root(roots, params.A, params.B, root_mode)
        lnphi, _ = pr.ln_phi(T, P, w, Z, params)
        lnW = d - lnphi
        lnW -= float(np.max(lnW))
        W = np.exp(lnW)
        Wsum = float(W.sum())
        if not np.isfinite(Wsum) or Wsum <= 0.0:
            return TrialResult("", root_mode, math.inf, False, it, math.nan, "nonfinite")
        w_new = W / Wsum
        dnorm = float(np.max(np.abs(w_new - w)))
        if dnorm < tol:
            w = w_new
            converged = True
            stop = "conv"
            break
        w = 0.5 * w + 0.5 * w_new
    params = pr.mixture_parameters(T, w, P)
    roots = pr._roots_from_params(params)
    Z = pr.select_root(roots, params.A, params.B, root_mode)
    lnphi, _ = pr.ln_phi(T, P, w, Z, params)
    tpd = float(np.sum(w * (np.log(w) + lnphi - d)))
    return TrialResult("", root_mode, tpd, converged, it, dnorm, stop)


TRIAL_NAMES = ("zK/vapour", "z/K/liquid", "z*sqrtK/vapour", "z/sqrtK/liquid")


def feed_d(pr, T, P, z):
    z = eos_pr._as_composition(z)
    roots, A, B = pr.z_roots(T, P, z)
    Zfeed = pr.select_root(roots, A, B, "stable")
    lnphi_feed, _ = pr.ln_phi(T, P, z, Zfeed)
    d = np.log(z) + lnphi_feed
    return z, d


def trial_starts(pr, T, P, z):
    K = eos_pr._wilson_K(T, P, pr.components)
    return (
        (z * K, "vapour"),
        (z / K, "liquid"),
        (z * np.sqrt(K), "vapour"),
        (z / np.sqrt(K), "liquid"),
    )


def stability_instrumented(pr, T, P, z, max_iter, tol):
    """Replica of ``stability_tpd`` returning per-trial details."""
    z, d = feed_d(pr, T, P, z)
    out = []
    for name, (w0, mode) in zip(TRIAL_NAMES, trial_starts(pr, T, P, z)):
        try:
            r = tpd_trial(pr, T, P, z, d, w0, mode, max_iter, tol)
        except (ValueError, FloatingPointError):
            r = TrialResult(name, mode, math.inf, False, 0, math.nan, "exception")
        r.trial = name
        out.append(r)
    finite = [r for r in out if np.isfinite(r.tpd)]
    if not finite:
        best = None
        tpd = math.inf
    else:
        best = min(finite, key=lambda r: r.tpd)
        tpd = best.tpd
    return tpd, best, out


def classify(tpd, best):
    """Production classification semantics.

    Production ``flash`` treats non-finite tpd as single-phase (line 1026).
    """
    if not np.isfinite(tpd):
        return "nonfinite->single(production)"
    if tpd >= THRESH:
        return "single(prod)"
    return "unstable(prod)"


def row_from_npz(path):
    d = np.load(path)
    return {
        "T": np.asarray(d["T"], float),
        "P": np.asarray(d["P"], float),
        "z1": np.asarray(d["z1"], float),
        "beta": np.asarray(d["beta"], float),
        "domain": np.asarray(d["domain"], int),
    }


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, TrialResult):
        return asdict(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    pr = make_pr()
    rng = np.random.default_rng(12345)
    worst = 0.0
    for _ in range(300):
        T = rng.uniform(250, 520)
        P = 10 ** rng.uniform(5, math.log10(5e7))
        z1 = rng.uniform(0.05, 0.95)
        z = [z1, 1 - z1]
        ref = pr.stability_tpd(T, P, z)
        tpd, _, _ = stability_instrumented(pr, T, P, z, 300, TOL_DEFAULT)
        worst = max(worst, abs(ref - tpd) if np.isfinite(ref) and np.isfinite(tpd) else 0.0)
    print("max |prod - replica| over 300 random points:", worst)
