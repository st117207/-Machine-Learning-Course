"""Stage-2A: which start converges to the trivial fixed point w ~ z?

The successive-substitution map always has the trivial fixed point w = z
(tpd = 0) because d_i = ln z_i + ln phi_i(z).  Whether a given start reaches it
or a non-trivial (two-phase) minimum determines how many starts are needed for
a *stable* verdict.

This script, on test_2048 (max_iter=5000, tol=1e-12), records per start:
  * tpd and convergence;
  * whether w is close to z (|w - z|_max < 1e-4) -- the trivial solution.

Output: reports/audit/stage2a/trivial_minimum.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import (  # noqa: E402
    ROOT, THRESH, eos_pr, feed_d, make_pr, write_json,
)

OUT = os.path.join(ROOT, "reports", "audit", "stage2a")
NAMES = ("zK", "z/K", "z*sqrtK", "z/sqrtK")


def tpd_with_w(pr, T, P, z, d, w0, mode, max_iter, tol):
    """Same loop as eos_pr._tpd_minimum, returning the final w too."""
    w = eos_pr._as_composition(w0)
    converged = False
    for it in range(1, max_iter + 1):
        params = pr.mixture_parameters(T, w, P)
        roots = pr._roots_from_params(params)
        Z = pr.select_root(roots, params.A, params.B, mode)
        lnphi, _ = pr.ln_phi(T, P, w, Z, params)
        lnW = d - lnphi
        lnW -= float(np.max(lnW))
        W = np.exp(lnW)
        Wsum = float(W.sum())
        if not np.isfinite(Wsum) or Wsum <= 0.0:
            return np.inf, False, w, it
        w_new = W / Wsum
        if float(np.max(np.abs(w_new - w))) < tol:
            w = w_new
            converged = True
            break
        w = 0.5 * w + 0.5 * w_new
    params = pr.mixture_parameters(T, w, P)
    roots = pr._roots_from_params(params)
    Z = pr.select_root(roots, params.A, params.B, mode)
    lnphi, _ = pr.ln_phi(T, P, w, Z, params)
    tpd = float(np.sum(w * (np.log(w) + lnphi - d)))
    return tpd, converged, w, it


def main():
    pr = make_pr()
    data = np.load(os.path.join(ROOT, "data", "test_2048.npz"))
    stats = {n: {"trivial": 0, "nontrivial": 0, "not_conv": 0} for n in NAMES}
    two_phase_trivial_any = 0
    two_phase_no_trivial = 0
    examples = []
    for i in range(len(data["T"])):
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        z = np.array([z1, 1 - z1])
        zz, d = feed_d(pr, T, P, z)
        K = eos_pr._wilson_K(T, P, pr.components)
        starts = ((zz * K, "vapour"), (zz / K, "liquid"),
                  (zz * np.sqrt(K), "vapour"), (zz / np.sqrt(K), "liquid"))
        trivial = []
        tpd_min = np.inf
        for name, (w0, mode) in zip(NAMES, starts):
            t, conv, w, it = tpd_with_w(pr, T, P, zz, d, w0, mode, 5000, 1e-12)
            is_triv = conv and float(np.max(np.abs(w - zz))) < 1e-4
            if not conv:
                stats[name]["not_conv"] += 1
            elif is_triv:
                stats[name]["trivial"] += 1
            else:
                stats[name]["nontrivial"] += 1
            trivial.append(is_triv)
            tpd_min = min(tpd_min, t)
        if tpd_min < THRESH:
            if any(trivial):
                two_phase_trivial_any += 1
            else:
                two_phase_no_trivial += 1
            if len(examples) < 5:
                examples.append({"i": i, "T": T, "P_bar": P / 1e5, "z1": z1,
                                 "trivial_per_start": trivial, "tpd_min": tpd_min})
    summary = {
        "n_points": len(data["T"]),
        "per_start": stats,
        "two_phase_points_with_at_least_one_trivial_start": two_phase_trivial_any,
        "two_phase_points_with_no_trivial_start": two_phase_no_trivial,
        "examples": examples,
    }
    write_json(os.path.join(OUT, "trivial_minimum.json"), summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
