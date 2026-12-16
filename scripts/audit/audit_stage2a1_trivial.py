"""Stage-2A.1, task 1: trivial minima on the 1094 two-phase points.

Definitions are exactly those of Stage 2A (``audit_trivial_minimum.py``):

  * trial loop = bit-identical replica of ``eos_pr._tpd_minimum`` (``tpd_trial``);
  * convergence: ``max|w_new - w|_inf < tol`` with max_iter=5000, tol=1e-12
    (the Stage-2A reference run);
  * trivial: ``converged`` and ``max|w - z|_inf < 1e-4``.

A point is a *two-phase point* when the Stage-2A reference minimum over the
four starts is ``< THRESH = -1e-8``.

Records per point: T, P, z1, the four TPD values, the four residuals
(dnorm at the accepted iterate), the four convergence flags, the four
``||w - z||_inf`` distances, iteration counts and stop reasons.

Output: reports/audit/stage2a1/trivial_classes.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import (  # noqa: E402
    ROOT, THRESH, eos_pr, feed_d, make_pr, tpd_trial, write_json,
)

OUT = os.path.join(ROOT, "reports", "audit", "stage2a1")
NAMES = ("zK/vapour", "z/K/liquid", "z*sqrtK/vapour", "z/sqrtK/liquid")
MAX_ITER = 5000
TOL = 1.0e-12
TRIVIAL_DW = 1.0e-4


def trial_with_w(pr, T, P, z, d, w0, mode, max_iter, tol):
    """Replica returning the final w as well (same loop as ``_tpd_minimum``)."""
    w = eos_pr._as_composition(w0)
    converged = False
    stop = "max_iter"
    it = 0
    dnorm = math.nan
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
            return math.inf, False, w, it, dnorm, "nonfinite"
        w_new = W / Wsum
        dnorm = float(np.max(np.abs(w_new - w)))
        if dnorm < tol:
            w = w_new
            converged = True
            stop = "converged"
            break
        w = 0.5 * w + 0.5 * w_new
    params = pr.mixture_parameters(T, w, P)
    roots = pr._roots_from_params(params)
    Z = pr.select_root(roots, params.A, params.B, mode)
    lnphi, _ = pr.ln_phi(T, P, w, Z, params)
    tpd = float(np.sum(w * (np.log(w) + lnphi - d)))
    return tpd, converged, w, it, dnorm, stop


def main():
    pr = make_pr()
    data = np.load(os.path.join(ROOT, "data", "test_2048.npz"))
    N = len(data["T"])

    classes = {
        "all4_trivial": [],
        "three_trivial_one_nontrivial": [],
        "three_trivial_plus_nonconv": [],
        "two_trivial_two_nontrivial": [],
        "one_trivial_three_nontrivial": [],
        "no_trivial": [],
    }
    failed_all_conv_no_unstable = []
    n_two_phase = 0
    n_trivial_trials = 0

    for i in range(N):
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        z = np.array([z1, 1.0 - z1])
        zz, d = feed_d(pr, T, P, z)
        K = eos_pr._wilson_K(T, P, pr.components)
        starts = ((zz * K, "vapour"), (zz / K, "liquid"),
                  (zz * np.sqrt(K), "vapour"), (zz / np.sqrt(K), "liquid"))
        rec = {"i": i, "T": T, "P_bar": P / 1e5, "z1": z1,
               "tpd": [], "residual": [], "converged": [], "dw": [],
               "iterations": [], "stop": [], "trivial": []}
        for w0, mode in starts:
            tpd, conv, w, it, dnorm, stop = trial_with_w(
                pr, T, P, zz, d, w0, mode, MAX_ITER, TOL)
            dw = float(np.max(np.abs(w - zz)))
            triv = bool(conv and dw < TRIVIAL_DW)
            rec["tpd"].append(tpd)
            rec["residual"].append(dnorm)
            rec["converged"].append(conv)
            rec["dw"].append(dw)
            rec["iterations"].append(it)
            rec["stop"].append(stop)
            rec["trivial"].append(triv)
        finite = [t for t in rec["tpd"] if np.isfinite(t)]
        tpd_min = min(finite) if finite else math.inf
        rec["tpd_min"] = tpd_min
        if not tpd_min < THRESH:
            continue
        n_two_phase += 1
        conv = rec["converged"]
        triv = rec["trivial"]
        n_triv = sum(triv)
        n_conv = sum(conv)
        n_trivial_trials += n_triv
        nontriv_conv = [k for k in range(4) if conv[k] and not triv[k]]
        rec["n_converged"] = n_conv
        rec["n_trivial"] = n_triv
        rec["n_nontrivial_converged"] = len(nontriv_conv)
        rec["n_unconverged"] = 4 - n_conv
        rec["class"] = f"{n_triv}triv_{len(nontriv_conv)}nontriv_{4 - n_conv}nonconv"

        if n_conv == 4:
            if n_triv == 4:
                classes["all4_trivial"].append(rec)
            elif n_triv == 3:
                classes["three_trivial_one_nontrivial"].append(rec)
            elif n_triv == 2:
                classes["two_trivial_two_nontrivial"].append(rec)
            elif n_triv == 1:
                classes["one_trivial_three_nontrivial"].append(rec)
            else:
                classes["no_trivial"].append(rec)
        elif n_triv == 3 and n_conv == 3:
            classes["three_trivial_plus_nonconv"].append(rec)

        # all four converged but the best converged tpd does not reveal instability
        conv_tpds = [rec["tpd"][k] for k in range(4) if conv[k]]
        if n_conv == 4 and all(t >= THRESH for t in conv_tpds):
            failed_all_conv_no_unstable.append(rec)

    summary = {
        "N": N,
        "n_two_phase_points": n_two_phase,
        "threshold": THRESH,
        "max_iter": MAX_ITER,
        "tol": TOL,
        "trivial_dw_inf": TRIVIAL_DW,
        "class_counts": {k: len(v) for k, v in classes.items()},
        "class_counts_by_pattern": _pattern_counts(classes),
        "n_trivial_trial_occurrences": n_trivial_trials,
        "n_points_all4_conv_but_no_unstable": len(failed_all_conv_no_unstable),
        "n_points_with_any_unconverged": sum(
            1 for v in classes.values() for r in v if r["n_unconverged"] > 0),
        "index_lists": {k: [r["i"] for r in v] for k, v in classes.items()},
    }
    write_json(os.path.join(OUT, "trivial_classes.json"),
               {"summary": summary,
                "classes": classes,
                "all4_conv_no_unstable": failed_all_conv_no_unstable})
    print(json.dumps({k: v for k, v in summary.items() if k != "index_lists"}, indent=1))
    print("index lists:")
    for k, v in summary["index_lists"].items():
        print(" ", k, len(v), v[:20])


def _pattern_counts(classes):
    out = {}
    for k, rows in classes.items():
        for r in rows:
            out[r["class"]] = out.get(r["class"], 0) + 1
    return out


if __name__ == "__main__":
    main()
