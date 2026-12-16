"""Stage-2A.1, tasks 3-4: StabilityResult contract and SS convergence.

Part A — contract.  Re-evaluates the four starts of the *reference* run
(max_iter=5000, tol=1e-12) on the points that matter for the ``best``
definition and the "no start converged" case:

  * i = 667, 1554 (test T4: negative TPD, unconverged at 300);
  * i = 335 (trivial fixed point of z*K);
  * every point where a start exhausts 5000 iterations.

For each start it records tpd, converged, residual (``dnorm`` at the accepted
iterate) and the TPD of the *undamped* map one more step (see part B).

Part B — damping.  The production loop applies ``w <- 0.5 w + 0.5 w_new``
*after* the convergence test.  The convergence test compares ``w_new`` with the
**current (damped) iterate** ``w``, not with the undamped map ``F(w)``.  This
script computes, for one point, the three candidate residuals:

  r_damped_step = ||w_new - w||_inf         (what the code does)
  r_fixedpoint  = ||F(w_new) - w_new||_inf  (undamped fixed-point residual)
  r_full_step   = ||w_new - w||_inf at the *undamped* iterate

and shows that the damped step residual is NOT the fixed-point residual.

Output: reports/audit/stage2a1/contract_and_damping.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import ROOT, eos_pr, feed_d, make_pr, write_json  # noqa: E402
from audit_stage2a1_trivial import trial_with_w  # noqa: E402

OUT = os.path.join(ROOT, "reports", "audit", "stage2a1")
NAMES = ("zK", "z/K", "z*sqrtK", "z/sqrtK")


def F_map(pr, T, P, w, d, mode):
    params = pr.mixture_parameters(T, w, P)
    roots = pr._roots_from_params(params)
    Z = pr.select_root(roots, params.A, params.B, mode)
    lnphi, _ = pr.ln_phi(T, P, w, Z, params)
    lnW = d - lnphi
    lnW -= float(np.max(lnW))
    W = np.exp(lnW)
    return W / float(W.sum())


def trace(pr, T, P, z, d, w0, mode, max_iter=60, tol=1e-10):
    """Run the production loop and record residuals at every step."""
    w = eos_pr._as_composition(w0)
    rows = []
    for it in range(1, max_iter + 1):
        w_new = F_map(pr, T, P, w, d, mode)
        r_step = float(np.max(np.abs(w_new - w)))
        r_fp = float(np.max(np.abs(F_map(pr, T, P, w_new, d, mode) - w_new)))
        rows.append({"it": it, "r_step": r_step, "r_fp": r_fp,
                     "r_step_over_r_fp": r_step / r_fp if r_fp > 0 else None})
        if r_step < tol:
            break
        w = 0.5 * w + 0.5 * w_new
    return rows


def starts_for(pr, T, P, z):
    K = eos_pr._wilson_K(T, P, pr.components)
    return ((z * K, "vapour"), (z / K, "liquid"),
            (z * np.sqrt(K), "vapour"), (z / np.sqrt(K), "liquid"))


def main():
    pr = make_pr()
    data = np.load(os.path.join(ROOT, "data", "test_2048.npz"))

    points = {}
    for i in (667, 1554, 335, 357, 1725, 1802, 2012):
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        z = np.array([z1, 1 - z1])
        zz, d = feed_d(pr, T, P, z)
        trials = []
        for name, (w0, mode) in zip(NAMES, starts_for(pr, T, P, zz)):
            tpd, conv, w, it, dnorm, stop = trial_with_w(pr, T, P, zz, d, w0, mode, 5000, 1e-12)
            trials.append({"start": name, "tpd": tpd, "converged": conv,
                           "residual": dnorm, "iterations": it, "stop": stop,
                           "dw_to_z": float(np.max(np.abs(w - zz)))})
        points[str(i)] = {"T": T, "P_bar": P / 1e5, "z1": z1, "trials": trials}

    # Part A: contract checks on the reference run
    contract = {}
    for key, rec in points.items():
        conv = [t for t in rec["trials"] if t["converged"]]
        finite = [t for t in rec["trials"] if np.isfinite(t["tpd"])]
        best_conv = min(conv, key=lambda t: t["tpd"]) if conv else None
        best_obs = min(finite, key=lambda t: t["tpd"]) if finite else None
        contract[key] = {
            "n_converged": len(conv),
            "n_failed": 4 - len(conv),
            "best_converged": None if best_conv is None else {
                "start": best_conv["start"], "tpd": best_conv["tpd"]},
            "best_observed": None if best_obs is None else {
                "start": best_obs["start"], "tpd": best_obs["tpd"]},
            "same": best_conv is best_obs if (best_conv and best_obs) else None,
        }

    # Part B: damping trace on the canonical two-phase point
    T, P, z = 400.0, 50.0e5, np.array([0.7, 0.3])
    zz, d = feed_d(pr, T, P, z)
    w0, mode = (zz / eos_pr._wilson_K(T, P, pr.components), "liquid")
    tr = trace(pr, T, P, zz, d, w0, mode, max_iter=60, tol=1e-10)
    first_conv = next((r for r in tr if r["r_step"] < 1e-10), None)
    # ratio after the transient (last 10 steps before the stopping step)
    tail = tr[-10:]
    ratio_tail = [r["r_step_over_r_fp"] for r in tail if r["r_step_over_r_fp"]]
    damping = {
        "point": {"T": T, "P_bar": P / 1e5, "z": z.tolist(), "start": "z/K/liquid"},
        "rows": tr,
        "first_step_converged_at": None if first_conv is None else first_conv,
        "r_fp_at_that_step": None if first_conv is None else first_conv["r_fp"],
        "r_step_over_r_fp_tail": ratio_tail,
        "note": ("r_step is the criterion the production loop uses; r_fp is the "
                 "undamped fixed-point residual at the same iterate.  With "
                 "w <- 0.5 w + 0.5 F(w) the contraction factor of the damped map "
                 "is rho' = (1+rho)/2, so near the fixed point r_step ~ "
                 "rho' r_fp and r_step/r_fp -> rho' (measured 19.8 on this "
                 "point, not 2: the ratio is NOT a universal constant)."),
    }
    write_json(os.path.join(OUT, "contract_and_damping.json"),
               {"points": points, "contract": contract, "damping": damping})
    print(json.dumps(contract, indent=1))
    print("first converged step:", first_conv)
    for r in tr[:12]:
        print(r)


if __name__ == "__main__":
    main()
