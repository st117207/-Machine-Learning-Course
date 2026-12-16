"""Stage-1A, Task 2 (edge cases): behaviour of the TPD routines outside the
well-behaved interior.

Checks, each independent:
  E1. exception handling of ``stability_tpd`` -- only ValueError /
      FloatingPointError are swallowed; OverflowError / ZeroDivisionError /
      RuntimeWarning->error are NOT;
  E2. degenerate feed compositions (z1 = 0, z1 = 1, z1 -> 0, z1 -> 1):
      ``d = log(z)`` -> -inf, ``w * log(w)`` -> 0 * -inf;
  E3. overflow protection: is ``lnW -= max(lnW)`` enough?  (probe lnphi range
      on a wide T/P/z grid, check ``exp`` never overflows);
  E4. negative / zero components inside the trial: can ``w_new`` underflow to
      an exact zero and then ``log(w)`` -> -inf / nan?
  E5. ``max_iter`` exhaustion -> what exactly is returned (tpd at the last
      *damped* iterate, not the raw fixed point);
  E6. ``np.errstate`` / warnings during a full scan (are they silenced?).
Output: reports/audit/stage1a/tpd_edgecases.json  (printed as a table)
"""
from __future__ import annotations

import json
import math
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import (  # noqa: E402
    ROOT, eos_pr, make_pr, feed_d, stability_instrumented, tpd_trial, write_json,
)

OUT = os.path.join(ROOT, "reports", "audit", "stage1a")


def try_call(fn, *a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            v = fn(*a, **k)
            return {"ok": True, "value": v, "warnings": [str(x.message) for x in w]}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "exc": type(exc).__name__, "msg": str(exc)[:200],
                    "warnings": [str(x.message) for x in w]}


def main():
    pr = make_pr()
    out = {}

    # E2: degenerate feeds (call the production functions directly)
    deg = []
    for z1 in (0.0, 1e-12, 1e-6, 1.0 - 1e-6, 1.0 - 1e-12, 1.0):
        for (T, P) in ((300.0, 1e5), (300.0, 3e6), (250.0, 1e5), (450.0, 1e7)):
            r = try_call(pr.stability_tpd, T, P, [z1, 1.0 - z1])
            if r["ok"]:
                r["tpd"] = r.pop("value")
                r["finite"] = bool(np.isfinite(r["tpd"]))
            r.update({"z1": z1, "T": T, "P_bar": P / 1e5})
            deg.append(r)
    out["degenerate_feeds"] = deg

    # E1: can a non-ValueError escape stability_tpd?  Provoke with a broken
    # ln_phi (monkey-patched only inside this process; src/ untouched).
    class Boom(PR := type(pr)):
        def ln_phi(self, *a, **k):
            raise ZeroDivisionError("injected")
    boom = Boom(eos_pr.COMPONENTS, kij=eos_pr.K_IJ)
    out["injected_ZeroDivisionError"] = try_call(boom.stability_tpd, 300.0, 1e5, [0.5, 0.5])
    out["injected_in_flash"] = try_call(boom.flash, 300.0, 1e5, [0.5, 0.5])

    # E3: lnphi magnitude over a wide grid -> headroom before exp overflow
    rng = np.random.default_rng(0)
    maxabs = 0.0
    bad = 0
    for _ in range(4000):
        T = rng.uniform(250, 520)
        P = 10 ** rng.uniform(5, math.log10(5e7))
        z1 = rng.uniform(0.01, 0.99)
        z = np.array([z1, 1 - z1])
        roots, A, B = pr.z_roots(T, P, z)
        Z = pr.select_root(roots, A, B, "stable")
        lp, _ = pr.ln_phi(T, P, z, Z)
        maxabs = max(maxabs, float(np.max(np.abs(lp))))
        if np.max(np.abs(lp)) > 700:
            bad += 1
    out["lnphi_range"] = {"max_abs_lnphi": maxabs, "n_over_700": bad, "n": 4000}

    # E4: can a trial weight underflow to exactly 0?
    minw = math.inf
    n_zero = 0
    for _ in range(1500):
        T = rng.uniform(250, 520)
        P = 10 ** rng.uniform(5, math.log10(5e7))
        z1 = rng.uniform(0.05, 0.95)
        z = [z1, 1 - z1]
        zz, d = feed_d(pr, T, P, z)
        for w0, mode in ((zz * eos_pr._wilson_K(T, P, pr.components), "vapour"),
                         (zz / eos_pr._wilson_K(T, P, pr.components), "liquid")):
            w = w0 / w0.sum()
            for _ in range(300):
                params = pr.mixture_parameters(T, w, P)
                roots = pr._roots_from_params(params)
                Z = pr.select_root(roots, params.A, params.B, mode)
                lp, _ = pr.ln_phi(T, P, w, Z, params)
                lnW = d - lp
                lnW -= float(np.max(lnW))
                W = np.exp(lnW)
                wn = W / W.sum()
                minw = min(minw, float(np.min(wn)))
                n_zero += int(np.any(wn == 0.0))
                w = 0.5 * w + 0.5 * wn
    out["trial_weight_range"] = {"min_w": minw, "n_exact_zero_hits": n_zero, "n_trials": 3000}

    # E5: what is returned on max_iter exhaustion -- compare raw fixed point
    # and the damped iterate
    pr2 = make_pr()
    probe = []
    data = np.load(os.path.join(ROOT, "data/test_2048.npz"))
    for i in range(0, len(data["T"]), 7):
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        zz, d = feed_d(pr2, T, P, [z1, 1 - z1])
        for w0, mode in ((zz * eos_pr._wilson_K(T, P, pr2.components), "vapour"),):
            r = tpd_trial(pr2, T, P, zz, d, w0, mode, 300, 1e-10)
            if not r.converged:
                probe.append({"i": i, "T": T, "P_bar": P / 1e5, "z1": z1,
                              "tpd": r.tpd, "iters": r.iterations, "dnorm": r.dnorm})
    out["max_iter_exhausted"] = {"n_probe": len(probe), "examples": probe[:10]}
    write_json(os.path.join(OUT, "tpd_edgecases.json"), out)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str)[:6000])


if __name__ == "__main__":
    main()
