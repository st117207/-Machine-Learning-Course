"""Stage-2A.1, task 2c: PR pure-component cubic — where is the third root?

At T = 380 K the pure n-C7H16 cubic has **one** real root over the whole
subcritical pressure range, so the project cannot see an L-V coexistence at
all, while the literature saturation pressure is 27.6 bar.  The last two roots
annihilate *above* the critical pressure of the *cubic* (pseudo-critical),
not above the true critical point.  This script locates that pseudo-critical
pressure for both components and compares it with the real Pc.

Also checks: does ``_roots_from_params`` ever drop a root with Z < B?
(the ``real > B + 1e-12`` filter).

Output: reports/audit/stage2a1/pure_pseudocritical.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import ROOT, make_pr, write_json  # noqa: E402

OUT = os.path.join(ROOT, "reports", "audit", "stage2a1")


def n_roots(pr, name, T, P):
    k = 0 if name == "CH4" else 1
    x = np.zeros(2)
    x[k] = 1.0
    return int(pr._roots_from_params(pr.mixture_parameters(T, x, P)).size)


def pseudo_pc(pr, name, T):
    """Largest P at which the cubic has three real roots (bisection on log P)."""
    lo, hi = 1.0e3, 5.0 * (pr.components[0] if name == "CH4" else pr.components[1]).Pc
    if n_roots(pr, name, T, lo) < 3:
        return None
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if n_roots(pr, name, T, mid) >= 3:
            lo = mid
        else:
            hi = mid
    return lo


def main():
    pr = make_pr()
    out = {}
    for name in ("CH4", "C7H16"):
        c = pr.components[0] if name == "CH4" else pr.components[1]
        temps = (110.0, 130.0, 160.0, 185.0) if name == "CH4" else (300.0, 380.0, 450.0, 530.0)
        rows = []
        for T in temps:
            p = pseudo_pc(pr, name, T)
            rows.append({"T": T, "pseudo_Pc_bar": None if p is None else p / 1e5,
                         "Pc_bar": c.Pc / 1e5})
        out[name] = {"Tc": c.Tc, "Pc_bar": c.Pc / 1e5, "rows": rows}

    # how often is a root dropped because Z <= B?  scan a wide grid
    dropped = 0
    total = 0
    for name in ("CH4", "C7H16"):
        k = 0 if name == "CH4" else 1
        x = np.zeros(2)
        x[k] = 1.0
        for T in np.linspace(80.0, 0.95 * pr.components[k].Tc, 40):
            for Pb in np.logspace(-1, 2.5, 80):
                params = pr.mixture_parameters(float(T), x, float(Pb) * 1e5)
                coeff = [1.0, -(1.0 - params.B), params.A - 3.0 * params.B**2 - 2.0 * params.B,
                         -(params.A * params.B - params.B**2 - params.B**3)]
                r = np.roots(coeff)
                real = r[np.abs(r.imag) < 1e-12].real
                total += 1
                if real.size > pr._roots_from_params(params).size:
                    dropped += 1
    out["scan"] = {"n_states": total, "n_states_with_root_dropped_by_Z_gt_B": dropped}
    write_json(os.path.join(OUT, "pure_pseudocritical.json"), out)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
