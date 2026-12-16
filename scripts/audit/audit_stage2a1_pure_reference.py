"""Stage-2A.1, task 2b: PR pure-component cubic vs. independent PR reference.

The project's ``_roots_from_params`` returns only roots with ``Z > B``.  At
moderate P and T < Tc a *third* real root exists but lies inside ``0 < Z < B``
and is discarded.  ``_roots_from_params`` also drops the "numeric safety net"
when a root is *below* B (``real > B`` filter).  This script checks the
consequence for the PR saturation pressure of pure components against an
independent PR cubic solved with ``numpy.roots`` (no filter).

For every T it reports:
  * number of roots kept by the project;
  * number of real roots of the full cubic;
  * Z of the discarded root(s) and whether Z < B;
  * the PR Psat from the project's kept roots (None if unavailable);
  * the PR Psat from the full cubic (Maxwell, equal fugacity of the outer roots);
  * the accepted literature Psat (exact values, CRC/NIST) for context.

Output: reports/audit/stage2a1/pure_reference.json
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

# Literature saturation pressures (exact, well-known values).
LIT = {
    ("CH4", 110.0): 1.02,    # bar
    ("CH4", 130.0): 2.97,
    ("CH4", 160.0): 13.34,
    ("C7H16", 300.0): 6.89,
    ("C7H16", 380.0): 27.6,
}


def full_roots(A, B):
    coeff = [1.0, -(1.0 - B), A - 3.0 * B * B - 2.0 * B, -(A * B - B * B - B**3)]
    r = np.roots(coeff)
    real = r[np.abs(r.imag) < 1e-12].real
    return np.sort(real)


def lnphi_pure(Z, A, B, k, bi_over_b):
    logterm = math.log((Z + (1 + math.sqrt(2)) * B) / (Z + (1 - math.sqrt(2)) * B))
    return bi_over_b * (Z - 1.0) - math.log(Z - B) - A / (2 * math.sqrt(2) * B) * (
        2.0 - bi_over_b) * logterm


def psat_full(pr, name, T, roots_fn):
    k = 0 if name == "CH4" else 1
    x = np.zeros(2)
    x[k] = 1.0
    c = pr.components[k]

    def gap(P):
        params = pr.mixture_parameters(T, x, P)
        roots = roots_fn(params.A, params.B)
        if roots.size < 2:
            return None
        # outer roots, but both must be physical (Z > B)
        if roots[0] <= params.B:
            return None
        lnphi_l = lnphi_pure(roots[0], params.A, params.B, k, params.bi[k] / params.b)
        lnphi_v = lnphi_pure(roots[-1], params.A, params.B, k, params.bi[k] / params.b)
        return lnphi_l - lnphi_v

    grid = np.logspace(math.log10(0.02 * c.Pc), math.log10(0.999 * c.Pc), 4000)
    prev = None
    brackets = []
    for P in grid:
        v = gap(float(P))
        if v is None:
            prev = None
            continue
        if prev is not None and prev[1] * v <= 0.0 and abs(prev[1] - v) > 0.0:
            brackets.append((prev[0], float(P)))
        prev = (float(P), v)
    if not brackets:
        return None
    lo, hi = brackets[-1]
    glo = gap(lo)
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        v = gap(mid)
        if v is None:
            return None
        if v * glo <= 0.0:
            hi = mid
        else:
            lo = mid
            glo = v
        if hi / lo - 1.0 < 1e-12:
            break
    return math.sqrt(lo * hi)


def main():
    pr = make_pr()
    rows = []
    for name, T in (("CH4", 110.0), ("CH4", 130.0), ("CH4", 160.0),
                    ("C7H16", 300.0), ("C7H16", 380.0)):
        k = 0 if name == "CH4" else 1
        x = np.zeros(2)
        x[k] = 1.0
        # inspect the cubic near the literature Psat
        Plit = LIT[(name, T)] * 1e5
        params = pr.mixture_parameters(T, x, Plit)
        kept = pr._roots_from_params(params)
        full = full_roots(params.A, params.B)
        discarded = [float(z) for z in full if z not in set(np.round(kept, 15))]
        row = {
            "component": name, "T": T, "P_lit_bar": LIT[(name, T)],
            "A": params.A, "B": params.B,
            "n_kept": int(kept.size), "kept_Z": [float(z) for z in kept],
            "n_full_real": int(full.size), "full_Z": [float(z) for z in full],
            "discarded_Z": discarded,
            "discarded_below_B": [bool(z < params.B) for z in discarded],
            "Psat_kept_bar": None,
            "Psat_full_bar": None,
        }
        ps_kept = psat_full(pr, name, T, lambda A, B: pr._roots_from_params(
            type(params)(T=T, P=1.0, x=x, ai=params.ai, bi=params.bi, aij=params.aij,
                         a=params.a, b=params.b, aT=params.aT, aTT=params.aTT, A=A, B=B)))
        ps_full = psat_full(pr, name, T, full_roots)
        row["Psat_kept_bar"] = None if ps_kept is None else ps_kept / 1e5
        row["Psat_full_bar"] = None if ps_full is None else ps_full / 1e5
        if ps_full is not None:
            row["Psat_full_over_lit"] = ps_full / 1e5 / LIT[(name, T)]
        rows.append(row)
    write_json(os.path.join(OUT, "pure_reference.json"), {"rows": rows})
    for r in rows:
        print(json.dumps(r, default=str))


if __name__ == "__main__":
    main()
