"""Stage-1A, Task 3 (supplement): true near-critical points.

"Near critical" is located by the standard criterion -- the two outer cubic
roots (liquid-like / vapour-like) merge -- instead of by an arbitrary
|g_L - g_V| cutoff.  For every (T, z1) we scan P and find the P where the gap
between the outer roots is minimal and three real roots still exist.

Then each such point is re-run through stability (4 starts, 5000 iter) and the
full flash, so that the report can say whether TPD minimisation is numerically
safe where the PR model is known to be ill-conditioned.

Output: reports/audit/stage1a/critical_points.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import (  # noqa: E402
    ROOT, THRESH, eos_pr, make_pr, stability_instrumented, write_json,
)

OUT = os.path.join(ROOT, "reports", "audit", "stage1a")


def main():
    pr = make_pr()
    rows = []
    for z1 in (0.10, 0.30, 0.50, 0.70, 0.90):
        z = np.array([z1, 1 - z1])
        for T in (300.0, 380.0, 450.0):
            best = None
            for pb in np.linspace(1, 500, 999):
                P = pb * 1e5
                roots, A, B = pr.z_roots(T, P, z)
                if len(roots) < 2:
                    continue
                gap = float(roots[-1] - roots[0])
                if best is None or gap < best[0]:
                    best = (gap, pb, roots.copy())
            if best is None:
                rows.append({"z1": z1, "T": T, "found": False})
                continue
            gap, pb, roots = best
            P = pb * 1e5
            t300, b300, _ = stability_instrumented(pr, T, P, z, 300, 1e-10)
            t5000, b5000, _ = stability_instrumented(pr, T, P, z, 5000, 1e-12)
            fl = pr.flash(T, P, z)
            flf = pr.flash_two_phase(T, P, z)
            rows.append({
                "z1": z1, "T": T, "found": True, "P_bar": pb, "root_gap": gap,
                "n_roots": int(len(roots)), "roots": roots.tolist(),
                "tpd300": t300, "tpd5000": t5000,
                "conv300": bool(b300.converged), "conv5000": bool(b5000.converged),
                "cls300": "unstable" if t300 < THRESH else "single",
                "cls5000": "unstable" if t5000 < THRESH else "single",
                "flash_domain": int(fl.domain), "flash_success": bool(fl.success),
                "flash_beta": float(fl.beta), "flash_residual": float(fl.residual),
                "flash2p_success": bool(flf.success), "flash2p_beta": float(flf.beta),
            })
    write_json(os.path.join(OUT, "critical_points.json"), rows)
    for r in rows:
        if r.get("found"):
            print(f"z1={r['z1']:.2f} T={r['T']:.0f} P*={r['P_bar']:.2f} gap={r['root_gap']:.3e} "
                  f"tpd300={r['tpd300']:+.3e}({r['conv300']}) tpd5000={r['tpd5000']:+.3e}({r['conv5000']}) "
                  f"flash={r['flash_domain']}/{r['flash_success']} beta={r['flash_beta']:.3f} "
                  f"2p={r['flash2p_success']}/{r['flash2p_beta']:.3f}")
        else:
            print(f"z1={r['z1']:.2f} T={r['T']:.0f}: no 2-3 root region on P grid")


if __name__ == "__main__":
    main()
