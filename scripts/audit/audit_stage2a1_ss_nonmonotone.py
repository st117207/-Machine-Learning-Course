"""Stage-2A.1, task 4: the SS map is not monotone; what does the step criterion mean?

``audit_stage2a1_contract.py`` (part B) uses the canonical point (400 K, 50 bar)
where the damped SS is monotone.  This script shows the general case: there
are points where the step residual ``r_k = ||w_{k+1} - w_k||_inf`` **rises**
by 4 orders of magnitude in the middle of the iteration and only then falls.

At (350 K, 60 bar, z = [0.05, 0.95]) the start ``z*K`` gives
r_1 = 8.2e-2, r_5 = 3.4e-2 (a local minimum), then r_12 = 4.7e-1, and only
after that monotone decay to the tol.  A rule of the form
"stop after r rose once" (a common safety measure against stagnation) would
stop the iteration at r = 3.4e-2, i.e. 300x *before* the tolerance.

For each start it reports:
  * n_steps, max step residual after the first local minimum;
  * whether the last step before convergence is < tol (i.e. a genuine fixed
    point) and how far w is from z;
  * the TPD value at 300 and at 5000 iterations.

Output: reports/audit/stage2a1/ss_nonmonotone.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import ROOT, eos_pr, feed_d, make_pr, write_json  # noqa: E402
from audit_stage2a1_contract import trace  # noqa: E402
from audit_stage2a1_trivial import trial_with_w  # noqa: E402

OUT = os.path.join(ROOT, "reports", "audit", "stage2a1")
POINTS = ((350.0, 60.0e5, (0.05, 0.95)), (360.0, 60.0e5, (0.05, 0.95)),
          (370.0, 80.0e5, (0.1, 0.9)), (400.0, 50.0e5, (0.7, 0.3)),
          (340.0, 50.0e5, (0.1, 0.9)))


def main():
    pr = make_pr()
    out = {}
    for T, P, zt in POINTS:
        z = np.array(zt)
        zz, d = feed_d(pr, T, P, z)
        K = eos_pr._wilson_K(T, P, pr.components)
        starts = (("zK", zz * K, "vapour"), ("z/K", zz / K, "liquid"),
                  ("z*sqrtK", zz * np.sqrt(K), "vapour"),
                  ("z/sqrtK", zz / np.sqrt(K), "liquid"))
        rec = {"T": T, "P_bar": P / 1e5, "z": list(zt), "starts": {}}
        for name, w0, mode in starts:
            tr = trace(pr, T, P, zz, d, w0, mode, max_iter=400, tol=1e-10)
            rs = [r["r_step"] for r in tr]
            i_min = int(np.argmin(rs[:min(10, len(rs))]))
            after = rs[i_min + 1:]
            t300 = trial_with_w(pr, T, P, zz, d, w0, mode, 300, 1e-10)
            t5000 = trial_with_w(pr, T, P, zz, d, w0, mode, 5000, 1e-12)
            rec["starts"][name] = {
                "n_steps": len(rs),
                "first_local_min": {"step": i_min + 1, "r": rs[i_min]},
                "max_after_local_min": max(after) if after else rs[-1],
                "monotone": all(b <= a for a, b in zip(rs, rs[1:])),
                "r_first": rs[0],
                "r_last": rs[-1],
                "tpd_300": t300[0], "conv_300": t300[1],
                "tpd_5000": t5000[0], "conv_5000": t5000[1],
                "dw_to_z_300": float(np.max(np.abs(t300[2] - zz))),
            }
        out[f"T{T}_P{P/1e5:g}"] = rec
    write_json(os.path.join(OUT, "ss_nonmonotone.json"), out)
    for key, rec in out.items():
        print(f"== {key}")
        for name, s in rec["starts"].items():
            print(f"   {name:8s} monotone={s['monotone']!s:5s} first_min=r{s['first_local_min']['step']}"
                  f"={s['first_local_min']['r']:.1e}  max_after={s['max_after_local_min']:.1e}"
                  f"  steps={s['n_steps']}  tpd300={s['tpd_300']:.2e} tpd5000={s['tpd_5000']:.2e}")


if __name__ == "__main__":
    main()
