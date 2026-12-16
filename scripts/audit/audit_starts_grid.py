"""Stage-1A, Task 3 (supplement): initial-guess consistency on a full grid.

For every point of a T x P x z grid, all four production starts (max_iter=5000,
tol=1e-12) are compared on the *sign* of the minimised TPD (production
threshold -1e-8).  A disagreement means that one fixed point of the successive
substitution is missing or that the damping traps it near a trivial solution.

The same grid is also run with an extra safeguard -- Wilson liquid start
``z / K`` -- to quantify how often the production trial set matters.

Output: reports/audit/stage1a/starts_grid.json  (+ console summary)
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

OUT = os.path.join(ROOT, "reports", "audit", "stage1a")
Z = (0.1, 0.3, 0.5, 0.7, 0.9)
T = (250.0, 300.0, 350.0, 400.0, 450.0, 500.0)
P = np.logspace(0, math.log10(500), 40)


def sign(t):
    if not np.isfinite(t):
        return "nonfinite"
    return "unstable" if t < THRESH else "single"


def main():
    pr = make_pr()
    rows = []
    n_dis = 0
    for z1 in Z:
        for Tk in T:
            for pb in P:
                Pk = pb * 1e5
                zz, d = feed_d(pr, Tk, Pk, [z1, 1 - z1])
                K = eos_pr._wilson_K(Tk, Pk, pr.components)
                starts = ((zz * K, "vapour"), (zz / K, "liquid"),
                          (zz * np.sqrt(K), "vapour"), (zz / np.sqrt(K), "liquid"))
                res = []
                for w0, mode in starts:
                    r = tpd_trial(pr, Tk, Pk, zz, d, w0, mode, 5000, 1e-12)
                    res.append({"tpd": r.tpd, "conv": r.converged, "it": r.iterations})
                sg = [sign(r["tpd"]) for r in res]
                dis = len(set(sg)) > 1
                n_dis += dis
                if dis:
                    rows.append({"z1": z1, "T": Tk, "P_bar": float(pb), "signs": sg,
                                 "tpd": [r["tpd"] for r in res],
                                 "iters": [r["it"] for r in res],
                                 "conv": [r["conv"] for r in res]})
    summary = {"n_grid": len(Z) * len(T) * len(P), "n_sign_disagreement": n_dis,
               "z": list(Z), "T": list(T), "P_bar": [float(x) for x in P]}
    write_json(os.path.join(OUT, "starts_grid.json"), {"summary": summary, "disagreements": rows})
    print(json.dumps(summary, indent=1))
    for r in rows[:15]:
        print(r["z1"], r["T"], round(r["P_bar"], 2), r["signs"], [f"{x:.2e}" for x in r["tpd"]],
              r["iters"])


if __name__ == "__main__":
    main()
