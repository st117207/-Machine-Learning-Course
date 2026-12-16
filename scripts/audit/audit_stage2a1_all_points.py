"""Stage-2A.1, task 6: per-start reference data for *all* 2048 points.

``trivial_classes.json`` records only the 1094 two-phase points.  The 954
stable points are needed to check the 3-way rule and the ``stable_single``
certificate (all starts converged) against the reference.  This script runs
the same bit-identical replica (``trial_with_w``, 5000/1e-12, the Stage-2A
reference settings) on all 2048 points and stores the per-start fields.

Output: reports/audit/stage2a1/all_points_reference.json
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


def main():
    pr = make_pr()
    data = np.load(os.path.join(ROOT, "data", "test_2048.npz"))
    rows = []
    for i in range(len(data["T"])):
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        zz, d = feed_d(pr, T, P, np.array([z1, 1.0 - z1]))
        K = eos_pr._wilson_K(T, P, pr.components)
        starts = ((zz * K, "vapour"), (zz / K, "liquid"),
                  (zz * np.sqrt(K), "vapour"), (zz / np.sqrt(K), "liquid"))
        rec = {"i": i, "T": T, "P_bar": P / 1e5, "z1": z1,
               "tpd": [], "converged": [], "residual": [], "iterations": [],
               "dw": [], "stop": []}
        for w0, mode in starts:
            tpd, conv, w, it, dnorm, stop = trial_with_w(pr, T, P, zz, d, w0, mode, 5000, 1e-12)
            rec["tpd"].append(tpd)
            rec["converged"].append(bool(conv))
            rec["residual"].append(dnorm)
            rec["iterations"].append(it)
            rec["dw"].append(float(np.max(np.abs(w - zz))))
            rec["stop"].append(stop)
        rows.append(rec)
    write_json(os.path.join(OUT, "all_points_reference.json"),
               {"names": NAMES, "max_iter": 5000, "tol": 1e-12, "rows": rows})
    n_conv = [sum(r["converged"]) for r in rows]
    print("points:", len(rows), "all4 conv:", sum(c == 4 for c in n_conv),
          "none conv:", sum(c == 0 for c in n_conv),
          "hist:", {k: n_conv.count(k) for k in sorted(set(n_conv))})


if __name__ == "__main__":
    main()
