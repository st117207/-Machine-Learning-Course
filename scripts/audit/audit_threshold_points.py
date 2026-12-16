"""Stage-1A, Task 2 (supplement): the two points where the -1e-8 cutoff matters.

`audit_smoke_grid.py` found 2/6840 grid points with -1e-4 <= tpd < -1e-8.
This script re-evaluates them with max_iter = 300/1000/3000/5000, tol = 1e-10
and 1e-12, and with the full flash, to see whether the sign near the cutoff is
numerically stable or whether it depends on the iteration count.

Output: reports/audit/stage1a/threshold_points.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import ROOT, THRESH, make_pr, stability_instrumented, write_json  # noqa: E402

OUT = os.path.join(ROOT, "reports", "audit", "stage1a")


def main():
    pr = make_pr()
    hits = []
    for z1 in np.round(np.arange(0.05, 1.0, 0.05), 2):
        for T in (250, 270, 290, 310, 330, 350, 370, 390, 420, 450, 480, 510):
            for pb in np.logspace(0, math.log10(500), 30):
                t, b, _ = stability_instrumented(pr, float(T), pb * 1e5, [z1, 1 - z1], 5000, 1e-12)
                if -1e-4 <= t < -1e-8:
                    hits.append((z1, float(T), float(pb)))
    rows = []
    for (z1, T, pb) in hits:
        rec = {"z1": z1, "T": T, "P_bar": pb, "runs": {}}
        for tol in (1e-10, 1e-12):
            for mi in (300, 1000, 3000, 5000):
                t, b, _ = stability_instrumented(pr, T, pb * 1e5, [z1, 1 - z1], mi, tol)
                rec["runs"][f"mi{mi}_tol{tol:g}"] = {
                    "tpd": t, "conv": bool(b.converged), "it": b.iterations,
                    "cls": "unstable" if t < THRESH else "single"}
        fl = pr.flash(T, pb * 1e5, [z1, 1 - z1])
        rec["flash"] = {"domain": int(fl.domain), "success": bool(fl.success),
                        "beta": float(fl.beta), "residual": float(fl.residual)}
        rows.append(rec)
    write_json(os.path.join(OUT, "threshold_points.json"), {"n_hits": len(hits), "rows": rows})
    for r in rows:
        print(r["z1"], r["T"], round(r["P_bar"], 3), "flash", r["flash"])
        for k, v in r["runs"].items():
            print("   ", k, f"{v['tpd']:+.6e}", v["conv"], v["it"], v["cls"])


if __name__ == "__main__":
    main()
