"""Stage-1A, Task 3 (supplement): is the 1e-8 threshold ever material?

The production cutoff is `tpd >= -1e-8 -> single`.  If the minimised TPD is
either ~0 (trivial fixed point w = z, single phase) or O(1e-3)..O(1) (genuine
two-phase split), then the exact value of the cutoff is irrelevant.

This script scans a wide T x P x z grid, minimises TPD with max_iter=5000 and
tol=1e-12, and histograms the distance to the cutoff.  A point is "material"
if -1e-4 < tpd < 0: there the sign/scale of the numerical error could flip
the classification.

Output: reports/audit/stage1a/threshold_materiality.json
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
    tpd = []
    for z1 in np.round(np.arange(0.05, 1.0, 0.05), 2):
        for T in (250, 270, 290, 310, 330, 350, 370, 390, 420, 450, 480, 510):
            for pb in np.logspace(0, math.log10(500), 30):
                t, b, _ = stability_instrumented(pr, float(T), pb * 1e5, [z1, 1 - z1], 5000, 1e-12)
                tpd.append(t)
    tpd = np.array(tpd)
    fin = tpd[np.isfinite(tpd)]
    bins = {
        "tpd>=0 (single)": int((fin >= 0).sum()),
        "-1e-8<=tpd<0 (single, near cutoff)": int(((fin < 0) & (fin >= THRESH)).sum()),
        "-1e-4<=tpd<-1e-8 (unstable, near cutoff)": int(((fin < THRESH) & (fin >= -1e-4)).sum()),
        "-1e-2<=tpd<-1e-4": int(((fin < -1e-4) & (fin >= -1e-2)).sum()),
        "tpd<-1e-2 (clearly two-phase)": int((fin < -1e-2).sum()),
        "non-finite": int((~np.isfinite(tpd)).sum()),
    }
    near = fin[(fin > -1e-3) & (fin < 0)]
    out = {"n_grid": len(tpd), "bins": bins,
           "min_negative_tpd": float(fin.min()),
           "closest_negative_to_zero": float(np.max(fin[fin < 0])) if (fin < 0).any() else None,
           "max_abs_tpd_among_near": float(np.max(np.abs(near))) if near.size else None}
    write_json(os.path.join(OUT, "threshold_materiality.json"), out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
