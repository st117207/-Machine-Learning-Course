"""Stage-2A.1, task 6: reproducibility of the fast-mode discrepancy (report 09 §8.4).

Report 09 §8.4 claims that the "fast mode" ``starts=("zK", "z/K"),
escalate_iter=None`` differs from the full v2 design on 3/2048 points
(i = 591, 1326, 1691), all "stable_single -> inconclusive".  The cited
measurement, ``proposal_cost.json``, is *not* the fast mode: it is the
two-stage proposal with the **active-set pruning** (early exit when the best
TPD is <= -1e-3), and its 3 "stable_single -> inconclusive" points are exactly
the fast-mode ones (the pruning never fires on them).

This script runs the literal fast mode (two starts, no escalation) and
compares it with the full v2 run, to give a reproducible number.

Output: reports/audit/stage2a1/fast_mode_check.json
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

OUT = os.path.join(ROOT, "reports", "audit", "stage2a1")


def classify(trials):
    conv = [t for t in trials if t.converged]
    if not conv:
        return "inconclusive", math.inf
    tpd_min = min(t.tpd for t in conv)
    if tpd_min < THRESH:
        return "unstable", tpd_min
    if all(t.converged for t in trials):
        return "stable_single", tpd_min
    return "inconclusive", tpd_min


def main():
    pr = make_pr()
    data = np.load(os.path.join(ROOT, "data", "test_2048.npz"))
    N = len(data["T"])
    v2 = json.load(open(os.path.join(ROOT, "reports", "audit", "stage2a",
                                     "proposal_cost_v2.json"), encoding="utf-8"))
    rows = []
    for i in range(N):
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        zz, d = feed_d(pr, T, P, [z1, 1 - z1])
        K = eos_pr._wilson_K(T, P, pr.components)
        starts = ((zz * K, "vapour"), (zz / K, "liquid"))
        trials = [tpd_trial(pr, T, P, zz, d, w0, mode, 300, 1e-10)
                  for w0, mode in starts]
        cls, tpd = classify(trials)
        rows.append({"i": i, "cls": cls, "tpd": tpd,
                     "per_start": [{"conv": t.converged, "it": t.iterations,
                                    "tpd": t.tpd} for t in trials]})
    diffs = []
    for r in rows:
        ref = v2["rows"][r["i"]]["cls"]
        if r["cls"] != ref:
            diffs.append({"i": r["i"], "fast": r["cls"], "v2": ref,
                          "fast_tpd": r["tpd"], "v2_tpd": v2["rows"][r["i"]]["tpd"],
                          "n_fast_converged": sum(s["conv"] for s in r["per_start"])})
    summary = {
        "N": N,
        "fast_class_counts": {c: sum(r["cls"] == c for r in rows)
                              for c in ("stable_single", "unstable", "inconclusive")},
        "n_diff_vs_v2": len(diffs),
        "n_diff_fast_stable_v2_not": sum(1 for x in diffs
                                         if x["fast"] == "stable_single"),
        "n_diff_fast_unstable_v2_not": sum(1 for x in diffs
                                           if x["fast"] == "unstable"),
        "diffs": diffs,
    }
    write_json(os.path.join(OUT, "fast_mode_check.json"),
               {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
