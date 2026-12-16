"""Stage-2A: cost/correctness of the *revised* TPD design (no src/ changes).

The first draft (``audit_proposal_cost.py``) used an active-set rule
"stop when the best TPD is <= -1e-3".  On 2048 points that produced **16**
misclassifications against the max_iter=5000 reference, because a start can
still find a *more negative* minimum than the one that triggered the stop.

This script tests the revised rule:

  * every start runs until convergence (max_iter=300, tol=1e-10);
  * no active-set pruning;
  * a start that exhausts max_iter is retried **once** with max_iter=3000,
    and only that start (the "escalation" of the design);
  * classification per reports/09 §4.

It also measures the cost of the "all four starts" rule so that the design
document can state the price of removing the pruning.

Output: reports/audit/stage2a/proposal_cost_v2.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import (  # noqa: E402
    ROOT, THRESH, eos_pr, feed_d, make_pr, tpd_trial, write_json,
)

OUT = os.path.join(ROOT, "reports", "audit", "stage2a")
ESCALATED_MAX_ITER = 3000


def classify(tpd, converged, all_conv):
    if not np.isfinite(tpd):
        return "inconclusive"
    if tpd < THRESH:
        return "unstable" if converged else "inconclusive"
    return "stable_single" if (converged and all_conv) else "inconclusive"


def stability_v2(pr, T, P, z, max_iter=300, tol=1e-10):
    zz, d = feed_d(pr, T, P, z)
    K = eos_pr._wilson_K(T, P, pr.components)
    starts = ((zz * K, "vapour"), (zz / K, "liquid"),
              (zz * np.sqrt(K), "vapour"), (zz / np.sqrt(K), "liquid"))
    t0 = time.perf_counter()
    trials, inner, escalated = [], 0, 0
    for w0, mode in starts:
        t = tpd_trial(pr, T, P, zz, d, w0, mode, max_iter, tol)
        inner += t.iterations
        if not t.converged:
            escalated += 1
            t2 = tpd_trial(pr, T, P, zz, d, w0, mode, ESCALATED_MAX_ITER, tol)
            inner += t2.iterations
            if t2.converged or (np.isfinite(t2.tpd) and (not np.isfinite(t.tpd) or t2.tpd < t.tpd)):
                t = t2
        trials.append(t)
    elapsed = time.perf_counter() - t0
    finite = [t for t in trials if np.isfinite(t.tpd)]
    best = min(finite, key=lambda t: t.tpd) if finite else None
    all_conv = all(t.converged for t in trials)
    cls = classify(best.tpd if best else math.inf, best.converged if best else False, all_conv)
    return {"cls": cls, "tpd": best.tpd if best else math.inf,
            "tpd_conv": bool(best.converged) if best else False,
            "all_conv": all_conv, "inner": inner, "escalated": escalated,
            "elapsed": elapsed,
            "per_start": [{"conv": t.converged, "it": t.iterations, "tpd": t.tpd}
                          for t in trials]}


import math  # noqa: E402  (used above in classify call)


def main():
    pr = make_pr()
    data = np.load(os.path.join(ROOT, "data", "test_2048.npz"))
    N = len(data["T"])
    rows = []
    t0 = time.perf_counter()
    for i in range(N):
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        r = stability_v2(pr, T, P, [z1, 1 - z1])
        r["i"] = i
        rows.append(r)
    total = time.perf_counter() - t0
    ref = json.load(open(os.path.join(ROOT, "reports", "audit", "stage1a",
                                      "maxiter_sweep.json"), encoding="utf-8"))
    ref_rows = ref["test_2048_all"]["rows_by_maxiter"]["5000"]
    diffs = []
    for r in rows:
        rt = ref_rows[r["i"]]["tpd"]
        ref_cls = "inconclusive" if not np.isfinite(rt) else (
            "unstable" if rt < THRESH else "stable_single")
        if r["cls"] != ref_cls:
            diffs.append({"i": r["i"], "cls": r["cls"], "ref": ref_cls,
                          "tpd": r["tpd"], "tpd_ref": rt, "all_conv": r["all_conv"]})
    summary = {
        "N": N, "total_s": total, "ms_per_point": 1000.0 * total / N,
        "class_counts": {c: sum(r["cls"] == c for r in rows)
                         for c in ("stable_single", "unstable", "inconclusive")},
        "n_escalated_points": sum(r["escalated"] > 0 for r in rows),
        "mean_inner": float(np.mean([r["inner"] for r in rows])),
        "median_inner": float(np.median([r["inner"] for r in rows])),
        "n_class_diff_vs_ref": len(diffs), "class_diffs": diffs,
        "escalated_max_iter": ESCALATED_MAX_ITER,
    }
    write_json(os.path.join(OUT, "proposal_cost_v2.json"), {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
