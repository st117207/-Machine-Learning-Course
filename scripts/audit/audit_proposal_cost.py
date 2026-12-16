"""Stage-2A: cost and correctness of the proposed TPD design (no src/ changes).

Replicates the proposed ``stability_state`` logic on the stored test_2048:

  1. run trial #0 (``z*K``, vapour) with max_iter=300;
  2. if ``tpd0 >= 0``  -> early exit (stable single-phase candidate);
  3. otherwise run the remaining three starts, with a *pruning* rule: skip a
     start if the best TPD found so far is already <= -1e-3 (active-set
     convergence: the minimiser is inside the two-phase region, the sign is
     settled);
  4. classify with the rule of reports/09.

Records per point: starts run, inner iterations, wall time, class; compares the
class with the full 4-start reference (max_iter=5000, tol=1e-12).

Output: reports/audit/stage2a/proposal_cost.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import (  # noqa: E402
    ROOT, THRESH, eos_pr, feed_d, make_pr, tpd_trial, write_json,
)

OUT = os.path.join(ROOT, "reports", "audit", "stage2a")
ACTIVE_TOL = -1.0e-3      # "clearly inside the two-phase region"
ZERO_TOL = 1.0e-10        # |tpd| below this = trivial minimum (w ~ z)


def classify(tpd, converged, n_ok, n_fail, n_total, all_starts_conv):
    if not np.isfinite(tpd):
        return "inconclusive"
    if tpd < THRESH:
        if not converged:
            return "inconclusive"
        return "unstable"
    # tpd >= threshold (single-phase candidate)
    if not converged:
        return "inconclusive"
    if not all_starts_conv:
        return "inconclusive"
    return "stable_single"


def proposal(pr, T, P, z, max_iter=300, tol=1e-10):
    zz, d = feed_d(pr, T, P, z)
    K = eos_pr._wilson_K(T, P, pr.components)
    starts = ((zz * K, "vapour"), (zz / K, "liquid"),
              (zz * np.sqrt(K), "vapour"), (zz / np.sqrt(K), "liquid"))
    trials = []
    inner = 0
    t0 = time.perf_counter()
    # stage 1: vapour-like Wilson start only
    t = tpd_trial(pr, T, P, zz, d, *starts[0], max_iter, tol)
    inner += t.iterations
    trials.append(t)
    if not (np.isfinite(t.tpd) and t.tpd < THRESH):
        best = t
        n_ok, n_fail = int(t.converged), int(not t.converged)
        if t.converged:
            # a positive vapour-like start is a *candidate*; other starts must
            # confirm (trivial minima from z*K are common in the two-phase
            # region only when tpd<0, so for tpd>=0 the liquid start is run)
            t2 = tpd_trial(pr, T, P, zz, d, *starts[1], max_iter, tol)
            inner += t2.iterations
            trials.append(t2)
            n_ok += int(t2.converged)
            n_fail += int(not t2.converged)
            best = t if (np.isfinite(t.tpd) and (not np.isfinite(t2.tpd) or t.tpd <= t2.tpd)) else t2
            if np.isfinite(t2.tpd) and t2.tpd < best.tpd:
                best = t2
        elapsed = time.perf_counter() - t0
        all_conv = all(x.converged for x in trials)
        cls = classify(best.tpd, best.converged, n_ok, n_fail, 2, all_conv)
        return {"cls": cls, "tpd": best.tpd, "starts": len(trials), "inner": inner,
                "elapsed": elapsed, "best_conv": best.converged, "all_conv": all_conv}
    # stage 2: remaining starts with pruning
    best = t
    n_ok, n_fail = int(t.converged), int(not t.converged)
    for w0, mode in starts[1:]:
        if np.isfinite(best.tpd) and best.tpd <= ACTIVE_TOL:
            break
        x = tpd_trial(pr, T, P, zz, d, w0, mode, max_iter, tol)
        inner += x.iterations
        trials.append(x)
        n_ok += int(x.converged)
        n_fail += int(not x.converged)
        if np.isfinite(x.tpd) and (not np.isfinite(best.tpd) or x.tpd < best.tpd):
            best = x
    elapsed = time.perf_counter() - t0
    all_conv = all(x.converged for x in trials)
    cls = classify(best.tpd, best.converged, n_ok, n_fail, len(trials), all_conv)
    return {"cls": cls, "tpd": best.tpd, "starts": len(trials), "inner": inner,
            "elapsed": elapsed, "best_conv": best.converged, "all_conv": all_conv}


def main():
    pr = make_pr()
    data = np.load(os.path.join(ROOT, "data", "test_2048.npz"))
    N = len(data["T"])
    rows = []
    t_start = time.perf_counter()
    for i in range(N):
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        r = proposal(pr, T, P, [z1, 1 - z1])
        r["i"] = i
        rows.append(r)
    total = time.perf_counter() - t_start
    ref = json.load(open(os.path.join(ROOT, "reports", "audit", "stage1a",
                                      "maxiter_sweep.json"), encoding="utf-8"))
    ref_rows = ref["test_2048_all"]["rows_by_maxiter"]["5000"]
    n_cls_diff = 0
    diffs = []
    for r in rows:
        rt = ref_rows[r["i"]]["tpd"]
        if np.isfinite(rt):
            ref_cls = "unstable" if rt < THRESH else "stable_single"
        else:
            ref_cls = "inconclusive"
        if r["cls"] != ref_cls:
            n_cls_diff += 1
            diffs.append({"i": r["i"], "cls": r["cls"], "ref": ref_cls,
                          "tpd": r["tpd"], "tpd_ref": rt})
    summary = {
        "N": N,
        "total_s": total,
        "ms_per_point": 1000.0 * total / N,
        "class_counts": {c: sum(r["cls"] == c for r in rows)
                         for c in ("stable_single", "unstable", "inconclusive")},
        "starts_hist": {str(k): sum(r["starts"] == k for r in rows) for k in (1, 2, 3, 4)},
        "mean_inner": float(np.mean([r["inner"] for r in rows])),
        "median_inner": float(np.median([r["inner"] for r in rows])),
        "n_class_diff_vs_ref": n_cls_diff,
        "class_diffs": diffs[:20],
        "active_tol": ACTIVE_TOL,
        "zero_tol": ZERO_TOL,
    }
    write_json(os.path.join(OUT, "proposal_cost.json"), {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
