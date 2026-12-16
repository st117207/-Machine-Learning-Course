"""Stage-1A, Task 2: max_iter sweep of the TPD minimisation.

Uses the SAME point set for every max_iter so the comparison is paired.

Point sets
----------
A. All 2048 test_2048 points (paired, full grid; the driver of the report).
B. All 70 test_2048 mismatches (paired).
C. The production "inconclusive at 300" subset (paired).

For every point and every max_iter in {300, 1000, 3000, 5000} we record:
  tpd, best trial, converged (of the best trial), all-4-converged, classification
  (single / unstable / nonfinite) under the production threshold -1e-8.

Outputs: reports/audit/stage1a/maxiter_sweep.json
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import (  # noqa: E402
    ROOT, THRESH, make_pr, row_from_npz, stability_instrumented, write_json,
)

OUT = os.path.join(ROOT, "reports", "audit", "stage1a")
MAX_ITERS = (300, 1000, 3000, 5000)
TOL = 1e-10


def cls(tpd):
    if not np.isfinite(tpd):
        return "nonfinite"
    return "unstable" if tpd < THRESH else "single"


def sweep(pr, pts, label):
    res = {}
    for mi in MAX_ITERS:
        out = []
        t0 = time.perf_counter()
        for (T, P, z1) in pts:
            tpd, best, trials = stability_instrumented(pr, T, P, [z1, 1 - z1], mi, TOL)
            out.append({
                "tpd": tpd,
                "cls": cls(tpd),
                "best_conv": bool(best.converged) if best else False,
                "all_conv": all(t.converged for t in trials),
                "best_it": best.iterations if best else 0,
                "best_stop": best.stop if best else "",
            })
        res[mi] = {"rows": out, "elapsed_s": time.perf_counter() - t0}
    # paired comparisons against the reference max_iter=5000
    ref = res[5000]["rows"]
    stats = {}
    for mi in MAX_ITERS:
        cur = res[mi]["rows"]
        n_cls_diff = sum(a["cls"] != b["cls"] for a, b in zip(cur, ref))
        n_tpd_diff_1e6 = sum(
            (np.isfinite(a["tpd"]) and np.isfinite(b["tpd"])) and abs(a["tpd"] - b["tpd"]) > 1e-6
            for a, b in zip(cur, ref)
        )
        stats[mi] = {
            "n_points": len(cur),
            "n_unstable": sum(r["cls"] == "unstable" for r in cur),
            "n_single": sum(r["cls"] == "single" for r in cur),
            "n_nonfinite": sum(r["cls"] == "nonfinite" for r in cur),
            "n_best_converged": sum(r["best_conv"] for r in cur),
            "n_all4_converged": sum(r["all_conv"] for r in cur),
            "n_not_converged": sum(not r["best_conv"] for r in cur),
            "n_cls_diff_vs_5000": n_cls_diff,
            "n_tpd_diff_gt_1e-6_vs_5000": n_tpd_diff_1e6,
            "max_abs_tpd_diff_vs_5000": float(np.nanmax([
                abs(a["tpd"] - b["tpd"]) for a, b in zip(cur, ref)
                if np.isfinite(a["tpd"]) and np.isfinite(b["tpd"])
            ]) if cur else 0.0),
            "elapsed_s": res[mi]["elapsed_s"],
        }
    return label, {"stats": stats, "rows_by_maxiter": {str(k): v["rows"] for k, v in res.items()}}


def main():
    pr = make_pr()
    data = row_from_npz(os.path.join(ROOT, "data/test_2048.npz"))
    all_pts = [(float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])) for i in range(len(data["T"]))]
    out = {}
    _, res_all = sweep(pr, all_pts, "test_2048_all")
    out["test_2048_all"] = res_all
    print("test_2048 done")
    # mismatch subset = where label != flash domain (recompute cheaply from stored JSON)
    import json
    mis = json.load(open(os.path.join(OUT, "test2048_mismatches.json"), encoding="utf-8"))
    mis_idx = [r["i"] for r in mis["rows"]]
    mis_pts = [all_pts[i] for i in mis_idx]
    _, res_mis = sweep(pr, mis_pts, "test_2048_mismatches")
    res_mis["indices"] = mis_idx
    out["test_2048_mismatches"] = res_mis
    print("mismatches done")
    # production-inconclusive subset at 300
    incon = [i for i, r in enumerate(res_all["rows_by_maxiter"]["300"]) if not r["all_conv"]]
    inc_pts = [all_pts[i] for i in incon]
    _, res_inc = sweep(pr, inc_pts, "inconclusive_at_300")
    res_inc["indices"] = incon
    out["inconclusive_at_300"] = res_inc
    print("inconclusive subset done, n =", len(incon))
    write_json(os.path.join(OUT, "maxiter_sweep.json"), out)


if __name__ == "__main__":
    main()
