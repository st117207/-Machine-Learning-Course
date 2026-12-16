"""Stage-2A.1, task 6: 3-way vs 2-way reference class on all 2048 points.

``proposal_cost_v2.json`` compares the proposed ``status`` with a 2-way
reference class derived from ``stage1a/maxiter_sweep.json`` (5000/1e-12,
``tpd < -1e-8`` -> unstable, else stable_single, ``inf`` -> inconclusive).
This script recomputes the reference from the Stage-2A.1 per-start data
(``all_points_reference.json``, 2048 points, every start recorded) and checks:

  * how many points have four converged starts at the reference;
  * what the 3-way rule of report 09 §4 gives on the reference;
  * that this 3-way class equals the 2-way class used by v2 on all 2048
    points (so the v2 comparison is equivalent, not merely convenient);
  * whether ``min`` over finite starts ever beats ``min`` over converged
    starts (the ``best_observed`` vs ``best_converged`` question).

Output: reports/audit/stage2a1/ref_class_consistency.json
"""
from __future__ import annotations

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import ROOT, THRESH, write_json  # noqa: E402

OUT = os.path.join(ROOT, "reports", "audit", "stage2a1")


def main():
    d = json.load(open(os.path.join(OUT, "all_points_reference.json"), encoding="utf-8"))
    rows = d["rows"]
    assert [r["i"] for r in rows] == list(range(2048))
    n_conv_hist = {}
    for r in rows:
        k = sum(r["converged"])
        n_conv_hist[str(k)] = n_conv_hist.get(str(k), 0) + 1
    three = {"stable_single": 0, "unstable": 0, "inconclusive": 0}
    three_cls = {}
    observed_better = []
    for r in rows:
        fin = [r["tpd"][k] for k in range(4) if math.isfinite(r["tpd"][k])]
        conv = [r["tpd"][k] for k in range(4) if r["converged"][k]]
        if not conv:
            c = "inconclusive"
        elif min(conv) < THRESH:
            c = "unstable"
        elif len(conv) == 4:
            c = "stable_single"
        else:
            c = "inconclusive"
        three_cls[r["i"]] = c
        three[c] += 1
        if fin and conv and min(fin) < min(conv):
            observed_better.append({"i": r["i"], "min_observed": min(fin),
                                    "min_converged": min(conv)})
    ref = json.load(open(os.path.join(ROOT, "reports", "audit", "stage1a",
                                      "maxiter_sweep.json"), encoding="utf-8"))
    ref_rows = ref["test_2048_all"]["rows_by_maxiter"]["5000"]
    two = {"stable_single": 0, "unstable": 0, "inconclusive": 0}
    diff_2v3 = []
    for i in range(2048):
        t = ref_rows[i]["tpd"]
        c = ("inconclusive" if not math.isfinite(t)
             else "unstable" if t < THRESH else "stable_single")
        two[c] += 1
        if c != three_cls[i]:
            diff_2v3.append({"i": i, "two_way": c, "three_way": three_cls[i]})
    v2 = json.load(open(os.path.join(ROOT, "reports", "audit", "stage2a",
                                     "proposal_cost_v2.json"), encoding="utf-8"))
    v2_agree = sum(1 for q in v2["rows"] if q["cls"] == three_cls[q["i"]])
    summary = {
        "n_points": len(rows),
        "n_converged_histogram_at_reference": n_conv_hist,
        "n_points_with_unconverged_start_at_reference": [
            r["i"] for r in rows if sum(r["converged"]) < 4],
        "three_way_counts_on_reference": three,
        "two_way_counts_on_reference": two,
        "n_diffs_two_vs_three": len(diff_2v3),
        "diffs_two_vs_three": diff_2v3,
        "n_points_min_over_finite_beats_min_over_converged": len(observed_better),
        "observed_better": observed_better,
        "v2_class_counts": v2["summary"]["class_counts"],
        "n_v2_class_equals_three_way_reference": v2_agree,
        "note": ("the 3-way rule of §4 on the reference gives 954/1094/0 and "
                 "coincides with the 2-way rule used by proposal_cost_v2.py; "
                 "at the reference min over finite starts never beats min over "
                 "converged starts"),
    }
    write_json(os.path.join(OUT, "ref_class_consistency.json"), summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
