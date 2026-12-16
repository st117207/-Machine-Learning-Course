"""Stage-2A: cost of the *lazy* design used by `flash()` (no src/ changes).

In `flash()` the stability test only needs a *certificate*:

  * as soon as one start converges with `tpd <= ACTIVE` (clearly inside the
    two-phase region) the point is `unstable` and the two-phase flash is run;
  * a single-phase verdict requires *all four* starts to converge with
    `tpd >= THRESH` (and at least one at `tpd ~ 0`).

That is exactly the rule `audit_proposal_cost.py` tested, and it produced 16
class differences because "stop at -1e-3" could miss a start that finds a more
negative minimum.  This script checks whether those 16 differences matter for
the *verdict* (stable/unstable) or only for the *TPD value* -- and how many of
them would be caught by a cheap re-check (run the remaining starts only when
the best TPD is in [-ACTIVE, THRESH)).

Output: reports/audit/stage2a/proposal_cost_lazy.json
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

OUT = os.path.join(ROOT, "reports", "audit", "stage2a")
ACTIVE = -1.0e-3


def main():
    with open(os.path.join(OUT, "proposal_cost.json"), encoding="utf-8") as f:
        base = json.load(f)
    with open(os.path.join(ROOT, "reports", "audit", "stage1a", "maxiter_sweep.json"),
              encoding="utf-8") as f:
        ref = json.load(f)["test_2048_all"]["rows_by_maxiter"]["5000"]
    pr = make_pr()
    data = np.load(os.path.join(ROOT, "data", "test_2048.npz"))
    n_verdict_diff = 0
    n_value_only = 0
    n_grey = 0
    n_grey_caught = 0
    details = []
    for r in base["rows"]:
        i = r["i"]
        rt = ref[i]["tpd"]
        ref_cls = "inconclusive" if not np.isfinite(rt) else (
            "unstable" if rt < THRESH else "stable_single")
        if r["cls"] == ref_cls:
            continue
        # the lazy rule stopped early; the reference found a more negative tpd
        if ref_cls == "unstable" and r["tpd"] >= THRESH:
            n_verdict_diff += 1
        else:
            n_value_only += 1
        # would a "grey zone" re-check catch it?  the lazy rule stopped with
        # best tpd <= ACTIVE, which is NOT grey -> it would not.
        if ACTIVE < r["tpd"] < 0:
            n_grey += 1
        details.append({"i": i, "lazy_tpd": r["tpd"], "ref_tpd": rt,
                        "lazy": r["cls"], "ref": ref_cls,
                        "starts": r["starts"]})
    summary = {
        "n_class_diff_total": len(details),
        "n_verdict_diff_unstable_vs_single": n_verdict_diff,
        "n_value_only_same_verdict": n_value_only,
        "n_in_grey_zone": n_grey,
        "grey_rule": f"rerun all starts if {ACTIVE} < best_tpd < 0",
        "verdict": ("lazy active-set pruning is NOT SAFE for the verdict"
                    if n_verdict_diff else "lazy pruning preserves the verdict"),
        "details": details,
    }
    write_json(os.path.join(OUT, "proposal_cost_lazy.json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=1))
    print("details:", details[:5])


if __name__ == "__main__":
    main()
