"""Stage-2A.1, task 3: how often is ``best_converged`` != ``best_observed``?

Report 09 defines ``StabilityResult.best`` as "the start that gave the minimum"
and test T4 expects ``best.converged is False``.  That is only consistent if
``best`` is chosen over **all finite** trials (``best_observed``), not over the
converged ones (``best_converged``).  On the reference run (5000/1e-12) every
best start happens to converge, so the question is: on the *production*
settings (300/1e-10, and 300 + escalation 3000) are there points where the
smallest finite TPD belongs to a non-converged start?

The same data source as ``proposal_cost_v2.json`` is used (``rows[].per_start``
holds the final trial of each start after escalation).

Output: reports/audit/stage2a1/best_definition.json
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
    v2 = json.load(open(os.path.join(ROOT, "reports", "audit", "stage2a",
                                     "proposal_cost_v2.json"), encoding="utf-8"))
    diff = []
    best_obs_unconv = []
    for r in v2["rows"]:
        ps = r["per_start"]
        conv = [s for s in ps if s["conv"] and np_isfinite(s["tpd"])]
        obs = [s for s in ps if np_isfinite(s["tpd"])]
        bc = min(conv, key=lambda s: s["tpd"]) if conv else None
        bo = min(obs, key=lambda s: s["tpd"]) if obs else None
        if bc is not None and bo is not None and bc["tpd"] != bo["tpd"]:
            diff.append({"i": r["i"], "best_converged": bc["tpd"],
                         "best_observed": bo["tpd"], "observed_conv": bo["conv"],
                         "cls": r["cls"]})
        if bo is not None and not bo["conv"]:
            best_obs_unconv.append({"i": r["i"], "tpd": bo["tpd"],
                                    "converged_starts": sum(s["conv"] for s in ps),
                                    "cls": r["cls"]})
    # what the §4 rule would say if best_observed were used
    wrong_stable = [x for x in best_obs_unconv
                    if x["tpd"] >= THRESH and x["converged_starts"] > 0]
    summary = {
        "n_points": len(v2["rows"]),
        "n_best_converged_differs_from_best_observed": len(diff),
        "n_points_where_best_observed_is_unconverged": len(best_obs_unconv),
        "n_points_where_best_observed_unconverged_but_not_negative": len(wrong_stable),
        "diffs": diff,
        "best_observed_unconverged": best_obs_unconv,
    }
    write_json(os.path.join(OUT, "best_definition.json"), summary)
    print(json.dumps({k: v for k, v in summary.items()
                      if not isinstance(v, list)}, indent=1))
    for x in best_obs_unconv:
        print(x)


def np_isfinite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


if __name__ == "__main__":
    main()
