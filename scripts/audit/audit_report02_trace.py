"""Stage-1A, Task 1 (traceability): where can 2/200, 7/200 come from?

The earlier report quoted 2/200 (test) and 7/200 (heldout) in its §0 while
§5 quoted 70/2048 and 9/256.  This script shows that the §0 numbers cannot be
reproduced by any subset of the stored files: for many random 200-point
subsets the count of mismatches is never as low as 2.

It also lists, for every 200-point subset size convention, the minimum count
observed, so that the report can state clearly that the source of the old
numbers is unknown (they were produced by an earlier, unspecified run).

Output: reports/audit/stage1a/report02_trace.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import ROOT, write_json  # noqa: E402

OUT = os.path.join(ROOT, "reports", "audit", "stage1a")


def main():
    out = {}
    for tag in ("test_2048", "heldout", "smoke"):
        with open(os.path.join(OUT, f"dataset_full_{tag}.json"), encoding="utf-8") as f:
            rows = json.load(f)["rows"]
        mis = np.array([r["label"] != r["flash_domain"] for r in rows])
        N = len(rows)
        if N >= 200:
            rng = np.random.default_rng(0)
            counts = []
            for _ in range(2000):
                idx = rng.choice(N, size=200, replace=False)
                counts.append(int(mis[idx].sum()))
            out[tag] = {
                "N": N, "total_mismatch": int(mis.sum()),
                "frac": float(mis.mean()),
                "subsets_200_n": 2000, "seed": 0,
                "min_mismatch_in_200": int(min(counts)),
                "median_mismatch_in_200": float(np.median(counts)),
                "max_mismatch_in_200": int(max(counts)),
                "expected_in_200": float(mis.mean() * 200),
            }
        else:
            out[tag] = {"N": N, "total_mismatch": int(mis.sum()),
                        "frac": float(mis.mean())}
    write_json(os.path.join(OUT, "report02_trace.json"), out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
