"""Stage-2A: remaining TPD that does not converge even at max_iter=5000.

The v2 design (all starts, escalation of non-converged starts to 3000) gave
0 class differences on test_2048, but the underlying minimisation can still be
unfinished for some starts.  This script finds, on test_2048, every (point,
start) pair that is still not converged at max_iter=5000 / tol=1e-12, and
records which start and how its TPD evolves.

It answers: does the design need a "second pass" (Newton on TPD) or is the
non-convergence confined to a start that never wins the minimum?

Output: reports/audit/stage2a/unconverged_starts.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import (  # noqa: E402
    ROOT, THRESH, eos_pr, feed_d, make_pr, tpd_trial, write_json,
)

OUT = os.path.join(ROOT, "reports", "audit", "stage2a")


def main():
    pr = make_pr()
    data = np.load(os.path.join(ROOT, "data", "test_2048.npz"))
    rows = []
    for i in range(len(data["T"])):
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        zz, d = feed_d(pr, T, P, [z1, 1 - z1])
        K = eos_pr._wilson_K(T, P, pr.components)
        starts = (("zK", zz * K, "vapour"), ("z/K", zz / K, "liquid"),
                  ("z*sqrtK", zz * np.sqrt(K), "vapour"), ("z/sqrtK", zz / np.sqrt(K), "liquid"))
        bad = []
        vals = {}
        for name, w0, mode in starts:
            t = tpd_trial(pr, T, P, zz, d, w0, mode, 5000, 1e-12)
            vals[name] = t.tpd
            if not t.converged:
                bad.append({"start": name, "tpd": t.tpd, "it": t.iterations,
                            "dnorm": t.dnorm, "stop": t.stop})
        if bad:
            finite = {k: v for k, v in vals.items() if np.isfinite(v)}
            best = min(finite, key=finite.get) if finite else None
            rows.append({"i": i, "T": T, "P_bar": P / 1e5, "z1": z1,
                         "unconverged": bad, "tpd_by_start": vals,
                         "best_start": best, "best_tpd": finite.get(best) if best else None,
                         "best_is_unconverged": best in [b["start"] for b in bad]})
    n_best_bad = sum(r["best_is_unconverged"] for r in rows)
    summary = {
        "n_points_with_any_unconverged_start_at_5000": len(rows),
        "n_points_where_best_start_is_unconverged": n_best_bad,
        "n_unconverged_start_occurrences": sum(len(r["unconverged"]) for r in rows),
        "start_names": sorted({b["start"] for r in rows for b in r["unconverged"]}),
        "rows": rows,
    }
    write_json(os.path.join(OUT, "unconverged_starts.json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))
    for r in rows:
        print(r["i"], f"T={r['T']:.0f} P={r['P_bar']:.1f} z1={r['z1']:.2f}",
              "best=", r["best_start"], f"{r['best_tpd']:+.2e}",
              "unconverged=", [(b["start"], f"{b['tpd']:+.2e}", b["it"]) for b in r["unconverged"]])


if __name__ == "__main__":
    main()
