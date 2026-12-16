"""Stage-1A, Task 2: detail on the 70 "inconclusive at max_iter=300" points.

For each such point: which trial(s) fail to converge at 300, the residual
|w_new - w| trajectory length, the best trial's tpd at 300 vs 5000, and
whether the *classification* (single/unstable at -1e-8) depends on max_iter.

Output: reports/audit/stage1a/inconclusive_detail.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import (  # noqa: E402
    ROOT, THRESH, make_pr, row_from_npz, stability_instrumented, write_json,
)

OUT = os.path.join(ROOT, "reports", "audit", "stage1a")


def main():
    sw = json.load(open(os.path.join(OUT, "maxiter_sweep.json"), encoding="utf-8"))
    idx = sw["inconclusive_at_300"]["indices"]
    data = row_from_npz(os.path.join(ROOT, "data/test_2048.npz"))
    pr = make_pr()
    rows = []
    for i in idx:
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        t300, b300, tr300 = stability_instrumented(pr, T, P, [z1, 1 - z1], 300, 1e-10)
        t5000, b5000, tr5000 = stability_instrumented(pr, T, P, [z1, 1 - z1], 5000, 1e-12)
        fl = pr.flash(T, P, [z1, 1 - z1])
        rows.append({
            "i": i, "T": T, "P_bar": P / 1e5, "z1": z1, "label": int(data["domain"][i]),
            "tpd300": t300, "tpd5000": t5000,
            "cls300": "unstable" if t300 < THRESH else "single",
            "cls5000": "unstable" if t5000 < THRESH else "single",
            "best300": {"name": b300.trial, "conv": b300.converged, "it": b300.iterations,
                        "dnorm": b300.dnorm},
            "best5000": {"name": b5000.trial, "conv": b5000.converged, "it": b5000.iterations,
                         "dnorm": b5000.dnorm},
            "trials300": [{"name": t.trial, "tpd": t.tpd, "conv": t.converged,
                           "it": t.iterations, "dnorm": t.dnorm} for t in tr300],
            "flash_domain": int(fl.domain), "flash_success": bool(fl.success),
            "flash_beta": float(fl.beta),
        })
    n = len(rows)
    summary = {
        "n": n,
        "n_best_not_converged_300": sum(not r["best300"]["conv"] for r in rows),
        "n_cls_diff_300_vs_5000": sum(r["cls300"] != r["cls5000"] for r in rows),
        "n_best_is_single_300": sum(r["cls300"] == "single" for r in rows),
        "n_best_is_single_5000": sum(r["cls5000"] == "single" for r in rows),
        "n_label_mismatch": sum((r["flash_domain"] != r["label"]) for r in rows),
        "median_trial_iters_300": float(np.median([r["best300"]["it"] for r in rows])),
        "max_abs_tpd300_minus_5000": float(max(abs(r["tpd300"] - r["tpd5000"]) for r in rows)),
    }
    write_json(os.path.join(OUT, "inconclusive_detail.json"), {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=1))
    for r in rows[:8]:
        print(r["i"], round(r["T"], 1), round(r["P_bar"], 2), r["z1"], "label", r["label"],
              "tpd300", f"{r['tpd300']:+.3e}", "tpd5000", f"{r['tpd5000']:+.3e}",
              "best300", r["best300"])


if __name__ == "__main__":
    main()
