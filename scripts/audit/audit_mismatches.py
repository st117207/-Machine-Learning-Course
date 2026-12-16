"""Stage-1A, Task 1: drill-down on the 70 test_2048 label/flash mismatches.

Re-runs each mismatch with a heavy TPD (max_iter=5000, tol=1e-12) and records:
  * production tpd300 vs heavy tpd;
  * per-trial convergence;
  * flash success / residual / beta;
  * label vs flash domain;
so that each mismatch can be assigned a status:
  CONFIRMED  -- heavy TPD also < 0 and flash is a converged two-phase split;
  LIKELY     -- heavy TPD < 0 but flash failed or |tpd| is at threshold;
  INCONCLUSIVE -- heavy TPD does not converge.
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
    data = row_from_npz(os.path.join(ROOT, "data/test_2048.npz"))
    pr = make_pr()
    rows = []
    for i in range(len(data["T"])):
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        z = [z1, 1.0 - z1]
        lab = int(data["domain"][i])
        fl = pr.flash(T, P, z)
        if lab == fl.domain:
            continue
        t300, b300, tr300 = stability_instrumented(pr, T, P, z, 300, 1e-10)
        t5000, b5000, tr5000 = stability_instrumented(pr, T, P, z, 5000, 1e-12)
        flf = pr.flash_two_phase(T, P, z, max_iter=400, tol=1e-11)
        if not np.isfinite(t5000):
            status = "INCONCLUSIVE"
        elif t5000 < THRESH and flf.success:
            status = "CONFIRMED"
        elif t5000 < THRESH:
            status = "LIKELY"
        else:
            status = "NOT_REPRODUCED"
        rows.append({
            "i": i, "T": T, "P": P, "z1": z1, "label": lab,
            "label_beta": float(data["beta"][i]),
            "tpd300": t300, "tpd5000": t5000,
            "conv300": bool(b300.converged), "conv5000": bool(b5000.converged),
            "iters300": b300.iterations, "iters5000": b5000.iterations,
            "flash_domain": int(fl.domain), "flash_success": bool(fl.success),
            "flash_beta": float(fl.beta), "flash_residual": float(fl.residual),
            "flash_two_phase_success": bool(flf.success),
            "flash_two_phase_beta": float(flf.beta),
            "flash_two_phase_residual": float(flf.residual),
            "trials300": [{"name": t.trial, "tpd": t.tpd, "conv": t.converged,
                           "it": t.iterations, "stop": t.stop} for t in tr300],
            "status": status,
        })
    summary = {
        "N_mismatch": len(rows),
        "label_counts": {str(k): int(v) for k, v in zip(*np.unique([r["label"] for r in rows], return_counts=True))},
        "status_counts": {s: sum(r["status"] == s for r in rows) for s in
                          ("CONFIRMED", "LIKELY", "NOT_REPRODUCED", "INCONCLUSIVE")},
        "n_label_L": sum(r["label"] == 0 for r in rows),
        "n_label_V": sum(r["label"] == 1 for r in rows),
        "beta_min": min(r["flash_two_phase_beta"] for r in rows),
        "beta_max": max(r["flash_two_phase_beta"] for r in rows),
        "n_tpd300_ge_thresh": sum(r["tpd300"] >= THRESH for r in rows),
        "n_tpd5000_ge_thresh": sum(r["tpd5000"] >= THRESH for r in rows),
        "T_range": [min(r["T"] for r in rows), max(r["T"] for r in rows)],
        "P_range_bar": [min(r["P"] for r in rows) / 1e5, max(r["P"] for r in rows) / 1e5],
        "z1_range": [min(r["z1"] for r in rows), max(r["z1"] for r in rows)],
    }
    write_json(os.path.join(OUT, "test2048_mismatches.json"), {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
