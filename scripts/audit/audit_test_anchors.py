"""Stage-2A: regression anchors for the TPD unit tests (no src/ changes).

Every anchor is evaluated with the *instrumented replica* of the current
implementation (``tpd_common``) at max_iter=5000, tol=1e-12, so the values in
reports/09 §7 can be asserted with a tolerance in `test_eos.py`.

Two anchor groups:

  A. TPD/classification anchors (a future ``stability_state`` must reproduce
     the class; the current code reproduces the class but not the flag).
  B. Behaviour anchors for the edge cases (degenerate compositions, the
     threshold band, near-critical, the two-phase region).

Output: reports/audit/stage2a/test_anchors.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import (  # noqa: E402
    ROOT, THRESH, eos_pr, make_pr, stability_instrumented, write_json,
)

OUT = os.path.join(ROOT, "reports", "audit", "stage2a")

ANCHORS = [
    # name, T, P_bar, z1
    ("two_phase_400_50", 400.0, 50.0, 0.70),     # canonical test_eos two-phase point
    ("two_phase_300_1", 300.0, 1.0, 0.70),       # test_eos second two-phase point
    ("stable_liquid_450_500", 450.0, 500.0, 0.70),
    ("stable_vapour_400_1", 400.0, 1.0, 0.70),
    ("mismatch_667", 255.8258781092802, 233.70559276311226, 0.9147368718926883),
    ("mismatch_1554", 272.5389947147343, 256.29575879760806, 0.9009059264043721),
    ("mismatch_380", 251.17520639477496, 221.8713432585832, 0.8107745499459496),
    ("mismatch_1466", 298.56396359796753, 1.0918153821910188, 0.9394583924897454),
    ("inconclusive_591", 256.9, 252.88, 0.9264976583040104),
    ("inconclusive_1326", 291.0, 298.73, 0.8637579953764521),
    ("threshold_080_330", 330.0, 262.885, 0.80),
    ("threshold_085_350", 350.0, 262.885, 0.85),
    ("near_critical_380_24", 380.0, 24.04494382022472, 0.50),
    ("near_critical_380_22", 380.0, 22.022471910112362, 0.50),
    ("starts_disagree_380_20", 380.0, 20.0, 0.50),
]


def main():
    pr = make_pr()
    out = {}
    for name, T, pb, z1 in ANCHORS:
        t, best, trials = stability_instrumented(pr, T, pb * 1e5, [z1, 1 - z1], 5000, 1e-12)
        fl = pr.flash(T, pb * 1e5, [z1, 1 - z1])
        out[name] = {
            "T": T, "P_bar": pb, "z1": z1,
            "tpd": t, "tpd_converged": bool(best.converged) if best else False,
            "tpd_best_start": best.trial if best else "",
            "all_starts_converged": all(x.converged for x in trials),
            "class": "unstable" if t < THRESH else "single",
            "flash_domain": int(fl.domain), "flash_success": bool(fl.success),
            "flash_beta": float(fl.beta),
            "per_start": {x.trial: {"tpd": x.tpd, "conv": x.converged, "it": x.iterations}
                          for x in trials},
        }
    # degenerate compositions (production stability_tpd; must not crash)
    degenerate = {}
    for z1 in (0.0, 1.0, 1e-12, 1 - 1e-12):
        try:
            v = pr.stability_tpd(300.0, 1e5, [z1, 1 - z1])
            degenerate[str(z1)] = {"tpd": v, "finite": bool(np.isfinite(v))}
        except Exception as exc:  # noqa: BLE001
            degenerate[str(z1)] = {"exc": type(exc).__name__}
    out["_degenerate"] = degenerate
    write_json(os.path.join(OUT, "test_anchors.json"), out)
    print(json.dumps(out, indent=1, default=str)[:7000])


if __name__ == "__main__":
    main()
