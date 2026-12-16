"""Stage-2A.1, task 1b: what exactly is the "trivial" converged fixed point?

``audit_stage2a1_trivial.py`` showed that no two-phase point has a start that
converges to the *exact* fixed point w = z (||w - z||_inf < 1e-4).  Instead
the ``z*K`` / ``z*sqrtK`` starts stop at a fixed point very close to z whose
TPD is ~1e-15.  This script quantifies how close:

  * distribution of ||w - z||_inf for the converged starts;
  * distribution of tpd for those starts;
  * the same for the ``z/K`` starts.

It reuses the Stage-2A definition of "trivial by distance" (1e-4) and adds the
"trivial by value" definition (|tpd| < 1e-10, the ``zero_tol`` of report 09)
so that the review can compare them.  Nothing is redefined after the fact:
both criteria are reported side by side.

Output: reports/audit/stage2a1/trivial_geometry.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import ROOT, THRESH, eos_pr, feed_d, make_pr, write_json  # noqa: E402
from audit_stage2a1_trivial import trial_with_w  # noqa: E402

OUT = os.path.join(ROOT, "reports", "audit", "stage2a1")
NAMES = ("zK", "z/K", "z*sqrtK", "z/sqrtK")


def quantiles(values):
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if v.size == 0:
        return {}
    return {q: float(np.quantile(v, q)) for q in (0.0, 0.05, 0.5, 0.95, 1.0)}


def main():
    pr = make_pr()
    data = np.load(os.path.join(ROOT, "data", "test_2048.npz"))
    per_start = {n: {"dw": [], "tpd": []} for n in NAMES}
    two_phase = []
    for i in range(len(data["T"])):
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        zz, d = feed_d(pr, T, P, np.array([z1, 1 - z1]))
        K = eos_pr._wilson_K(T, P, pr.components)
        starts = ((zz * K, "vapour"), (zz / K, "liquid"),
                  (zz * np.sqrt(K), "vapour"), (zz / np.sqrt(K), "liquid"))
        row = {"i": i, "T": T, "P_bar": P / 1e5, "z1": z1, "starts": []}
        for name, (w0, mode) in zip(NAMES, starts):
            tpd, conv, w, it, dnorm, stop = trial_with_w(
                pr, T, P, zz, d, w0, mode, 5000, 1e-12)
            dw = float(np.max(np.abs(w - zz)))
            row["starts"].append({"start": name, "tpd": tpd, "conv": conv,
                                  "dw": dw, "it": it, "stop": stop})
            if conv:
                per_start[name]["dw"].append(dw)
                per_start[name]["tpd"].append(tpd)
        finite = [s["tpd"] for s in row["starts"] if np.isfinite(s["tpd"])]
        row["tpd_min"] = min(finite) if finite else np.inf
        if row["tpd_min"] < THRESH:
            two_phase.append(row)

    # classify two-phase starts by the two criteria
    n_conv = 0
    n_dw_lt_1em4 = 0
    n_dw_lt_1em2 = 0
    n_tpd_lt_1em10 = 0
    n_tpd_lt_1em6 = 0
    dw_of_value_trivial = []
    for row in two_phase:
        for s in row["starts"]:
            if not s["conv"]:
                continue
            n_conv += 1
            if s["dw"] < 1e-4:
                n_dw_lt_1em4 += 1
            if s["dw"] < 1e-2:
                n_dw_lt_1em2 += 1
            if abs(s["tpd"]) < 1e-10:
                n_tpd_lt_1em10 += 1
                dw_of_value_trivial.append(s["dw"])
            if abs(s["tpd"]) < 1e-6:
                n_tpd_lt_1em6 += 1

    summary = {
        "n_two_phase_points": len(two_phase),
        "n_converged_starts_on_two_phase_points": n_conv,
        "criterion_distance_1e-4": n_dw_lt_1em4,
        "criterion_distance_1e-2": n_dw_lt_1em2,
        "criterion_value_1e-10": n_tpd_lt_1em10,
        "criterion_value_1e-6": n_tpd_lt_1em6,
        "dw_of_value_trivial_quantiles": quantiles(dw_of_value_trivial),
        "per_start_dw_quantiles": {n: quantiles(per_start[n]["dw"]) for n in NAMES},
        "per_start_tpd_quantiles": {n: quantiles(per_start[n]["tpd"]) for n in NAMES},
        "per_start_dw_below_1e-4": {n: int(np.sum(np.asarray(per_start[n]["dw"]) < 1e-4))
                                    for n in NAMES},
    }
    write_json(os.path.join(OUT, "trivial_geometry.json"), summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
