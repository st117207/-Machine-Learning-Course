"""Stage-2A.1, task 6: the "zombie" lists of report 09 §2 and §8.5, and T10b.

Report 09 states two different sets of points where a start fails to converge
even at 5000 iterations:

  * §2:     i = 357, 1554, 1725, 1802, 2012  (zombie starts)
  * §8.5:   i = 591, 1326, 1691              (the cost of strictness)

This script re-runs every start on the union of both lists at three settings
(300/1e-10, 3000/1e-10, 5000/1e-12) and prints the per-start status, so that
the two claims can be checked against one table and the anchor `unconverged_1725`
can be verified (it is also checked against `test_anchors.json`).

Output: reports/audit/stage2a1/zombie_lists.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import ROOT, eos_pr, feed_d, make_pr, write_json  # noqa: E402
from audit_stage2a1_trivial import trial_with_w  # noqa: E402

OUT = os.path.join(ROOT, "reports", "audit", "stage2a1")
NAMES = ("zK", "z/K", "z*sqrtK", "z/sqrtK")
LIST_2 = (357, 1554, 1725, 1802, 2012)
LIST_8_5 = (591, 1326, 1691)
SETTINGS = ((300, 1.0e-10), (3000, 1.0e-10), (5000, 1.0e-12))


def main():
    pr = make_pr()
    data = np.load(os.path.join(ROOT, "data", "test_2048.npz"))
    anchors = json.load(open(os.path.join(ROOT, "reports", "audit", "stage2a",
                                          "test_anchors.json"), encoding="utf-8"))
    out = {}
    for i in sorted(set(LIST_2) | set(LIST_8_5)):
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        zz, d = feed_d(pr, T, P, np.array([z1, 1 - z1]))
        K = eos_pr._wilson_K(T, P, pr.components)
        starts = ((zz * K, "vapour"), (zz / K, "liquid"),
                  (zz * np.sqrt(K), "vapour"), (zz / np.sqrt(K), "liquid"))
        rec = {"i": i, "T": T, "P_bar": P / 1e5, "z1": z1, "settings": {}}
        for max_iter, tol in SETTINGS:
            rows = []
            for name, (w0, mode) in zip(NAMES, starts):
                tpd, conv, w, it, dnorm, stop = trial_with_w(
                    pr, T, P, zz, d, w0, mode, max_iter, tol)
                rows.append({"start": name, "converged": conv, "iterations": it,
                             "tpd": tpd, "residual": dnorm, "stop": stop})
            rec["settings"][f"{max_iter}/{tol:g}"] = rows
        out[str(i)] = rec

    # check anchor unconverged_1725 against the 5000/1e-12 run
    a = anchors.get("unconverged_1725")
    check = None
    if a is not None:
        ref = out["1725"]["settings"]["5000/1e-12"]
        per = a["per_start"]
        diffs = {}
        for r in ref:
            key = f"{r['start']}/{'vapour' if 'sqrt' not in r['start'] or r['start'] == 'z*sqrtK' else 'liquid'}"
            diffs[r["start"]] = {"conv_anchor": None, "conv_here": r["converged"],
                                 "tpd_anchor": None, "tpd_here": r["tpd"]}
        # map by order (anchor keys are "zK/vapour", "z/K/liquid", ...)
        for r, (k, v) in zip(ref, per.items()):
            diffs[r["start"]] = {"conv_anchor": v["conv"], "conv_here": r["converged"],
                                 "tpd_anchor": v["tpd"], "tpd_here": r["tpd"]}
        check = {"anchor": "unconverged_1725", "per_start": diffs}
    write_json(os.path.join(OUT, "zombie_lists.json"), {"points": out, "anchor_check": check})

    for key, rec in out.items():
        print(f"i={key} T={rec['T']:.4f} P={rec['P_bar']:.4f} z1={rec['z1']:.5f}")
        for st, rows in rec["settings"].items():
            line = "  ".join(f"{r['start']}:{'OK' if r['converged'] else 'FAIL'}"
                             f"({r['iterations']},{r['tpd']:.1e})" for r in rows)
            print(f"   {st:12s} {line}")
    if check:
        print("anchor check:", json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
