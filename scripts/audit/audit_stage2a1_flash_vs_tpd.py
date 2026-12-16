"""Stage-2A.1, task 6: can the flash fail although the TPD converged?

Report 09 (§4.3, §5.2, test T10) treats ``_two_phase_flash`` as an independent
resolver of ``inconclusive`` points.  That is only safe if "flash succeeded" is
*not* automatically "stability confirmed" and "flash failed" is *not*
automatically "stable".  This script measures, on ``test_2048``:

  * how many points have a converged reference TPD (5000/1e-12, all starts
    converged) but a failing ``_two_phase_flash``;
  * how many of those are unstable by the reference TPD;
  * how many points have a failing flash and a trivial (w ~ z) best minimum.

The reference per-start data come from ``trivial_classes.json`` (Stage 2A.1,
task 1), so nothing is recomputed with a different threshold.

Output: reports/audit/stage2a1/flash_vs_tpd.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import ROOT, THRESH, make_pr, write_json  # noqa: E402

OUT = os.path.join(ROOT, "reports", "audit", "stage2a1")


def main():
    pr = make_pr()
    data = np.load(os.path.join(ROOT, "data", "test_2048.npz"))
    ref = json.load(open(os.path.join(OUT, "trivial_classes.json"), encoding="utf-8"))
    two_phase = {r["i"]: r for r in ref["classes"]["two_trivial_two_nontrivial"]}
    two_phase.update({r["i"]: r for r in ref["classes"]["no_trivial"]})
    rows = []
    for i in range(len(data["T"])):
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        z = np.array([z1, 1.0 - z1])
        try:
            fl = pr._two_phase_flash(T, P, z)
            ok, domain, beta, res = bool(fl.success), int(fl.domain), float(fl.beta), float(fl.residual)
            exc = None
        except Exception as exc_:  # noqa: BLE001
            ok, domain, beta, res = False, None, math.nan, math.nan
            exc = f"{type(exc_).__name__}: {exc_}"
        rows.append({"i": i, "T": T, "P_bar": P / 1e5, "z1": z1,
                     "flash_success": ok, "flash_domain": domain,
                     "flash_beta": beta, "flash_residual": res, "flash_exc": exc})
    # reference TPD class per point
    ref_rows = json.load(open(os.path.join(ROOT, "reports", "audit", "stage1a",
                                           "maxiter_sweep.json"), encoding="utf-8"))
    r5 = ref_rows["test_2048_all"]["rows_by_maxiter"]["5000"]
    stats = {"n": len(rows), "flash_ok": 0, "flash_fail": 0,
             "flash_fail_and_ref_unstable": 0, "flash_ok_and_ref_stable": 0,
             "flash_fail_and_ref_stable": 0, "flash_ok_and_ref_unstable": 0,
             "flash_fail_points": [], "flash_ok_but_no_two_phase_minimum": []}
    for r in rows:
        t = r5[r["i"]]
        tpd = t["tpd"]
        unstable = bool(np.isfinite(tpd) and tpd < THRESH)
        if r["flash_success"]:
            stats["flash_ok"] += 1
            if unstable:
                stats["flash_ok_and_ref_unstable"] += 1
            else:
                stats["flash_ok_and_ref_stable"] += 1
                # a "successful" two-phase flash on a stable point is suspicious
                if r["i"] not in two_phase:
                    stats["flash_ok_but_no_two_phase_minimum"].append(r["i"])
        else:
            stats["flash_fail"] += 1
            if unstable:
                stats["flash_fail_and_ref_unstable"] += 1
            else:
                stats["flash_fail_and_ref_stable"] += 1
            stats["flash_fail_points"].append({
                "i": r["i"], "T": r["T"], "P_bar": r["P_bar"], "z1": r["z1"],
                "ref_tpd": tpd, "ref_class": "unstable" if unstable else "stable",
                "beta": r["flash_beta"], "residual": r["flash_residual"],
                "exc": r["flash_exc"]})
    write_json(os.path.join(OUT, "flash_vs_tpd.json"), {"summary": stats, "rows": rows})
    print(json.dumps({k: v for k, v in stats.items()
                      if k not in ("flash_fail_points",)}, indent=1))
    print("flash failures:", [(p["i"], p["ref_class"]) for p in stats["flash_fail_points"]])


if __name__ == "__main__":
    main()
