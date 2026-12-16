"""Stage-1A, Task 1: full re-classification of every stored dataset point.

For each point of data/{smoke,heldout,test_2048}.npz we record, separately:

  * ``tpd300``  -- production ``stability_tpd`` (max_iter=300, tol=1e-10);
  * ``n_unstable`` -- tpd300 < -1e-8 (a *value* criterion, not a label);
  * full ``flash`` -> domain, success, beta, residual;
  * ``n_flash_failed`` -- flash returned success=False (two-phase attempt);
  * ``n_inconclusive`` -- at least one of the four TPD trials did not converge
    (so the *stability verdict itself* is not certified), regardless of its
    sign.  These are reported separately and never called "stable".

Outputs: reports/audit/stage1a/dataset_full.json  (+ a compact CSV).
"""
from __future__ import annotations

import csv
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import (  # noqa: E402
    HERE, ROOT, THRESH, TOL_DEFAULT, make_pr, row_from_npz,
    stability_instrumented, write_json,
)

FILES = [
    "data/smoke.npz",
    "data/heldout.npz",
    "data/test_2048.npz",
]
OUT = os.path.join(ROOT, "reports", "audit", "stage1a")


def audit_file(rel, max_iter=300, tol=TOL_DEFAULT):
    path = os.path.join(ROOT, rel)
    data = row_from_npz(path)
    N = len(data["T"])
    pr = make_pr()
    rows = []
    t0 = time.perf_counter()
    for i in range(N):
        T, P, z1 = float(data["T"][i]), float(data["P"][i]), float(data["z1"][i])
        z = [z1, 1.0 - z1]
        tpd, best, trials = stability_instrumented(pr, T, P, z, max_iter, tol)
        all_conv = all(t.converged for t in trials)
        n_conv = sum(t.converged for t in trials)
        try:
            fl = pr.flash(T, P, z)
            f_domain = int(fl.domain)
            f_success = bool(fl.success)
            f_beta = float(fl.beta)
            f_res = float(fl.residual) if np.isfinite(fl.residual) else float("nan")
            f_it = int(fl.iterations)
        except Exception as exc:  # noqa: BLE001
            f_domain, f_success, f_beta, f_res, f_it = -1, False, float("nan"), float("nan"), 0
            f_err = repr(exc)
        else:
            f_err = ""
        rows.append({
            "i": i, "T": T, "P": P, "z1": z1,
            "label": int(data["domain"][i]), "label_beta": float(data["beta"][i]),
            "tpd": tpd, "best_trial": best.trial if best else "",
            "n_trials_converged": n_conv, "all_trials_converged": all_conv,
            "tpd_converged": bool(best.converged) if best else False,
            "flash_domain": f_domain, "flash_success": f_success,
            "flash_beta": f_beta, "flash_residual": f_res, "flash_iter": f_it,
            "flash_error": f_err,
        })
    dt = time.perf_counter() - t0
    lab = np.array([r["label"] for r in rows])
    tpd = np.array([r["tpd"] for r in rows])
    fd = np.array([r["flash_domain"] for r in rows])
    fs = np.array([r["flash_success"] for r in rows])
    inc = np.array([not r["all_trials_converged"] for r in rows])

    # ---- careful accounting -------------------------------------------------
    single_lab = lab != 2
    n_unstable = tpd < THRESH                       # value criterion
    n_unstable_conv = n_unstable & ~inc             # unstable AND certified
    two_lab = lab == 2
    # flash two-phase with success
    n_flash_2p_ok = (fd == 2) & fs
    # flash failed = a two-phase attempt returned success=False
    n_flash_failed = (fd == 2) & ~fs
    # label/flash mismatch (production definition, same as report 02)
    mismatch = (lab != fd) & (fd >= 0)
    mism_single_to_2p = mismatch & single_lab & (fd == 2)

    summary = {
        "file": rel,
        "N_total": N,
        "N_checked": len(rows),
        "max_iter": max_iter,
        "tol": tol,
        "threshold": THRESH,
        "label_counts": {int(k): int(v) for k, v in zip(*np.unique(lab, return_counts=True))},
        "N_unstable_TPD": int(n_unstable.sum()),
        "N_unstable_TPD_certified": int(n_unstable_conv.sum()),
        "N_unstable_TPD_but_inconclusive": int((n_unstable & inc).sum()),
        "N_flash_two_phase_success": int(n_flash_2p_ok.sum()),
        "N_flash_failed": int(n_flash_failed.sum()),
        "N_inconclusive": int(inc.sum()),
        "N_inconclusive_single_label": int((inc & single_lab).sum()),
        "N_inconclusive_2p_label": int((inc & two_lab).sum()),
        "N_mismatch_label_vs_flash": int(mismatch.sum()),
        "N_mismatch_single_to_2p": int(mism_single_to_2p.sum()),
        "N_mismatch_single_to_2p_flash_ok": int((mism_single_to_2p & fs).sum()),
        "N_mismatch_single_to_2p_flash_failed": int((mism_single_to_2p & ~fs).sum()),
        "N_mismatch_2p_to_single": int((mismatch & two_lab & (fd != 2)).sum()),
        "N_tpd_negative": int((tpd < 0).sum()),
        "N_tpd_in_[0,1e-3)": int(((tpd >= 0) & (tpd < 1e-3)).sum()),
        "N_tpd_near_threshold_abs1e-8": int((np.abs(tpd - THRESH) < 1e-8).sum()),
        "N_tpd_nonfinite": int((~np.isfinite(tpd)).sum()),
        "N_2p_label_unstable": int((two_lab & n_unstable).sum()),
        "N_2p_label_tpd_nonneg": int((two_lab & ~n_unstable).sum()),
        "n_2p_label": int(two_lab.sum()),
        "n_single_label": int(single_lab.sum()),
        "elapsed_s": dt,
        "seed": None,
        "subsample": False,
    }
    return summary, rows


def main():
    os.makedirs(OUT, exist_ok=True)
    all_summary = []
    for rel in FILES:
        s, rows = audit_file(rel)
        all_summary.append(s)
        tag = os.path.basename(rel).replace(".npz", "")
        write_json(os.path.join(OUT, f"dataset_full_{tag}.json"), {"summary": s, "rows": rows})
        with open(os.path.join(OUT, f"dataset_full_{tag}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(rel, "N=", s["N_total"], "unstable=", s["N_unstable_TPD"],
              "2p_ok=", s["N_flash_two_phase_success"], "failed=", s["N_flash_failed"],
              "inconcl=", s["N_inconclusive"], "mismatch=", s["N_mismatch_label_vs_flash"],
              f"({s['elapsed_s']:.1f}s)")
    write_json(os.path.join(OUT, "dataset_summary.json"), all_summary)


if __name__ == "__main__":
    main()
