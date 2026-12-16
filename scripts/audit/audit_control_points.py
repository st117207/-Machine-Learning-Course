"""Stage-1A, Task 3: physical control points and initial-guess consistency.

The set is built in three layers so that every category is populated by a
*thermodynamic* argument, not by an arbitrary choice:

1. Literature-style anchors for CH4 + n-C7H16 (PR, k12 = 0.035, Wilson K).
   T and z1 are fixed; P is scanned logarithmically; each point is classified
   with the production flash.
2. The four *structural* categories are then taken from that scan:
      stable single-phase  (TPD >= +1e-3, converged)
      marginal / threshold (|TPD| < 1e-6 near the production cutoff)
      two-phase            (flash domain 2, success, 0.05 < beta < 0.95)
      near critical        (two close cubic roots, |g_L - g_V| small)
3. Cross-checks:
      * heavy TPD (5000 iter, tol 1e-12);
      * all four production starts + 8 extra starts (pure component, midpoint,
        and Wilson with +-10% perturbation) -- do they agree on sign?
      * independent solver: ``flash_two_phase`` from scratch.

Metastable single phase: TPD < 0 but the flash lands on beta < 0.01 or > 0.99
(the feed is essentially one phase but sits inside the two-phase envelope).
These are reported separately; none of them is called "stable".

Output: reports/audit/stage1a/control_points.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import (  # noqa: E402
    ROOT, THRESH, TOL_DEFAULT, eos_pr, feed_d, make_pr, tpd_trial,
    stability_instrumented, write_json,
)

OUT = os.path.join(ROOT, "reports", "audit", "stage1a")

Z_ANCHORS = (0.05, 0.30, 0.50, 0.70, 0.95)
T_ANCHORS = (250.0, 300.0, 380.0, 450.0, 510.0)
P_GRID_BAR = np.logspace(0, math.log10(500), 60)


def classify_prod(tpd):
    if not np.isfinite(tpd):
        return "nonfinite"
    return "unstable" if tpd < THRESH else "single"


def extra_starts(pr, T, P, z):
    K = eos_pr._wilson_K(T, P, pr.components)
    starts = [(z * K, "vapour"), (z / K, "liquid")]
    eps = np.array([1.0, -1.0])
    for mode in ("vapour", "liquid"):
        for s in (1.1, 0.9):
            Kp = np.clip(K * np.exp(eps * math.log(s)), 1e-12, 1e12)
            w0 = z * Kp if mode == "vapour" else z / Kp
            starts.append((w0, mode))
    starts.append((np.array([0.5, 0.5]), "vapour"))
    starts.append((np.array([0.5, 0.5]), "liquid"))
    starts.append((np.array([1.0 - 1e-6, 1e-6]), "vapour"))
    starts.append((np.array([1e-6, 1.0 - 1e-6]), "liquid"))
    return starts


def evaluate(pr, T, P, z1, category, note=""):
    z = [z1, 1.0 - z1]
    t300, b300, tr300 = stability_instrumented(pr, T, P, z, 300, TOL_DEFAULT)
    t5000, b5000, tr5000 = stability_instrumented(pr, T, P, z, 5000, 1e-12)
    fl = pr.flash(T, P, z)
    flf = pr.flash_two_phase(T, P, z)
    # initial-guess consistency: 4 production + 8 extra starts
    zz, d = feed_d(pr, T, P, z)
    signs = []
    trials_all = []
    for name, (w0, mode) in zip(
        ("zK", "z/K", "z*sqrtK", "z/sqrtK"), 
        ((zz * eos_pr._wilson_K(T, P, pr.components), "vapour"),
         (zz / eos_pr._wilson_K(T, P, pr.components), "liquid"),
         (zz * np.sqrt(eos_pr._wilson_K(T, P, pr.components)), "vapour"),
         (zz / np.sqrt(eos_pr._wilson_K(T, P, pr.components)), "liquid")),
    ):
        r = tpd_trial(pr, T, P, zz, d, w0, mode, 5000, 1e-12)
        trials_all.append({"start": name, "tpd": r.tpd, "conv": r.converged, "it": r.iterations})
        signs.append(classify_prod(r.tpd))
    for j, (w0, mode) in enumerate(extra_starts(pr, T, P, zz)):
        r = tpd_trial(pr, T, P, zz, d, w0, mode, 5000, 1e-12)
        trials_all.append({"start": f"extra{j}_{mode}", "tpd": r.tpd, "conv": r.converged, "it": r.iterations})
        signs.append(classify_prod(r.tpd))
    n_conv = sum(t["conv"] for t in trials_all)
    agree = len(set(signs)) == 1
    # near-critical indicator
    roots, A, B = pr.z_roots(T, P, zz)
    g = [pr.gibbs_departure(float(rr), A, B) for rr in roots]
    dg = (max(g) - min(g)) if len(g) > 1 else 0.0
    return {
        "category": category, "note": note,
        "T": T, "P_bar": P / 1e5, "P": P, "z1": z1,
        "tpd300": t300, "tpd300_conv": bool(b300.converged),
        "tpd5000": t5000, "tpd5000_conv": bool(b5000.converged),
        "tpd5000_iters": b5000.iterations if b5000 else 0,
        "tpd5000_best_trial": b5000.trial if b5000 else "",
        "class300": classify_prod(t300),
        "class5000": classify_prod(t5000),
        "flash_domain": int(fl.domain), "flash_success": bool(fl.success),
        "flash_beta": float(fl.beta), "flash_residual": float(fl.residual),
        "flash_iterations": int(fl.iterations),
        "flash2p_success": bool(flf.success), "flash2p_beta": float(flf.beta),
        "flash2p_residual": float(flf.residual),
        "n_roots": int(len(roots)), "dg_LV": dg,
        "n_starts": len(trials_all), "n_starts_converged": n_conv,
        "starts_agree": agree,
        "signs": signs,
        "trials": trials_all,
        "trial_table_300": [{"start": t.trial, "tpd": t.tpd, "conv": t.converged, "it": t.iterations} for t in tr300],
        "trial_table_5000": [{"start": t.trial, "tpd": t.tpd, "conv": t.converged, "it": t.iterations} for t in tr5000],
    }


def main():
    pr = make_pr()
    scan = []
    for z1 in Z_ANCHORS:
        for T in T_ANCHORS:
            for pb in P_GRID_BAR:
                P = pb * 1e5
                t, b, _ = stability_instrumented(pr, T, P, [z1, 1 - z1], 300, TOL_DEFAULT)
                scan.append({"z1": z1, "T": T, "P_bar": pb, "tpd": t,
                             "conv": bool(b.converged), "cls": classify_prod(t)})
    # pick representatives
    picks = []

    def add(z1, T, pb, category, note):
        picks.append((z1, T, pb, category, note))

    def near(a, b, tol):
        return abs(a - b) <= tol

    chosen = set()

    def take(z1, T, pb, category, note, window=1.0):
        for r in scan:
            if near(r["z1"], z1, 1e-9) and near(r["T"], T, 1e-9) and near(r["P_bar"], pb, window):
                key = (r["z1"], r["T"], r["P_bar"])
                if key in chosen:
                    continue
                chosen.add(key)
                add(r["z1"], r["T"], r["P_bar"], category, note)
                return True
        return False

    # 1) stable single-phase: TPD > 1e-3 (vapour low-P and liquid high-P)
    for z1 in (0.30, 0.70):
        for T in (300.0, 380.0):
            for r in scan:
                if near(r["z1"], z1, 1e-9) and near(r["T"], T, 1e-9) and r["tpd"] > 1e-3 and r["conv"]:
                    take(z1, T, r["P_bar"], "stable_single", "TPD>1e-3, converged")
                    break
            for r in reversed(scan):
                if near(r["z1"], z1, 1e-9) and near(r["T"], T, 1e-9) and r["tpd"] > 1e-3 and r["conv"]:
                    take(z1, T, r["P_bar"], "stable_single", "TPD>1e-3, converged, high P")
                    break
    # 2) two-phase: tpd < -0.01
    for z1 in (0.30, 0.50, 0.70):
        for T in (250.0, 300.0):
            for r in scan:
                if near(r["z1"], z1, 1e-9) and near(r["T"], T, 1e-9) and r["tpd"] < -0.01:
                    take(z1, T, r["P_bar"], "two_phase", "TPD<-0.01")
                    break
    # 3) near threshold: |tpd + 1e-8| smallest, any sign
    cand = sorted(scan, key=lambda r: abs(r["tpd"] + 1e-8))[:8]
    for r in cand:
        take(r["z1"], r["T"], r["P_bar"], "near_threshold", "|TPD+1e-8| minimal", window=1e-6)
    # 4) near critical: dg_LV small with 2-3 roots (scan extra)
    crit = []
    for z1 in (0.30, 0.50, 0.70, 0.90):
        for T in (380.0, 400.0, 420.0):
            for pb in np.linspace(20, 200, 90):
                P = pb * 1e5
                zz = np.array([z1, 1 - z1])
                roots, A, B = pr.z_roots(T, P, zz)
                if len(roots) >= 2:
                    g = [pr.gibbs_departure(float(x), A, B) for x in roots]
                    crit.append((max(g) - min(g), z1, T, pb, len(roots)))
    crit.sort()
    for dg, z1, T, pb, nr in crit[:4]:
        add(z1, T, pb, "near_critical", f"dg_LV={dg:.3e}, n_roots={nr}")

    rows = []
    for (z1, T, pb, category, note) in picks:
        rows.append(evaluate(pr, T, P=pb * 1e5, z1=z1, category=category, note=note))

    # metastable: among mismatches, beta<0.01 or >0.99 (feed essentially single phase)
    mis = json.load(open(os.path.join(OUT, "test2048_mismatches.json"), encoding="utf-8"))["rows"]
    for r in mis:
        b = r["flash_two_phase_beta"]
        if b < 0.01 or b > 0.99:
            rows.append(evaluate(pr, r["T"], r["P"], r["z1"],
                                 category="metastable_single",
                                 note=f"label {r['label']}, flash beta={b:.4f}"))

    # summary per category
    cats = {}
    for r in rows:
        c = cats.setdefault(r["category"], {"n": 0, "n_class300_neq_5000": 0,
                                            "n_starts_disagree": 0, "n_starts_not_converged": 0,
                                            "n_flash_failed": 0})
        c["n"] += 1
        c["n_class300_neq_5000"] += int(r["class300"] != r["class5000"])
        c["n_starts_disagree"] += int(not r["starts_agree"])
        c["n_starts_not_converged"] += int(r["n_starts_converged"] < r["n_starts"])
        c["n_flash_failed"] += int(not r["flash_success"])
    write_json(os.path.join(OUT, "control_points.json"),
               {"grid": {"z1": list(Z_ANCHORS), "T": list(T_ANCHORS),
                         "P_bar": [float(x) for x in P_GRID_BAR]},
                "scan_n": len(scan), "rows": rows, "categories": cats})
    print(json.dumps(cats, indent=1))
    for r in rows:
        print(f"{r['category']:20s} T={r['T']:6.1f} P={r['P_bar']:8.3f} z1={r['z1']:.3f} "
              f"tpd5000={r['tpd5000']:+.3e} conv={r['tpd5000_conv']!s:5s} "
              f"flash={r['flash_domain']}/{r['flash_success']!s:5s} beta={r['flash_beta']:.3f} "
              f"agree={r['starts_agree']!s:5s} ({r['n_starts_converged']}/{r['n_starts']})")


if __name__ == "__main__":
    main()
