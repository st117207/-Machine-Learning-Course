"""Stage-2A.1, task 2: the pure-component / near-pure branch.

Questions:
  1. For pure CH4 (z1 = 1) and pure n-C7H16 (z1 = 0), for T below the critical
     temperature and P below / near / above the saturation pressure: what does
     the PR EOS say about the stable state (one phase, or L-V coexistence)?
  2. What does the proposed ``min(z) < 1e-12`` branch return?
  3. For nearly pure mixtures (z2 = 1e-12, 1e-10, 1e-8) is the answer stable
     under the proposed rule?

Nothing in src/ is changed.  The saturation pressure of a pure component is
computed *independently of the cubic root count*: at coexistence the fugacity
of the liquid root equals the fugacity of the vapour root, so Psat solves
``ln phi_liquid(Psat) - ln phi_vapour(Psat) = 0``.  This is a physical
coexistence condition (Maxwell equal-area), not a root-count heuristic.
The two-phase flash of the project (``_two_phase_flash``) is used as a second,
independent check.

Output: reports/audit/stage2a1/pure_component.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import ROOT, THRESH, eos_pr, make_pr, write_json  # noqa: E402

OUT = os.path.join(ROOT, "reports", "audit", "stage2a1")


def psat(pr, name, T):
    """Pure-component saturation pressure from equal fugacity of the two roots."""
    k = 0 if name == "CH4" else 1
    x = np.zeros(2)
    x[k] = 1.0
    c = pr.components[k]

    def gap(P):
        params = pr.mixture_parameters(T, x, P)
        roots = pr._roots_from_params(params)
        if roots.size < 2:
            return None
        Zl, Zv = roots[0], roots[-1]
        lnphi_l, _ = pr.ln_phi(T, P, x, Zl, params)
        lnphi_v, _ = pr.ln_phi(T, P, x, Zv, params)
        return float(lnphi_l[k] - lnphi_v[k])

    # dense log-P grid: the zero of gap(P) is the *outer* one (the inner
    # crossing of the middle root is not a coexistence point)
    grid = np.logspace(math.log10(0.05 * c.Pc), math.log10(0.999 * c.Pc), 3000)
    prev = None
    brackets = []
    for P in grid:
        g = gap(float(P))
        if g is None:
            prev = None
            continue
        if prev is not None and prev[1] * g <= 0.0 and abs(prev[1] - g) > 0.0:
            brackets.append((prev[0], float(P)))
        prev = (float(P), g)
    bracket = brackets[-1] if brackets else None
    if bracket is None:
        return None, [b[0] / 1e5 for b in brackets]
    lo, hi = bracket
    glo = gap(lo)
    for _ in range(300):
        mid = math.sqrt(lo * hi)
        g = gap(mid)
        if g is None:
            return None, [b[0] / 1e5 for b in brackets]
        if g == 0.0:
            return mid, [b[0] / 1e5 for b in brackets]
        if g * glo <= 0.0:
            hi = mid
        else:
            lo = mid
            glo = g
        if hi / lo - 1.0 < 1e-13:
            break
    return math.sqrt(lo * hi), [b[0] / 1e5 for b in brackets]


def n_roots(pr, name, T, P):
    k = 0 if name == "CH4" else 1
    x = np.zeros(2)
    x[k] = 1.0
    return int(pr._roots_from_params(pr.mixture_parameters(T, x, P)).size)


def state_report(pr, T, P, z):
    out = {"T": T, "P_bar": P / 1e5, "z1": float(z[0])}
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            tpd = pr.stability_tpd(T, P, z)
        out["stability_tpd"] = tpd
        out["finite"] = bool(np.isfinite(tpd))
        out["proposed_degenerate"] = bool(min(z) < 1e-12)
        if out["proposed_degenerate"]:
            out["proposed_status"] = "stable_single (degenerate)"
        elif np.isfinite(tpd) and tpd < THRESH:
            out["proposed_status"] = "unstable"
        elif np.isfinite(tpd):
            out["proposed_status"] = "stable_single"
        else:
            out["proposed_status"] = "inconclusive"
    except Exception as exc:  # noqa: BLE001
        out["stability_tpd_exc"] = f"{type(exc).__name__}: {exc}"
    try:
        res = pr._two_phase_flash(T, P, z)
        out["flash_domain"] = int(res.domain)
        out["flash_success"] = bool(res.success)
        out["flash_beta"] = float(res.beta)
        out["flash_residual"] = float(res.residual)
    except Exception as exc:  # noqa: BLE001
        out["flash_exc"] = f"{type(exc).__name__}: {exc}"
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            fl = pr.flash(T, P, z)
        out["prod_flash_domain"] = int(fl.domain)
        out["prod_flash_success"] = bool(fl.success)
        out["prod_flash_beta"] = float(fl.beta)
    except Exception as exc:  # noqa: BLE001
        out["prod_flash_exc"] = f"{type(exc).__name__}: {exc}"
    return out


def main():
    pr = make_pr()
    result = {"components": {}, "near_pure": {}}
    for name, temps in (("CH4", (110.0, 130.0, 160.0, 185.0)),
                        ("C7H16", (300.0, 380.0, 450.0, 530.0))):
        c = pr.components[0] if name == "CH4" else pr.components[1]
        k = 0 if name == "CH4" else 1
        comp = {"Tc": c.Tc, "Pc_bar": c.Pc / 1e5, "rows": []}
        for T in temps:
            ps, raw_brackets = psat(pr, name, T)
            row = {"T": T, "Psat_bar": None if ps is None else ps / 1e5,
                   "raw_fugacity_crossings_bar": raw_brackets}
            comp["rows"].append(row)
            if ps is None:
                continue
            z = np.zeros(2)
            z[k] = 1.0
            for label, P in (("below", 0.5 * ps), ("near", ps), ("above", 1.5 * ps),
                             ("very_above", min(0.99 * c.Pc, 10.0 * ps))):
                r = state_report(pr, T, P, z)
                r["case"] = label
                r["P_over_Psat"] = P / ps
                r["n_roots"] = n_roots(pr, name, T, P)
                row.setdefault("states", []).append(r)
        result["components"][name] = comp

    for eps in (1e-12, 1e-10, 1e-8):
        key = f"{eps:.0e}"
        result["near_pure"][key] = []
        for base, T, Pbar in (("CH4", 130.0, 5.0), ("CH4", 130.0, 25.0),
                              ("C7H16", 380.0, 1.0), ("C7H16", 380.0, 10.0)):
            for side, z in (("z1=1-eps", np.array([1.0 - eps, eps])),
                            ("z1=eps", np.array([eps, 1.0 - eps]))):
                r = state_report(pr, T, Pbar * 1e5, z)
                r.update({"base": base, "side": side})
                result["near_pure"][key].append(r)
    write_json(os.path.join(OUT, "pure_component.json"), result)
    print(json.dumps(result, indent=1, default=str))


if __name__ == "__main__":
    main()
