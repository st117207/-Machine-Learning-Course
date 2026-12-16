"""Stage-2A.1, task 5: which exceptions can actually occur inside the TPD loop?

``stability_tpd`` currently catches only ``ValueError``/``FloatingPointError``
(``eos_pr.py:781``).  This script exercises the primitives used by
``_tpd_minimum`` on hostile-but-plausible inputs (pure composition, near-pure
composition, zero/negative composition, extreme T/P, bad start) and records the
exception type or the returned value, so that the exception policy of the design
can be based on what really happens instead of on a guess.

It does not modify ``src/``; ``FloatingPointError`` is *enabled* via
``np.seterr`` in one branch to show whether the loop is sensitive to the global
NumPy error state (it is not: the loop has no division by zero of its own, the
division-by-zero happens inside ``np.log``, which obeys ``np.errstate`` and not
``seterr`` for ``log`` — see the output).

Output: reports/audit/stage2a1/exception_policy.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import ROOT, eos_pr, make_pr, write_json  # noqa: E402

OUT = os.path.join(ROOT, "reports", "audit", "stage2a1")

CASES = [
    ("pure_CH4_130K_5bar", 130.0, 5.0e5, [1.0, 0.0]),
    ("pure_C7_380K_1bar", 380.0, 1.0e5, [0.0, 1.0]),
    ("near_pure_1e-12", 300.0, 1.0e5, [1.0e-12, 1.0 - 1.0e-12]),
    ("near_pure_1e-300", 300.0, 1.0e5, [1.0e-300, 1.0 - 1.0e-300]),
    ("T_zero", 0.0, 1.0e5, [0.7, 0.3]),
    ("T_negative", -10.0, 1.0e5, [0.7, 0.3]),
    ("P_zero", 300.0, 0.0, [0.7, 0.3]),
    ("P_huge", 300.0, 1.0e12, [0.7, 0.3]),
    ("T_above_Tc_mix", 600.0, 1.0e5, [0.7, 0.3]),
    ("T_extreme", 5000.0, 1.0e5, [0.7, 0.3]),
]


def probe(pr, T, P, z):
    z = np.asarray(z, float)
    out = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            roots, A, B = pr.z_roots(T, P, z)
            out["z_roots"] = {"ok": True, "n": int(roots.size)}
        except Exception as exc:  # noqa: BLE001
            out["z_roots"] = {"ok": False, "exc": f"{type(exc).__name__}: {exc}"}
        try:
            v = pr.stability_tpd(T, P, z)
            out["stability_tpd"] = {"ok": True, "value": v}
        except Exception as exc:  # noqa: BLE001
            out["stability_tpd"] = {"ok": False, "exc": f"{type(exc).__name__}: {exc}"}
        out["n_warnings"] = len(caught)
        out["warning_types"] = sorted({type(w.message).__name__ for w in caught})
    return out


def probe_bad_start(pr):
    """A start that is not a composition (zero sum) inside _tpd_minimum."""
    T, P = 300.0, 1.0e5
    z = np.array([0.7, 0.3])
    roots, A, B = pr.z_roots(T, P, z)
    Zf = pr.select_root(roots, A, B, "stable")
    lnphi_feed, _ = pr.ln_phi(T, P, z, Zf)
    d = np.log(z) + lnphi_feed
    res = {}
    for label, w0 in (("zero_start", np.array([0.0, 0.0])),
                      ("negative_start", np.array([-0.5, 1.5])),
                      ("nan_start", np.array([np.nan, 1.0]))):
        try:
            v = pr._tpd_minimum(T, P, z, d, w0, "vapour", 300, 1e-10)
            res[label] = {"ok": True, "value": v}
        except Exception as exc:  # noqa: BLE001
            res[label] = {"ok": False, "exc": f"{type(exc).__name__}: {exc}"}
    return res


def main():
    pr = make_pr()
    out = {"cases": {}, "bad_starts": probe_bad_start(pr),
           "seterr_raise_all": None}
    for name, T, P, z in CASES:
        out["cases"][name] = {"T": T, "P_bar": P / 1e5, "z": z, **probe(pr, T, P, z)}
    # does the global np.seterr("raise") change anything inside the loop?
    old = np.seterr(all="raise")
    try:
        out["seterr_raise_all"] = probe(pr, 130.0, 5.0e5, [1.0, 0.0])
    finally:
        np.seterr(**old)
    write_json(os.path.join(OUT, "exception_policy.json"), out)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
