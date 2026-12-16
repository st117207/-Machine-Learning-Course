"""Stage-2A.1, task 2 (debug): pure-component cubic roots.

Prints the raw (unfiltered) real roots of the PR cubic for pure CH4 and pure
n-C7H16 at several T, P.  ``_roots_from_params`` keeps only roots with Z > B,
so at moderate P and low T only two of the three physical roots survive; the
smallest (liquid) root is discarded.  This script shows which roots are
discarded, to decide whether the pure-component saturation search can use them.

Output: printed only (no files).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import eos_pr, make_pr  # noqa: E402


def raw_roots(A, B):
    a = -(1.0 - B)
    b = A - 3.0 * B * B - 2.0 * B
    c = -(A * B - B * B - B**3)
    third_a = a / 3.0
    p = b - a * a / 3.0
    q = 2.0 * a * a * a / 27.0 - a * b / 3.0 + c
    disc = 0.25 * q * q + (p / 3.0) ** 3
    if disc > 0.0:
        sd = math.sqrt(disc)
        t1, t2 = -0.5 * q + sd, -0.5 * q - sd
        u = math.copysign(abs(t1) ** (1.0 / 3.0), t1)
        v = math.copysign(abs(t2) ** (1.0 / 3.0), t2)
        return np.array([u + v - third_a])
    if disc < 0.0:
        r = math.sqrt(-(p / 3.0) ** 3)
        arg = min(1.0, max(-1.0, -0.5 * q / r))
        phi = math.acos(arg)
        m = 2.0 * math.sqrt(-p / 3.0)
        return np.sort(np.array([m * math.cos(phi / 3.0) - third_a,
                                 m * math.cos((phi + 2 * math.pi) / 3.0) - third_a,
                                 m * math.cos((phi + 4 * math.pi) / 3.0) - third_a]))
    u = math.copysign(abs(-0.5 * q) ** (1.0 / 3.0), -0.5 * q)
    return np.sort(np.array([2.0 * u - third_a, -u - third_a]))


def main():
    pr = make_pr()
    for k, name in ((0, "CH4"), (1, "C7H16")):
        c = pr.components[k]
        x = np.zeros(2)
        x[k] = 1.0
        print(f"== {name}: Tc={c.Tc} K, Pc={c.Pc/1e5:.3f} bar")
        for T in ((110.0, 130.0, 160.0, 185.0) if k == 0 else (300.0, 380.0, 450.0, 530.0)):
            for Pb in (0.5, 1.0, 5.0, 20.0, 40.0):
                params = pr.mixture_parameters(T, x, Pb * 1e5)
                A, B = params.A, params.B
                raw = raw_roots(A, B)
                kept = pr._roots_from_params(params)
                ok = raw > B
                print(f" T={T:6.1f} P={Pb:5.1f} A={A:7.4f} B={B:7.5f} "
                      f"raw={np.round(raw,6)} Z>B={ok} kept={np.round(kept,6)}")
        print()


if __name__ == "__main__":
    main()
