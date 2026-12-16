"""Figures for the step-2 diagnostics (conditioning, noise, confusion map).

Reads ``runs/diagnostics.json`` and ``runs/conditioning_points.json`` produced by
:mod:`step2_diagnostics` and writes PNG files to ``runs/plots`` and
``thesis/images``.  No model is loaded and nothing is retrained.

Usage::

    python src/step2_plots.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROJECT_ROOT, "data", "test_2048.npz")

PLOTS = ("conditioning_vs_convergence.png", "noise_robustness.png", "domain_error_map.png")


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 9.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.5,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )
    return plt


def _save(plt, fig, name: str) -> None:
    for directory in (os.path.join(PROJECT_ROOT, "runs", "plots"),
                      os.path.join(PROJECT_ROOT, "thesis", "images")):
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, name)
        fig.savefig(path)
        print(f"[step2-plots] wrote {path}")
    plt.close(fig)


def plot_conditioning(plt, diagnostics: dict, points: dict) -> None:
    lc = np.asarray(points["log10_cond_guess"], dtype=float)
    lct = np.asarray(points["log10_cond_true"], dtype=float)
    conv = np.asarray(points["converged"], dtype=bool)
    conv1 = np.asarray(points.get("converged_first", conv), dtype=bool)
    dom = np.asarray(points["domain"], dtype=int)
    ok = np.isfinite(lc) & np.isfinite(lct)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # (a) share of points and convergence per log10 kappa band.
    ax = axes[0]
    bands = diagnostics["conditioning"].get("bands", [])
    labels, shares, convs, convs1 = [], [], [], []
    for band in bands:
        hi = band["hi"]
        labels.append(rf"$[{band['lo']:.0f},{hi:.0f})$" if hi is not None else rf"$\geq {band['lo']:.0f}$")
        shares.append(band["share_percent"])
        convs.append(band["converged_percent"])
        convs1.append(band.get("converged_first_percent", band["converged_percent"]))
    x = np.arange(len(labels))
    ax.bar(x - 0.18, shares, width=0.34, color="#b8c4d6", label="доля точек")
    ax.bar(x + 0.18, convs, width=0.34, color="#2b6cb0", label="сошлось, %")
    for index, value in enumerate(convs):
        ax.text(x[index] + 0.18, value + 1.5, f"{value:.0f}", ha="center", fontsize=7.5, color="#1a365d")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel(r"$\log_{10}\kappa(J)$ в стартовой точке")
    ax.set_ylabel("% точек / % сходимости")
    ax.set_ylim(0, 118)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper center", frameon=False, ncol=2)
    ax.set_title("(а) обусловленность и сходимость")

    # (b) per-domain distribution of log10 kappa (at the exact state).
    ax = axes[1]
    names = ["liquid", "vapour", "two_phase"]
    pretty = ["жидкость", "пар", "двухфазный"]
    colors = ["#718096", "#2b6cb0", "#38a169"]
    data = [lct[ok & (dom == d)] for d in range(3)]
    parts = ax.violinplot(data, showextrema=False, widths=0.8)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_alpha(0.55)
        body.set_edgecolor(color)
    for index, (values, color) in enumerate(zip(data, colors), start=1):
        med = float(np.median(values))
        ax.plot([index - 0.25, index + 0.25], [med, med], color=color, lw=2.0)
        ax.annotate(f"{med:.1f}", (index, med), xytext=(9, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=7.5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_xticks(range(1, 4))
    ax.set_xticklabels(pretty, fontsize=8)
    ax.set_ylabel(r"$\log_{10}\kappa(J)$ (точное состояние)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title("(б) обусловленность по доменам")

    fig.tight_layout()
    _save(plt, fig, "conditioning_vs_convergence.png")


def plot_noise(plt, diagnostics: dict) -> None:
    cases = diagnostics["noise"].get("cases", [])
    if not cases:
        return
    # Compact tick labels: 0 / 0.1 % / 1 %.
    tick_labels = []
    for c in cases:
        sig = 100.0 * c["sigma"]
        tick_labels.append("0" if sig == 0 else f"{sig:g} %")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9))
    x = np.arange(len(cases))

    ax = axes[0]
    vals = [c["mae_P_bar"] for c in cases]
    ax.plot(x, vals, "s-", color="#2b6cb0", label=r"MAE $P$, бар")
    for index, v in enumerate(vals):
        dx = 12 if index == 0 else 0
        ax.annotate(f"{v:.2f}", (x[index], v), textcoords="offset points",
                    xytext=(dx, 7), ha="center", fontsize=7.5)
    ax.set_ylim(min(vals) * 0.9, max(vals) * 1.08)
    ax.set_ylabel(r"MAE $P$, бар")
    ax.set_title("(а) ошибка давления")

    ax = axes[1]
    vals = [c["mae_T_K"] for c in cases]
    ax.plot(x, vals, "^-", color="#c05621", label=r"MAE $T$, К")
    for index, v in enumerate(vals):
        dx = 12 if index == 0 else 0
        ax.annotate(f"{v:.2f}", (x[index], v), textcoords="offset points",
                    xytext=(dx, 7), ha="center", fontsize=7.5)
    ax.set_ylim(min(vals) * 0.9, max(vals) * 1.08)
    ax.set_ylabel(r"MAE $T$, К")
    ax.set_title("(б) ошибка температуры")

    ax = axes[2]
    acc = [c["accuracy_percent"] for c in cases]
    conv = [c["converged_final_percent"] for c in cases]
    ax.plot(x, acc, "s-", color="#2f855a", label="точность домена")
    ax.plot(x, conv, "o-", color="#2b6cb0", label="сошлось, %")
    for index, v in enumerate(conv):
        dx = 12 if index == 0 else 0
        ax.annotate(f"{v:.1f}", (x[index], v), textcoords="offset points",
                    xytext=(dx, -13), ha="center", fontsize=7.5, color="#2b6cb0")
    ax.set_ylim(min(90.0, min(conv) - 3), 102.0)
    ax.set_ylabel("%")
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    ax.set_title("(в) домен и сходимость")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, fontsize=8)
        ax.set_xlabel(r"относительный шум $\sigma$ во входе")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Чувствительность к шуму во входных данных (без дообучения)", fontsize=9.5)
    fig.tight_layout()
    _save(plt, fig, "noise_robustness.png")


def plot_error_map(plt, diagnostics: dict) -> None:
    with np.load(DATA) as d:
        P = d["P"] / 1.0e5
        T = d["T"]
        z1 = d["z1"]
        domain = d["domain"].astype(int)
        beta = d["beta"]
    cm = np.asarray(diagnostics["confusion"])
    err = np.zeros(len(P), dtype=bool)
    # Misclassified indices cached by the diagnostics step.
    cache = os.path.join(PROJECT_ROOT, "runs", "err_idx.npy")
    if os.path.exists(cache):
        idx = np.load(cache).astype(int)
        err[idx[idx < len(P)]] = True
    near = (beta < 0.15) | (beta > 0.85)

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    colors = {0: "#718096", 1: "#2b6cb0", 2: "#38a169"}
    names = {0: "жидкость", 1: "пар", 2: "двухфазный"}
    for d in (0, 1, 2):
        mask = domain == d
        ax.scatter(P[mask], T[mask], s=4, color=colors[d], alpha=0.45 if d != 2 else 0.35,
                   label=f"{names[d]} (n={int(mask.sum())})", linewidths=0)
    # Boundary band of the two-phase region, for context.
    band = (domain == 2) & near
    ax.scatter(P[band], T[band], s=10, facecolors="none", edgecolors="#ed8936", linewidths=0.5,
               label="у границы двухфазной области")
    if err.any():
        ax.scatter(P[err], T[err], s=90, marker="x", color="#c53030", linewidths=1.6,
                   label=f"ошибка классификации (n={int(err.sum())})", zorder=5)
    ax.set_xscale("log")
    ax.set_xlabel(r"$P$, бар")
    ax.set_ylabel(r"$T$, К")
    ax.set_title(f"Фазовые домены на тестовой выборке; ошибок классификации: {int(cm.sum() - np.trace(cm))}")
    ax.legend(loc="upper left", frameon=False, markerscale=2.0, fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(plt, fig, "domain_error_map.png")


def main() -> int:
    with open(os.path.join(PROJECT_ROOT, "runs", "diagnostics.json"), encoding="utf-8") as fh:
        diagnostics = json.load(fh)
    points = {}
    path = os.path.join(PROJECT_ROOT, "runs", "conditioning_points.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            points = json.load(fh)
    plt = _plt()
    if points:
        plot_conditioning(plt, diagnostics, points)
    plot_noise(plt, diagnostics)
    plot_error_map(plt, diagnostics)
    # Drop stale figures from an aborted first run.
    return 0


if __name__ == "__main__":
    sys.exit(main())
