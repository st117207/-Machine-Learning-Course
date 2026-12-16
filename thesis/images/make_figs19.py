import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "pdf.fonttype": 42})
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "b15"

def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"))
    fig.savefig(OUT / (name + ".png"), dpi=300)
    print("сохранено:", OUT / (name + ".pdf"), "и .png; размер, дюймы:", fig.get_size_inches())

# ---------- R2: штраф по сидам (значения из таблицы 5) ----------
def fig_penalty():
    panels = [
        ("(а) давление", "MAE, бар",
         [4.829, 5.804, 4.418], [4.826, 5.544, 4.481], (5.017, 4.950), 5.0, (4.2, 6.0)),
        ("(б) температура", "MAE, К",
         [0.945, 0.687, 0.883], [0.825, 0.761, 0.955], (0.838, 0.847), 1.0, (0.65, 1.05)),
        (r"(в) доля пара $\beta$", r"MAE $\beta$ (все 2048 точек)",
         [0.0023, 0.0026, 0.0024], [0.0027, 0.0019, 0.0032], (0.002456, 0.002605), None, (0.0016, 0.0035)),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(6.45, 3.0))
    styles = [("o", "-"), ("s", "--"), ("^", ":")]
    x = [0, 1]
    for ax, (title, yl, a, b, mean, thr, ylim) in zip(axs, panels):
        for s in range(3):
            ax.plot(x, [a[s], b[s]], color="0.15", marker=styles[s][0], ls=styles[s][1],
                    ms=5, lw=1.2, label="сид %d" % s)
        ax.plot(x, list(mean), color="tab:blue", lw=2.4, marker="D", ms=5, label="среднее по трём сидам")
        if thr is not None:
            ax.axhline(thr, color="crimson", ls="-.", lw=0.9, label="порог (5 бар; 1 К)")
        ax.set_xlim(-0.4, 1.4)
        ax.set_ylim(*ylim)
        ax.set_xticks(x)
        ax.set_xticklabels([r"$\lambda=0$", r"$\lambda=10^{-3}$"])
        ax.set_title(title)
        ax.set_ylabel(yl)
        ax.grid(alpha=0.25)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, columnspacing=1.0, handlelength=2.0)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.92, bottom=0.27, wspace=0.55)
    save(fig, "fig19_22_penalty_seeds")
    plt.close(fig)

# ---------- R5: время решения точки, SN и NN ----------
def dom_index(v):
    s = str(v).strip().lower()
    if s in ("0", "0.0", "liquid", "liq", "l", "жидкость"):
        return 0
    if s in ("1", "1.0", "vapor", "vapour", "vap", "v", "gas", "пар"):
        return 1
    if s in ("2", "2.0", "two_phase", "twophase", "two-phase", "2p", "двухфазная", "lv"):
        return 2
    raise ValueError("неизвестное значение true_domain: %r" % v)

def fig_time():
    path = ROOT / "work" / "out" / "sn128" / "per_point_sn.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    print("solver:", sorted(set(r["solver"] for r in rows)))
    print("true_domain:", sorted(set(r["true_domain"] for r in rows)))
    names = ["жидкость", "пар", "двухфазная"]
    data = {"sn": [[], [], []], "pinn_nn": [[], [], []]}
    for r in rows:
        if r["solver"] in data:
            try:
                t = float(r["elapsed_s"])
            except ValueError:
                continue
            if np.isfinite(t) and t > 0:
                data[r["solver"]][dom_index(r["true_domain"])].append(t)
    for sv in data:
        print(sv, "n по областям:", [len(v) for v in data[sv]],
              "медианы, с:", [round(float(np.median(v)), 4) for v in data[sv]])
    fig, ax = plt.subplots(figsize=(6.45, 2.8))
    rng = np.random.default_rng(0)
    cfg = {"sn": (-0.2, "tab:blue", True), "pinn_nn": (0.2, "tab:red", False)}
    for sv, (off, col, filled) in cfg.items():
        for d in range(3):
            v = np.array(data[sv][d])
            xs = d + off + rng.uniform(-0.07, 0.07, len(v))
            ax.scatter(xs, v, s=10, marker="o", facecolors=col if filled else "none",
                       edgecolors=col, linewidths=0.8, alpha=0.75, zorder=2)
            q25, med, q75 = np.percentile(v, [25, 50, 75])
            ax.vlines(d + off, q25, q75, color="k", lw=1.4, zorder=3)
            ax.hlines(med, d + off - 0.13, d + off + 0.13, color="k", lw=2.4, zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks([0, 1, 2])
    ns = [len(data["sn"][d]) for d in range(3)]
    ax.set_xticklabels(["%s\n%d точки на решатель" % (names[d], ns[d]) for d in range(3)])
    ax.set_ylabel("время решения точки, с")
    ax.grid(alpha=0.25, which="major")
    handles = [Line2D([], [], marker="o", ls="", color="tab:blue", label="SN (холодный старт)"),
               Line2D([], [], marker="o", ls="", mfc="none", color="tab:red", label="NN (сеть + Ньютон)"),
               Line2D([], [], color="k", lw=2.4, label="медиана"),
               Line2D([], [], color="k", lw=1.4, label="q25–q75")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.97, bottom=0.30)
    save(fig, "fig19_25_time")
    plt.close(fig)

if __name__ == "__main__":
    fig_penalty()
    fig_time()