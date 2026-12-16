import csv, math, statistics as st
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'legend.fontsize': 7, 'pdf.fonttype': 42})
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'thesis' / 'images' / 'width'
OUT.mkdir(parents=True, exist_ok=True)
NETS = [('w16', 2294, 1302.8), ('w32', 8678, 1333.2), ('w64', 33734, 1350.2), ('w128', 132998, 1590.5)]
V3COST = 7537.0
DOMS = ['0', '1', '2']
DNAME = {'0': 'жидкость', '1': 'пар', '2': 'двухфазная'}
DCOL = {'0': 'tab:blue', '1': 'tab:orange', '2': 'tab:green'}

def fl(x):
    try:
        return float(x)
    except Exception:
        return float('nan')

def load(p, solver=None):
    with open(p, encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if solver:
        rows = [r for r in rows if r['solver'] == solver]
    return rows

def stats(rows):
    out = {}
    for d in DOMS:
        g = [r for r in rows if r['true_domain'] == d]
        out[d] = dict(it=st.median([fl(r['iterations_final']) for r in g]),
                      fc=st.median([fl(r['flash_calls']) for r in g]),
                      tm=sum(fl(r['elapsed_s']) for r in g) / len(g))
    return out

sn = stats(load(ROOT / 'work/out/sn128/per_point_sn.csv', 'sn'))
res = {n: stats(load(ROOT / 'runs_width' / n / 'per_point.csv')) for n, _, _ in NETS}
mae = {r['net']: r for r in csv.DictReader(open(ROOT / 'runs_width' / 'start_mae.csv', encoding='utf-8'))}
xs = [p for _, p, _ in NETS]

def setx(ax):
    ax.set_xscale('log')
    ax.set_xticks(xs)
    ax.set_xticklabels(['2,3k', '8,7k', '33,7k', '133k'])
    ax.minorticks_off()
    ax.set_xlabel('число параметров')

# ---------- figure 1: start quality and Newton cost ----------
fig, axs = plt.subplots(2, 3, figsize=(6.45, 5.7))
def top(ax, title, yl, series, thr=None):
    for key, lab, col, lw, mk in series:
        ax.plot(xs, [float(mae[n][key]) for n, _, _ in NETS], color=col, lw=lw, marker=mk, ms=4, label=lab)
    if thr is not None:
        ax.axhline(thr, color='crimson', ls='-.', lw=0.9)
    ax.set_title(title); ax.set_ylabel(yl); setx(ax)
top(axs[0, 0], '(а) давление, старт', 'MAE, бар',
    [('P_all_bar', 'все', 'k', 2.0, 'D'), ('P_liq_bar', 'жидкость', 'tab:blue', 1.0, 'o'),
     ('P_vap_bar', 'пар', 'tab:orange', 1.0, 's'), ('P_two_bar', 'двухфазная', 'tab:green', 1.0, '^')], 5.0)
axs[0, 0].set_yscale('log')
top(axs[0, 1], '(б) температура, старт', 'MAE, К',
    [('T_all_K', 'все', 'k', 2.0, 'D'), ('T_liq_K', 'жидкость', 'tab:blue', 1.0, 'o'),
     ('T_vap_K', 'пар', 'tab:orange', 1.0, 's'), ('T_two_K', 'двухфазная', 'tab:green', 1.0, '^')], 1.0)
top(axs[0, 2], r'(в) доля пара $\beta$, старт', r'MAE $\beta$',
    [('beta_all', 'все 2048', 'k', 2.0, 'D'), ('beta_two', 'двухфазные', 'tab:green', 1.0, '^')])
def bottom(ax, title, yl, key, log=False):
    for d in DOMS:
        ax.plot(xs, [res[n][d][key] for n, _, _ in NETS], color=DCOL[d], marker='o', ms=4, lw=1.2, label=DNAME[d])
        ax.axhline(sn[d][key], color=DCOL[d], ls='--', lw=1.0)
    ax.set_title(title); ax.set_ylabel(yl); setx(ax)
    if log:
        ax.set_yscale('log')
bottom(axs[1, 0], '(г) итерации Ньютона (медиана)', 'итераций', 'it')
bottom(axs[1, 1], '(д) вызовы флеша (медиана)', 'вызовов', 'fc', True)
bottom(axs[1, 2], '(е) время точки (среднее), с', 'с', 'tm', True)
fig.tight_layout()
from matplotlib.lines import Line2D
hs = [Line2D([], [], color='k', lw=2, marker='D', ms=4), Line2D([], [], color='tab:blue', marker='o', ms=4), Line2D([], [], color='tab:orange', marker='o', ms=4), Line2D([], [], color='tab:green', marker='o', ms=4), Line2D([], [], color='0.3', ls='--', lw=1.0)]
fig.legend(hs, ['все 2048 (а–в)', 'жидкость', 'пар', 'двухфазная', 'SN (г–е)'], loc='lower center', ncol=5, frameon=False, fontsize=7)
fig.subplots_adjust(bottom=0.14)
fig.savefig(OUT / 'fig_width_newton.pdf')
fig.savefig(OUT / 'fig_width_newton.png', dpi=300)

# ---------- figure 2: payback ----------
def mean_t(s, w):
    return sum(w[d] * s[d]['tm'] for d in DOMS)
loads = [('(а) только однофазные точки', {'0': 0.5, '1': 0.5, '2': 0.0}),
         ('(б) смесь 25/25/50', {'0': 0.25, '1': 0.25, '2': 0.5})]
cols = ['#9ecae1', '#6baed6', '#3182bd', '#08519c']
N = np.logspace(0, 4.3, 200)
fig, axs = plt.subplots(1, 2, figsize=(6.45, 3.7))
for ax, (title, w) in zip(axs, loads):
    tsn = mean_t(sn, w)
    ax.plot(N, N * tsn, color='crimson', lw=1.6, label='SN')
    runs = [(n, c, res[n], cols[i], '-') for i, (n, _, c) in enumerate(NETS)]
    runs.append(('w64, основная матрица', V3COST, res['w64'], 'k', '--'))
    for n, c, s, col, ls in runs:
        tn = mean_t(s, w)
        ax.plot(N, c + N * tn, color=col, ls=ls, lw=1.2, label='%s (%d с)' % (n, int(c + 0.5)))
        if tsn > tn:
            ns = c / (tsn - tn)
            ax.plot([ns], [ns * tsn], 'o', color=col, ms=3.5)
            print(title, n, 'N* = %.0f' % ns)
        else:
            print(title, n, 'no payback')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('число решённых точек'); ax.set_ylabel('суммарное время, с')
    ax.set_title(title)
fig.tight_layout()
h_, l_ = axs[1].get_legend_handles_labels()
fig.legend(h_, l_, loc='lower center', ncol=3, frameon=False, fontsize=7)
fig.subplots_adjust(bottom=0.28)
fig.savefig(OUT / 'fig_width_payback.pdf')
fig.savefig(OUT / 'fig_width_payback.png', dpi=300)
print('done')