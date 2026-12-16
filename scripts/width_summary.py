import csv, math, statistics as st
from pathlib import Path
R = Path('runs_width')
SN = Path('work/out/sn128/per_point_sn.csv')
NETS = [('w16', 2294, 1302.8), ('w32', 8678, 1333.2), ('w64', 33734, 1350.2), ('w128', 132998, 1590.5)]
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
def med(v):
    v = [x for x in v if not math.isnan(x)]
    return st.median(v) if v else float('nan')
def stats(rows):
    out = {}
    for d in sorted({r['true_domain'] for r in rows}):
        g = [r for r in rows if r['true_domain'] == d]
        t = [fl(r['elapsed_s']) for r in g]
        out[d] = dict(
            n=len(g),
            conv=sum(r['converged_final'] == 'True' for r in g),
            conv1=sum(r['converged_first'] == 'True' for r in g),
            acc=sum(r['pred_domain'] == r['true_domain'] for r in g),
            it=med([fl(r['iterations_final']) for r in g]),
            it1=med([fl(r['iterations_first']) for r in g]),
            fc=med([fl(r['flash_calls']) for r in g]),
            tmed=med(t), tmean=sum(t) / len(t), tsum=sum(t),
            perr=med([fl(r['P_err']) for r in g]),
            terr=med([fl(r['T_err']) for r in g]))
    return out
sn = stats(load(SN, 'sn'))
old = stats(load(SN, 'pinn_nn'))
res = {n: stats(load(R / n / 'per_point.csv')) for n, _, _ in NETS}
doms = sorted(sn.keys())
print('domain codes:', doms, ' n:', [sn[d]['n'] for d in doms])
def block(name, s):
    print('---', name)
    for d in doms:
        x = s[d]
        print('  dom %s: n=%d conv_final=%d conv_first=%d domain_ok=%d | iter_med=%.1f iter1_med=%.1f flash_med=%.0f | t_med=%.4f t_mean=%.4f t_sum=%.2f | P_err_med=%.2e T_err_med=%.2e' % (
            d, x['n'], x['conv'], x['conv1'], x['acc'], x['it'], x['it1'], x['fc'], x['tmed'], x['tmean'], x['tsum'], x['perr'], x['terr']))
    print('  total t_sum = %.2f' % sum(s[d]['tsum'] for d in doms))
block('SN (cold start)', sn)
block('old NN from sn128 (runs_v3, regen 10)', old)
for n, p, c in NETS:
    block('%s params=%d mem=%.1f KiB train_cost=%.0f s' % (n, p, p * 4 / 1024, c), res[n])
print()
print('PAYBACK: N* = train_cost / (mean t_SN - mean t_NN), mean over domain codes with given weights')
dd = {d: {} for d in doms}
two = [d for d in doms if sn[d]['n'] == max(sn[k]['n'] for k in doms)][0]
one = [d for d in doms if d != two]
for n, p, c in NETS + [('w64_v3cost', 33734, 7537.0)]:
    s = res['w64' if n == 'w64_v3cost' else n]
    g = {d: sn[d]['tmean'] - s[d]['tmean'] for d in doms}
    g_single = sum(g[d] for d in one) / len(one)
    g_mix = 0.25 * sum(g[d] for d in one) + 0.5 * g[two]
    def ns(gain):
        return '%.0f points' % (c / gain) if gain > 0 else 'no payback (gain %.3f s/pt)' % gain
    print('%-11s cost=%6.0f | gain single-phase %.3f s/pt -> %s | gain mix 25/25/50 %.3f s/pt -> %s | two-phase gain %.3f s/pt' % (
        n, c, g_single, ns(g_single), g_mix, ns(g_mix), g[two]))