import csv, sys, os
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import benchmark
from dataset import GeneratedData
data = GeneratedData.load(str(ROOT / 'runs_v3' / 'test_2048_fc.npz'))
P = np.asarray(data.P, float); T = np.asarray(data.T, float); B = np.asarray(data.beta, float)
D = np.asarray(data.domain)
pscale = 1e-5 if np.nanmedian(P) > 1e4 else 1.0
print('data.P median = %.4g -> factor to bar = %g' % (np.nanmedian(P), pscale))
print('true domains:', {int(d): int((D == d).sum()) for d in np.unique(D)})
rows = []
for n in ['w16', 'w32', 'w64', 'w128']:
    m = benchmark.load_models([str(ROOT / 'runs_width' / 'models' / n / 'best.pt')])[0]
    pr = benchmark.predict_batches(m, data)
    print(n, 'pred keys:', list(pr.keys()))
    p = np.asarray(pr['P'], float); t = np.asarray(pr['T'], float); b = np.asarray(pr['beta'], float)
    dk = [k for k in ('domain', 'pred_domain', 'dom') if k in pr]
    pdom = np.asarray(pr[dk[0]]) if dk else None
    def mae(a, b_, mask, s=1.0):
        return float(np.mean(np.abs(a[mask] - b_[mask])) * s)
    allm = np.ones(len(P), bool)
    r = dict(net=n,
             P_all_bar=mae(p, P, allm, pscale), T_all_K=mae(t, T, allm), beta_all=mae(b, B, allm),
             beta_two=mae(b, B, D == 2))
    for d, nm in ((0, 'liq'), (1, 'vap'), (2, 'two')):
        mk = D == d
        r['P_%s_bar' % nm] = mae(p, P, mk, pscale)
        r['T_%s_K' % nm] = mae(t, T, mk)
    r['domain_ok'] = int((pdom == D).sum()) if pdom is not None else -1
    rows.append(r)
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
with open(ROOT / 'runs_width' / 'start_mae.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print('written runs_width/start_mae.csv')