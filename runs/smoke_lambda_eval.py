import sys, json, os
sys.path.insert(0, os.path.join(os.getcwd(), "src"))
import numpy as np
from dataset import GeneratedData
from lambda_ablation import evaluate_run

if __name__ == "__main__":
    d = GeneratedData.load("data/test_2048.npz")
    idx = np.concatenate([np.where(d.domain == 0)[0][:4], np.where(d.domain == 1)[0][:4], np.where(d.domain == 2)[0][:8]])
    sub = GeneratedData(
        rho=d.rho[idx], e=d.e[idx], z1=d.z1[idx], P=d.P[idx], T=d.T[idx], beta=d.beta[idx],
        domain=d.domain[idx], x1=d.x1[idx], y1=d.y1[idx], normalizer=d.normalizer, config=d.config,
    )
    r = evaluate_run("models/best.pt", sub, newton_workers=2, newton_budget=300.0, tol=1e-10, max_iter=30, timing_repeats=1)
    print(json.dumps({k: r[k] for k in ("regression", "fugacity", "newton")}, indent=1)[:3000])
