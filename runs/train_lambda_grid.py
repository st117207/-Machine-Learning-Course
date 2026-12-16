"""Train the lambda_pinn ablation runs sequentially (background entry point).

λ = 1e-3 is the main experiment and is not retrained; only the missing
λ ∈ {0, 1e-4, 1e-2} are trained, with exactly the main-experiment settings
(seed 0, 150 epochs, regen every 10, 5-epoch warm-up, runs/config.json).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from lambda_ablation import tag_of, train_run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "runs", "config.json")

if __name__ == "__main__":
    for lam in (0.0, 1.0e-4, 1.0e-2):
        out = os.path.join(ROOT, "runs", "lambda_ablation", f"lambda_{tag_of(lam)}")
        if os.path.exists(os.path.join(out, "best.pt")):
            print(f"[train-all] lambda={lam:g} already trained, skipping")
            continue
        train_run(lam, out, CONFIG, workers=8)
    print("[train-all] done")
