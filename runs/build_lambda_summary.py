"""Build ``runs/lambda_ablation.json`` from the trained ablation runs.

The training of λ ∈ {0, 1e-4, 1e-2} is done separately (it takes hours on the
CPU); this script only *evaluates* the existing checkpoints and writes the
summary consumed by the thesis.  It is the ``--eval-only`` path of
``src/lambda_ablation.py`` plus the construction of the LaTeX table.

Run with::

    python runs/build_lambda_summary.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

LAMBDAS = (0.0, 1.0e-4, 1.0e-3, 1.0e-2)


def _lam_label(lam: float) -> str:
    if lam == 0.0:
        return "0"
    exp = int(round(math.log10(lam)))
    return f"$10^{{{exp}}}$"


def _fmt(value: Any, spec: str = ".3f", missing: str = "---") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return missing
    return format(value, spec)


def latex_table(summary: dict[str, Any]) -> str:
    rows = []
    for run in sorted(summary["runs"], key=lambda r: r["lambda_pinn"]):
        reg = run["regression"]
        two = reg["two_phase"]
        near = reg["near_boundary"]
        fug = run["fugacity"]["two_phase"]
        newt = run["newton"]
        rows.append(
            " & ".join(
                [
                    _lam_label(run["lambda_pinn"]),
                    _fmt(reg["domain_accuracy_percent"], ".2f"),
                    _fmt(reg["overall"]["mae_P_bar"], ".3f"),
                    _fmt(reg["overall"]["mae_T_K"], ".3f"),
                    _fmt(two["mae_P_bar"], ".3f"),
                    _fmt(two["mae_beta"], ".4f"),
                    _fmt(near["mae_P_bar"], ".3f"),
                    _fmt(near["mae_beta"], ".4f"),
                    _fmt(fug["median"], ".3f"),
                    _fmt(fug["p90"], ".2f"),
                    _fmt(newt["f_div_1_percent"], ".2f"),
                ]
            )
            + r" \\"
        )
    body = "\n".join(rows)
    return rf"""\begin{{table}}[ht]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{0pt}}
\caption{{Абляция веса физического штрафа $\lambda_{{\mathrm{{pinn}}}}$ на тестовой выборке ($n=2048$). Архитектура, сид, расписание обучения и пятиэпоховый разогрев совпадают с основным экспериментом. Медиана и p90~--- невязка $\max_i|\ln f_i^L-\ln f_i^V|$ на «сырых» предсказаниях; $f_{{\mathrm{{div}}}}^1$~--- доля расхождений Neural-Newton с первой попытки}}
\label{{tab:lambda-ablation}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}c c cc c cc c cc c@{{}}}}
\toprule
& \multicolumn{{3}}{{c}}{{Вся выборка}} & \multicolumn{{2}}{{c}}{{Двухфазные точки}} & \multicolumn{{2}}{{c}}{{У границы}} & \multicolumn{{2}}{{c}}{{Невязка фугитивностей}} & Ньютон \\
\cmidrule(lr){{2-4}} \cmidrule(lr){{5-6}} \cmidrule(lr){{7-8}} \cmidrule(lr){{9-10}} \cmidrule(lr){{11-11}}
$\lambda_{{\mathrm{{pinn}}}}$ & Точн., \% & MAE $P$, бар & MAE $T$, К & MAE $P$, бар & MAE $\beta$ & MAE $P$, бар & MAE $\beta$ & Медиана & p90 & $f_{{\mathrm{{div}}}}^1$, \% \\
\midrule
{body}
\bottomrule
\end{{tabular*}}
\par\smallskip
\parbox{{\textwidth}}{{\footnotesize У границы~--- двухфазные точки с $0<\beta<0.15$ или $0.85<\beta<1$. Невязка фугитивностей (все двухфазные точки) и $f_{{\mathrm{{div}}}}^1$ (вся выборка) посчитаны до запуска Ньютона при лимите 800 флеш-вызовов на точку.}}
\end{{table}}
"""


def main() -> int:
    from dataset import GeneratedData
    from lambda_ablation import evaluate_run, plot_ablation

    data = GeneratedData.load(os.path.join(ROOT, "data", "test_2048.npz"))
    runs = []
    for lam in LAMBDAS:
        tag = "0" if lam == 0.0 else f"{lam:.0e}".replace("e-0", "e-")
        if abs(lam - 1.0e-3) < 1.0e-12:
            # The main experiment is stored in models/best.pt.
            ckpt = os.path.join(ROOT, "models", "best.pt")
        else:
            ckpt = os.path.join(ROOT, "runs", "lambda_ablation", f"lambda_{tag}", "best.pt")
        if not os.path.exists(ckpt):
            print(f"[summary] missing {ckpt}")
            continue
        print(f"[summary] evaluating lambda={lam:g}")
        started = time.perf_counter()
        entry = evaluate_run(
            ckpt,
            data,
            newton_workers=8,
            newton_budget=300.0,
            tol=1.0e-10,
            max_iter=30,
            timing_repeats=3,
            reuse_benchmark=(abs(lam - 1.0e-3) < 1.0e-12),
        )
        entry["elapsed_seconds"] = time.perf_counter() - started
        runs.append(entry)
        print(
            f"[summary]   acc={entry['regression']['domain_accuracy_percent']:.2f}% "
            f"MAE_P={entry['regression']['overall']['mae_P_bar']:.3f} "
            f"f_div^1={entry['newton']['f_div_1_percent']:.2f}% "
            f"fug_med={entry['fugacity']['two_phase']['median']:.3f}"
        )

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "description": (
            "Ablation of the physics-penalty weight lambda_pinn; all other "
            "hyper-parameters, the seed and the 5-epoch warm-up follow runs/config.json"
        ),
        "test_set": {
            "path": os.path.join(ROOT, "data", "test_2048.npz"),
            "n": int(len(data)),
            "liquid": int((data.domain == 0).sum()),
            "vapour": int((data.domain == 1).sum()),
            "two_phase": int((data.domain == 2).sum()),
        },
        "newton_budget_seconds": 300.0,
        "tolerance": 1.0e-10,
        "runs": runs,
    }
    out = os.path.join(ROOT, "runs", "lambda_ablation.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[summary] wrote {out}")

    table = latex_table(summary)
    table_path = os.path.join(ROOT, "runs", "lambda_ablation_table.tex")
    with open(table_path, "w", encoding="utf-8") as fh:
        fh.write(table)
    print(f"[summary] wrote {table_path}")

    if runs:
        fig = os.path.join(ROOT, "runs", "plots", "lambda_ablation.png")
        plot_ablation(summary, fig)
        import shutil

        shutil.copyfile(fig, os.path.join(ROOT, "thesis", "images", "lambda_ablation.png"))

    print("\n[summary] ===== comparison =====")
    header = (
        f"{'lambda':>8} {'acc%':>6} {'MAE_P':>7} {'MAE_T':>6} {'MAE_b':>7} "
        f"{'2p_P':>6} {'2p_b':>7} {'bnd_P':>6} {'fug_med':>8} {'fug_p90':>8} "
        f"{'fug_nb':>7} {'fdiv1':>6} {'fdiv1_1p':>8} {'fdiv1_2p':>8} {'MAPE_P':>7} {'MAPE_2p':>8}"
    )
    print(header)
    for run in sorted(runs, key=lambda r: r["lambda_pinn"]):
        reg = run["regression"]
        fug = run["fugacity"]
        newt = run["newton"]
        print(
            f"{run['lambda_pinn']:>8.0e} "
            f"{reg['domain_accuracy_percent']:>6.2f} "
            f"{reg['overall']['mae_P_bar']:>7.3f} "
            f"{reg['overall']['mae_T_K']:>6.3f} "
            f"{reg['overall']['mae_beta']:>7.4f} "
            f"{reg['two_phase']['mae_P_bar']:>6.3f} "
            f"{reg['two_phase']['mae_beta']:>7.4f} "
            f"{reg['near_boundary']['mae_P_bar']:>6.3f} "
            f"{fug['two_phase']['median']:>8.3f} "
            f"{fug['two_phase']['p90']:>8.3f} "
            f"{fug['near_boundary']['median']:>7.3f} "
            f"{newt['f_div_1_percent']:>6.2f} "
            f"{newt['f_div_1_single_phase_percent']:>8.2f} "
            f"{newt['f_div_1_two_phase_percent']:>8.2f} "
            f"{reg['overall']['mape_P_percent']:>7.2f} "
            f"{reg['two_phase']['mape_P_percent']:>8.2f}"
        )
    print("[summary] =======================")
    return 0

if __name__ == "__main__":
    sys.exit(main())
