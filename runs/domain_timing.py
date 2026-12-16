"""Per-domain timing table straight from ``runs/benchmark_results.json``.

Both methods were measured in the same benchmark run (same machine, same
per-point 15 s budget, 10 worker processes), so the per-domain means and
medians of wall-clock time are directly comparable.  This script only
aggregates the stored per-point arrays; it does not re-run anything.

Outputs:

* ``runs/domain_timing.json``          -- the numbers;
* ``runs/domain_timing_table.tex``     -- the LaTeX table (tab:domain-timing).
"""

from __future__ import annotations

import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOMAINS = (("Жидкость", 0), ("Пар", 1), ("Двухфазные", 2))


def _fmt(value: float, digits: int = 1) -> str:
    text = f"{value:.{digits}f}"
    return text.replace(".", ",") if "." in text else text


def main() -> None:
    with open(os.path.join(ROOT, "runs", "benchmark_results.json"), encoding="utf-8") as fh:
        bench = json.load(fh)
    data = np.load(os.path.join(ROOT, "data", "test_2048.npz"))
    domain = data["domain"]

    sn = bench["newton"]["standalone_newton"]["per_point"]
    nn = bench["newton"]["neural_newton"]["per_point"]
    arrays = {
        "sn": {
            "elapsed": np.asarray(sn["elapsed"], dtype=float),
            "first": np.asarray(sn["converged_first"], dtype=bool),
            "final": np.asarray(sn["converged_final"], dtype=bool),
            "iters": np.asarray(sn["iterations"], dtype=float),
        },
        "nn": {
            "elapsed": np.asarray(nn["elapsed"], dtype=float),
            "first": np.asarray(nn["converged_first"], dtype=bool),
            "final": np.asarray(nn["converged_final"], dtype=bool),
            "iters": np.asarray(nn["iterations"], dtype=float),
        },
    }

    def block(mask: np.ndarray) -> dict:
        out = {"n": int(mask.sum())}
        for key, arr in arrays.items():
            converged = mask & arr["final"]
            out[key] = {
                "f_div_1_percent": 100.0 * float(np.mean(~arr["first"][mask])),
                "f_div_2_percent": 100.0 * float(np.mean(~arr["final"][mask])),
                "mean_iterations_converged": float(np.mean(arr["iters"][converged])),
                "median_ms_converged": 1.0e3 * float(np.median(arr["elapsed"][converged])),
                "mean_ms_converged": 1.0e3 * float(np.mean(arr["elapsed"][converged])),
                "mean_ms_all": 1.0e3 * float(np.mean(arr["elapsed"][mask])),
                "median_ms_all": 1.0e3 * float(np.median(arr["elapsed"][mask])),
            }
        return out

    summary = {
        "description": (
            "Per-domain speed from runs/benchmark_results.json (one benchmark run, "
            "10 workers, 15 s per-point budget). Time statistics are over converged "
            "points; divergence shares are over all points of the domain."
        ),
        "flash_limit_percent": {
            "sn": bench["newton"]["standalone_newton"]["flash_limit_percent"],
            "nn": bench["newton"]["neural_newton"]["flash_limit_percent"],
        },
        "single_phase": block(domain != 2),
        "liquid": block(domain == 0),
        "vapour": block(domain == 1),
        "two_phase": block(domain == 2),
        "all": block(np.ones(len(domain), dtype=bool)),
    }
    with open(os.path.join(ROOT, "runs", "domain_timing.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    rows = []
    for title, code in DOMAINS:
        b = summary["liquid" if code == 0 else "vapour" if code == 1 else "two_phase"]
        rows.append(
            f"{title} & {b['n']} & "
            f"{_fmt(b['sn']['f_div_1_percent'])} & {_fmt(b['sn']['mean_iterations_converged'], 2)} & "
            f"{_fmt(b['sn']['median_ms_converged'], 0)} & "
            f"{_fmt(b['nn']['f_div_1_percent'])} & {_fmt(b['nn']['mean_iterations_converged'], 2)} & "
            f"{_fmt(b['nn']['median_ms_converged'], 0)} \\\\"
        )
    b = summary["all"]
    rows.append(r"\midrule")
    rows.append(
        f"Вся выборка & {b['n']} & "
        f"{_fmt(b['sn']['f_div_1_percent'])} & {_fmt(b['sn']['mean_iterations_converged'], 2)} & "
        f"{_fmt(b['sn']['median_ms_converged'], 0)} & "
        f"{_fmt(b['nn']['f_div_1_percent'])} & {_fmt(b['nn']['mean_iterations_converged'], 2)} & "
        f"{_fmt(b['nn']['median_ms_converged'], 0)} \\\\"
    )

    table = (
        "\\begin{table}[ht]\n"
        "\\centering\n"
        "\\small\n"
        "\\setlength{\\tabcolsep}{3pt}\n"
        "\\caption{Скорость обращения по фазовым доменам на тестовой выборке\n"
        "($n=2048$). Время~--- медиана по сошедшимся точкам домена;\n"
        "$f_{\\mathrm{div}}^1$~--- доля расхождений с первой попытки по всем\n"
        "точкам домена}\n"
        "\\label{tab:domain-timing}\n"
        "\\begin{tabular}{@{}lccccccc@{}}\n"
        "\\toprule\n"
        "& & \\multicolumn{3}{c}{Standalone Newton} & \\multicolumn{3}{c}{Neural-Newton} \\\\\n"
        "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}\n"
        "Домен & $n$ & $f_{\\mathrm{div}}^1$, \\% & Итераций & Медиана, мс & "
        "$f_{\\mathrm{div}}^1$, \\% & Итераций & Медиана, мс \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\par\\smallskip\n"
        "\\parbox{\\textwidth}{\\footnotesize Число итераций~--- среднее по сошедшимся\n"
        "точкам. Медиана времени вычислена только по сошедшимся точкам домена\n"
        "(невязка $10^{-10}$ достигнута); точки с исчерпанным лимитом 800\n"
        "флеш-вызовов или недостигнутой невязкой в неё не входят.}\n"
        "\\end{table}\n"
    )
    with open(os.path.join(ROOT, "runs", "domain_timing_table.tex"), "w", encoding="utf-8") as fh:
        fh.write(table)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
