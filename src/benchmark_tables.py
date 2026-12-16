# -*- coding: utf-8 -*-
"""LaTeX table builder for the benchmark report (no str.format on templates)."""

from __future__ import annotations

import math
from typing import Any


def _fmt(value: Any, spec: str, missing: str = "---") -> str:
    if value is None:
        return missing
    try:
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            return missing
    except (TypeError, ValueError):
        pass
    return format(value, spec)


def _sci_tex(value: float, digits: int = 1) -> str:
    """LaTeX body ``m\\cdot10^{e}`` to be used inside math mode."""
    if value >= 1.0:
        return _fmt(value, ".0f")
    exponent = int(math.floor(math.log10(value)))
    mantissa = value / (10.0 ** exponent)
    return rf"{mantissa:.{digits}f}\cdot10^{{{exponent}}}"


def build_tables(results: dict[str, Any]) -> dict[str, str]:
    ablation = results["ablation"]
    newton = results["newton"]
    timing = results["timing"]
    memory = results["memory"]
    n = results["test_set"]["n"]
    methods = (("pinn", "PINN-CNNN"), ("baseline", "Baseline CNNN"))

    abl: list[str] = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Абляционный эксперимент: влияние физического штрафа на "
        r"равенство фугитивностей (тестовая выборка, $n=" + str(n) + r"$)}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Метод & Точность & MAE $P$, & MAE $T$, & MAE $\beta$ & "
        r"$\max_i|\ln f_i^L-\ln f_i^V|$ & $f_{\mathrm{div}}^1$, \% \\",
        r" & доменов, \% & бар & К & & (медиана) & \\",
        r"\midrule",
    ]
    for key, label in methods:
        e = ablation[key]
        cells = [
            label,
            _fmt(e["regression"]["domain_accuracy_percent"], ".2f"),
            _fmt(e["regression"]["overall"]["mae_P_bar"], ".3f"),
            _fmt(e["regression"]["overall"]["mae_T_K"], ".3f"),
            _fmt(e["regression"]["overall"]["mae_beta"], ".4f"),
            _fmt(e["fugacity"]["residual"].get("median"), ".3f"),
            _fmt(e["newton_first"]["f_div_1_percent"], ".2f"),
        ]
        abl.append(" & ".join(cells) + r" \\")
    near_n = ablation["pinn"]["regression"]["near_boundary"]["n"]
    abl.append(r"\midrule")
    abl.append(
        r"\multicolumn{7}{l}{Вблизи границы фазового перехода "
        r"($0<\beta<0.15$ или $0.85<\beta<1$, $n=" + str(near_n) + r"$)} \\"
    )
    for key, label in methods:
        near = ablation[key]["regression"]["near_boundary"]
        fug = ablation[key]["fugacity_near_boundary"]
        cells = [
            r"\quad " + label,
            _fmt(near.get("domain_accuracy_percent"), ".2f"),
            _fmt(near.get("mae_P_bar"), ".3f"),
            _fmt(near.get("mae_T_K"), ".3f"),
            _fmt(near.get("mae_beta"), ".4f"),
            _fmt(fug.get("median"), ".3f"),
            "---",
        ]
        abl.append(" & ".join(cells) + r" \\")
    abl += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    sn = newton.get("standalone_newton")
    nn = newton["neural_newton"]
    forward_ms = newton["forward"]["seconds"] * 1.0e3
    nw: list[str] = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Классический метод Ньютона (холодный старт, как в табл.~2 "
        r"из~[1]) и \mbox{Neural-Newton} (PINN-CNNN) на одной тестовой выборке "
        r"($n=" + str(n) + r"$, допуск $10^{-10}$)}",
        r"\label{tab:newton}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Метод & $f_{\mathrm{div}}^1$, \% & $f_{\mathrm{div}}^2$, \% & "
        r"Итераций & Время, мс & Время, мс & RTF \\",
        r" & & & & (медиана) & (среднее) & \\",
        r"\midrule",
    ]
    nw.append(
        " & ".join(
            [
                r"Standalone Newton",
                _fmt(sn["f_div_1_percent"], ".1f") if sn else "---",
                _fmt(sn["f_div_2_percent"], ".1f") if sn else "---",
                _fmt(sn["mean_iterations_converged"], ".2f") if sn else "---",
                _fmt(sn["median_elapsed_ms"], ".0f") if sn else "---",
                _fmt(sn["mean_elapsed_ms"], ".0f") if sn else "---",
                _fmt(timing["sn_rtf"], ".0f") if sn else "---",
            ]
        )
        + r" \\"
    )
    nw.append(
        " & ".join(
            [
                r"Neural-Newton",
                _fmt(nn["f_div_1_percent"], ".1f"),
                _fmt(nn["f_div_2_percent"], ".1f"),
                _fmt(nn["mean_iterations_converged"], ".2f"),
                _fmt(nn["median_elapsed_ms"], ".0f"),
                _fmt(nn["mean_elapsed_ms"], ".0f"),
                _fmt(timing["nn_hybrid_rtf"], ".0f"),
            ]
        )
        + r" \\"
    )
    note = (
        r"Одна прямая задача (флеш): "
        + _fmt(forward_ms, ".1f")
        + r"~мс (медиана). RTF~--- отношение среднего времени обращения к "
        r"медиане времени одного прямого расчёта. Время только сети на одну "
        r"точку: "
        + _fmt(timing["nn_single_rtf"] * forward_ms, ".2f")
        + r"~мс (RTF$_{\mathrm{single}}="
        + _sci_tex(timing["nn_single_rtf"])
        + r"$); в батче $N="
        + str(timing["batch_size"])
        + r"$: RTF$_{\mathrm{batch}}="
        + _sci_tex(timing["nn_batch_rtf"])
        + r"$. Время обращения усреднено по сошедшимся точкам."
    )
    nw += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\parbox{\textwidth}{\footnotesize " + note + "}",
        r"\end{table}",
    ]

    lookup = memory["lookup"]
    net_kib = memory["network"]["float32_kib"]
    mem: list[str] = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Память, занимаемая весами сети, в сравнении с плотной "
        r"таблицей термодинамических свойств}",
        r"\label{tab:memory}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Хранилище & Элементов & float32, КиБ & float32, МиБ & Выигрыш \\",
        r"\midrule",
    ]
    mem.append(
        " & ".join(
            [
                "PINN-CNNN",
                format(int(memory["network"]["n_parameters"]), ","),
                _fmt(net_kib, ".1f"),
                _fmt(net_kib / 1024.0, ".3f"),
                r"$1$",
            ]
        )
        + r" \\"
    )
    mem.append(
        " & ".join(
            [
                r"Таблица $(\log P,\,T,\,z)$, $N=" + str(lookup["resolution"]) + "$",
                format(int(lookup["entries"]), ","),
                _fmt(lookup["float32_kib"], ".0f"),
                _fmt(lookup["float32_mib"], ".1f"),
                r"$" + _fmt(lookup["float32_kib"] / net_kib, ",.0f") + r"\times$",
            ]
        )
        + r" \\"
    )
    mem += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    return {
        "ablation": "\n".join(abl),
        "newton": "\n".join(nw),
        "memory": "\n".join(mem),
        "all": "\n\n".join(["\n".join(abl), "\n".join(nw), "\n".join(mem)]),
    }
