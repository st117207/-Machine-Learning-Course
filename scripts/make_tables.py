"""Stage C: build every chapter-3 table from the canonical JSON results.

This is the *single* generator of the ``.tex`` tables consumed by the thesis
(``thesis/sections/experiments.tex``).  It reads only the canonical machine
results written by the experiments -- never hand-edited numbers -- and rewrites
all of them into ``runs/``:

=========================================  ==========================
``runs/protocols_table.tex``               tab:protocols
``runs/ablation_table.tex``                tab:ablation
``runs/lambda_ablation_table.tex``         tab:lambda-ablation
``runs/step3_tables.tex``                  tab:accounting
``runs/domain_timing_table.tex``           tab:domain-timing
``runs/newton_table.tex``                  tab:newton
``runs/post_newton_table.tex``             tab:post-newton-error
``runs/memory_table.tex``                  tab:memory
``runs/multiseed_table.tex``               tab:multiseed
``runs/baseline_table.tex``                tab:baseline-knn
``runs/diagnostics_tables.tex``            tab:confusion ... tab:noise
=========================================  ==========================

Canonical inputs (``runs/``): ``benchmark_results.json``,
``step3_checks.json``, ``diagnostics.json``, ``domain_timing.json``,
``lambda_ablation.json``, ``multiseed_summary.json``,
``baseline_comparison.json``, ``post_newton_error.json``, ``config.json``.

Consistency asserts run before anything is written and abort on any
disagreement, so the thesis can never quote two different values for the same
quantity:

* the 2048-point accounting sums to ``n`` in every source;
* ``f_div^1`` / ``f_div^2`` from ``benchmark_results.json`` equal the same
  ratios from ``step3_checks.json`` and ``domain_timing.json``;
* the flash-limit stop is the deterministic criterion and the emergency fuse
  never fires;
* the lookup table is ``2*64**3*4 = 2 097 152`` bytes = 2048 KiB;
* the kappa statistic uses the same converged set (2026 in the start point,
  2040 on exact states).

Usage::

    python scripts/make_tables.py            # regenerate + assert
    python scripts/make_tables.py --check    # assert only, do not write
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(PROJECT_ROOT, "runs")
for _p in (PROJECT_ROOT, os.path.join(PROJECT_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _load(name: str) -> dict:
    with open(os.path.join(RUNS, name), encoding="utf-8") as fh:
        return json.load(fh)


def _opt(name: str) -> dict | None:
    path = os.path.join(RUNS, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _fmt(value, spec: str = ".2f", missing: str = "---") -> str:
    if value is None:
        return missing
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(v):
        return missing
    return format(v, spec)


def _comma(value: float, spec: str = ".2f") -> str:
    """Plain decimal point for numbers inside LaTeX math mode.

    Historically this helper emitted a Russian decimal comma, which in math
    mode adds an unwanted thin space after the comma.  The thesis uses a
    decimal point everywhere, so the helper now returns ``_fmt`` unchanged
    (kept under its old name so call sites stay readable).
    """
    return _fmt(value, spec)


def _int(value: int) -> str:
    return f"{int(value):,}".replace(",", "\\,")


def _sci(value: float, digits: int = 1) -> str:
    """``m\\cdot10^{e}`` body for math mode; plain number if >= 1."""
    if value is None or not math.isfinite(float(value)):
        return "---"
    value = float(value)
    if value == 0.0:
        return "0"
    if value >= 1.0:
        return _fmt(value, ".0f")
    exponent = int(math.floor(math.log10(abs(value))))
    mantissa = value / (10.0 ** exponent)
    return rf"{mantissa:.{digits}f}\cdot10^{{{exponent}}}"


def _tex_num(value: float, spec: str = ".2f") -> str:
    """Plain number with scientific notation converted to ``\\cdot10^{}``."""
    text = _fmt(value, spec)
    if "e" in text:
        mantissa, exponent = text.split("e")
        return rf"{mantissa}\cdot10^{{{int(exponent)}}}"
    return text


# ---------------------------------------------------------------------------
# Consistency asserts
# ---------------------------------------------------------------------------


def run_asserts(bench: dict, step3: dict, diag: dict, timing: dict,
                multiseed: dict | None, baseline: dict | None) -> None:
    n = bench["test_set"]["n"]
    assert n == step3["n"] == 2048, f"test-set size mismatch: {n}/{step3['n']}"
    assert diag["n"] == n, f"diagnostics n={diag['n']} != {n}"

    # 1. Accounting: converged + failed = n in every source.
    b = step3["baseline"]
    assert b["converged_final"] + b["failed"] == n, "step3 accounting does not sum"
    dom = step3["by_domain"]
    assert sum(dom[d]["n"] for d in ("liquid", "vapour", "two_phase")) == n
    for d in ("liquid", "vapour", "two_phase"):
        assert dom[d]["converged"] + dom[d]["failed"] == dom[d]["n"], d

    # 2. f_div consistency across benchmark / step3 / domain_timing.
    nn = bench["newton"]["neural_newton"]
    f1_bench = nn["f_div_1_percent"]
    f2_bench = nn["f_div_2_percent"]
    f1_step3 = 100.0 * (1.0 - b["converged_first"] / n)
    f2_step3 = 100.0 * (1.0 - b["converged_final"] / n)
    assert abs(f1_bench - f1_step3) < 1e-6, (
        f"f_div1 benchmark {f1_bench} != step3 {f1_step3}")
    assert abs(f2_bench - f2_step3) < 1e-6, (
        f"f_div2 benchmark {f2_bench} != step3 {f2_step3}")
    allb = timing["all"]["nn"]
    assert abs(allb["f_div_1_percent"] - f1_bench) < 1e-6, "domain_timing f_div1 mismatch"
    assert abs(allb["f_div_2_percent"] - f2_bench) < 1e-6, "domain_timing f_div2 mismatch"

    # 3. Deterministic stop: emergency fuse never fires.
    for key in ("standalone_newton", "neural_newton"):
        block = bench["newton"][key]
        assert int(block.get("emergency_hits", 0)) == 0, f"{key}: emergency fuse fired"
        assert "flash_limit_percent" in block, f"{key}: missing deterministic stop stat"

    # 4. Memory: two float32 fields over 64^3 nodes.
    lookup = bench["memory"]["lookup"]
    expected = 2 * 64 ** 3 * 4
    assert int(lookup["float32_bytes"]) == expected, (
        f"lookup bytes {lookup['float32_bytes']} != {expected}")
    assert abs(lookup["float32_kib"] - 2048.0) < 1e-9, "lookup KiB != 2048"

    # 5. kappa denominators: 2026 start-point, 2040 exact states.
    cond = diag["conditioning"]
    assert int(cond["n_ok"]) == 2040, f"exact-state kappa n={cond['n_ok']} != 2040"
    assert int(cond["n_ok_guess"]) == 2026, (
        f"start-point kappa n={cond['n_ok_guess']} != 2026")

    # 6. Multiseed MAE beta ordering: two-phase > overall (sanity of labels).
    if multiseed is not None:
        agg = multiseed["aggregate"]
        overall = agg["MAE $\\beta$ (все точки)"]["mean"]
        two = agg["MAE $\\beta$ (двухфазные)"]["mean"]
        assert two > overall > 0, "multiseed MAE beta ordering unexpected"

    print(
        f"[make_tables] asserts OK: n={n}, "
        f"f_div1={f1_bench:.2f}%, f_div2={f2_bench:.2f}%, "
        f"converged={b['converged_final']}, lookup=2048 KiB, kappa 2026/2040"
    )


# ---------------------------------------------------------------------------
# Table builders
# ---------------------------------------------------------------------------


def _write(name: str, text: str) -> None:
    with open(os.path.join(RUNS, name), "w", encoding="utf-8") as fh:
        fh.write(text)


def build_protocols(bench: dict, multiseed: dict | None, baseline: dict | None) -> str:
    newton = bench["newton"]
    nn = newton["neural_newton"]
    cfg = _opt("config.json") or {}
    n_train = cfg.get("n_train", 32768)
    epochs = cfg.get("epochs", 150)
    regen = cfg.get("regen_every", 10)
    lam = cfg.get("lambda_pinn", 1.0e-3)
    lam_txt = r"10^{-3}" if abs(float(lam) - 1.0e-3) < 1e-12 else f"{lam:g}"
    rows = [
        f"Основной & 0 & {epochs} & {_int(n_train)} & каждые {regen} эпох & "
        rf"${lam_txt}$ & 2048; 30 ит., 800 фл. \\",
        f"Абляция & 0 & {epochs} & {_int(n_train)} & каждые {regen} эпох & "
        rf"$0,\ldots,10^{{-2}}$ & те же 2048; 30 ит., 800 фл. \\",
    ]
    if multiseed is not None:
        seeds = ",".join(str(s) for s in multiseed["seeds"])
        proto = multiseed["protocol"]
        rows.append(
            f"Мультисид & {seeds} & {proto['epochs']} & {_int(proto['n_train'])} & "
            rf"нет & ${lam_txt}$ & 2048; 256 для Ньютона \\"
        )
    if baseline is not None:
        rows.append(
            rf"kNN / старт & $0$ / $1$ & осн. & {_int(n_train)} & осн. & "
            rf"${lam_txt}$ & 2048; 256 \\"
        )
    body = "\n".join(rows)
    note = (
        r"Для всех рядов основной тестовый набор содержит 2048 независимых точек. "
        r"Допуск для ньютоновского решателя $10^{-10}$; лимит 30 итераций и "
        r"800 флеш-вызовов на точку применяются в сериях сравнения и уточнения. "
        r"В последней строке «kNN / старт»~--- это три старта одного решателя "
        r"(холодный, kNN-интерполяция и основной чекпоинт); запись «$0$ / $1$» "
        r"означает seed~$0$ для обучения сети и seed~$1$ для генерации опорной "
        rf"выборки kNN; «осн.»~--- те же ${epochs}$ эпох, регенерация каждые "
        rf"${regen}$ эпох и $\lambda_{{\mathrm{{pinn}}}}={lam_txt}$, что и в строке "
        rf"«Основной». kNN обучается без градиентов на отдельной опорной выборке "
        rf"из ${_int(n_train)}$ состояний."
    )
    return "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Протоколы запусков, результаты которых приведены в главе 3}",
        r"\label{tab:protocols}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Серия & seed & Эпохи & $n_{\mathrm{train}}$ & Регенерация & "
        r"$\lambda_{\mathrm{pinn}}$ & Тест / решатель \\",
        r"\midrule",
        body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\parbox{\textwidth}{\footnotesize " + note + r"}",
        r"\end{table}",
        "",
    ])


def build_ablation(bench: dict) -> str:
    abl = bench["ablation"]
    n = bench["test_set"]["n"]
    near_n = abl["pinn"]["regression"]["near_boundary"]["n"]

    def row(label: str, key: str, indent: bool = False) -> str:
        e = abl[key]
        reg = e["regression"]
        overall = reg["overall"]
        near = reg["near_boundary"]
        if not indent:
            cells = [
                label,
                _fmt(reg["domain_accuracy_percent"], ".2f"),
                _fmt(overall["mae_P_bar"], ".3f"),
                _fmt(overall["mae_T_K"], ".3f"),
                _fmt(overall["mae_beta"], ".4f"),
                _fmt(e["fugacity"]["residual"].get("median"), ".3f"),
                _fmt(e["newton_first"]["f_div_1_percent"], ".2f"),
            ]
        else:
            cells = [
                r"\quad " + label,
                _fmt(near.get("domain_accuracy_percent"), ".2f"),
                _fmt(near.get("mae_P_bar"), ".3f"),
                _fmt(near.get("mae_T_K"), ".3f"),
                _fmt(near.get("mae_beta"), ".4f"),
                _fmt(e["fugacity_near_boundary"].get("median"), ".3f"),
                "---",
            ]
        return " & ".join(cells) + r" \\"

    return "\n".join([
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Сравнение основного чекпоинта PINN-Neural-Newton (seed~0) и "
        r"контрольной сети без штрафа на независимой тестовой выборке "
        rf"($n={n}$). Штраф оценивается при teacher forcing по истинным составам "
        r"фаз из меток}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Метод & Точность & MAE $P$, & MAE $T$, & MAE $\beta$ & "
        r"$\max_i|\ln f_i^L-\ln f_i^V|$ & $f_{\mathrm{div}}^1$, \% \\",
        r" & доменов, \% & бар & К & & (медиана) & \\",
        r"\midrule",
        row("PINN-Neural-Newton", "pinn"),
        row("Baseline PINN-Neural-Newton", "baseline"),
        r"\midrule",
        r"\multicolumn{7}{l}{Вблизи границы фазового перехода "
        rf"($0<\beta<0.15$ или $0.85<\beta<1$, $n={near_n}$)}} \\",
        row("PINN-Neural-Newton", "pinn", indent=True),
        row("Baseline PINN-Neural-Newton", "baseline", indent=True),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])


def build_lambda_ablation(lam: dict) -> str:
    order = sorted(lam["runs"], key=lambda r: float(r["lambda_pinn"]))
    rows = []
    for r in order:
        value = float(r["lambda_pinn"])
        label = "0" if value == 0.0 else _tex_num(value, ".0e") if value < 1e-2 else _tex_num(value, ".0e")
        # Present lambdas as 0, 10^-4, 10^-3, 10^-2.
        if value == 0.0:
            label = "0"
        else:
            exponent = int(round(math.log10(value)))
            label = rf"$10^{{{exponent}}}$"
        reg = r["regression"]
        overall = reg["overall"]
        two = reg["two_phase"]
        near = reg["near_boundary"]
        fug = r["fugacity"]["two_phase"]
        nw = r["newton"]
        rows.append(" & ".join([
            label,
            _fmt(reg["domain_accuracy_percent"], ".2f"),
            _fmt(overall["mae_P_bar"], ".2f"),
            _fmt(overall["mae_T_K"], ".2f"),
            _fmt(two["mae_P_bar"], ".2f"),
            _fmt(two["mae_beta"], ".3f"),
            _fmt(near["mae_P_bar"], ".2f"),
            _fmt(near["mae_beta"], ".3f"),
            _fmt(fug.get("median"), ".3f"),
            _fmt(fug.get("p90"), ".2f"),
            _fmt(nw["f_div_1_percent"], ".2f"),
        ]) + r" \\")
    return "\n".join([
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{0pt}",
        r"\caption{Контролируемая абляция веса физического штрафа "
        r"$\lambda_{\mathrm{pinn}}$ на тестовой выборке ($n=2048$; seed~0, 150 эпох, "
        r"регенерация каждые 10 эпох, одинаковый разогрев; меняется только "
        r"$\lambda_{\mathrm{pinn}}$). Медиана и p90~--- невязка "
        r"$\max_i|\ln f_i^L-\ln f_i^V|$ на предсказаниях до Ньютона при teacher "
        r"forcing; $f_{\mathrm{div}}^1$~--- доля расхождений Neural-Newton с "
        r"первой попытки}",
        r"\label{tab:lambda-ablation}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ccccccccccc@{}}",
        r"\toprule",
        r"& \multicolumn{3}{c}{Вся выборка} & \multicolumn{2}{c}{Двухфазные точки} "
        r"& \multicolumn{2}{c}{У границы} & \multicolumn{2}{c}{Невязка фугитивностей} "
        r"& Ньютон \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8} "
        r"\cmidrule(lr){9-10} \cmidrule(lr){11-11}",
        r"$\lambda_{\mathrm{pinn}}$ & Точн., \% & MAE $P$, бар & MAE $T$, К & "
        r"MAE $P$, бар & MAE $\beta$ & MAE $P$, бар & MAE $\beta$ & Медиана & p90 "
        r"& $f_{\mathrm{div}}^1$, \% \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\par\smallskip",
        r"\parbox{\linewidth}{\footnotesize У границы~--- двухфазные точки с "
        r"$0<\beta<0.15$ или $0.85<\beta<1$. Невязка фугитивностей (все двухфазные "
        r"точки) и $f_{\mathrm{div}}^1$ (вся выборка) посчитаны до запуска Ньютона.}",
        r"\end{table}",
        "",
    ])


def build_newton(bench: dict) -> str:
    newton = bench["newton"]
    sn = newton["standalone_newton"]
    nn = newton["neural_newton"]
    timing = bench["timing"]
    forward_ms = newton["forward"]["seconds"] * 1.0e3

    def row(label: str, block: dict, rtf: float) -> str:
        return " & ".join([
            label,
            _fmt(block["f_div_1_percent"], ".1f"),
            _fmt(block["f_div_2_percent"], ".1f"),
            _fmt(block["mean_iterations_converged"], ".2f"),
            _fmt(block["median_elapsed_ms"], ".0f"),
            _fmt(block["mean_elapsed_ms"], ".0f"),
            _fmt(rtf, ".0f"),
        ]) + r" \\"

    note = (
        rf"Проценты расхождений ($f_{{\mathrm{{div}}}}^1$ и "
        rf"$f_{{\mathrm{{div}}}}^2$) рассчитаны от всех $2048$ тестовых точек; "
        rf"Standalone Newton: ${sn['converged_first']}$ с первой попытки и "
        rf"${sn['converged_final']}$ после повторов, Neural-Newton: "
        rf"${nn['converged_first']}$ и ${nn['converged_final']}$ "
        rf"(таблица~\ref{{tab:accounting}}). Одна прямая задача (флеш): "
        rf"{_comma(forward_ms, '.1f')}~мс (медиана). RTF~--- отношение среднего "
        r"времени обращения к медиане времени одного прямого расчёта. Время только "
        r"сети на одну точку: "
        rf"{_comma(timing['nn_single_rtf'] * forward_ms, '.2f')}~мс "
        rf"(RTF$_{{\mathrm{{single}}}}={_sci(timing['nn_single_rtf'])}$); в батче "
        rf"$N={timing['batch_size']}$: "
        rf"RTF$_{{\mathrm{{batch}}}}={_sci(timing['nn_batch_rtf'])}$. Время и число "
        r"итераций усреднены только по сошедшимся точкам; итоговые погрешности "
        r"после Ньютона также относятся к сошедшимся точкам."
    )
    return "\n".join([
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Классический метод Ньютона (холодный старт) и "
        r"\mbox{Neural-Newton} с основным чекпоинтом PINN-Neural-Newton (seed~0) "
        r"на одной тестовой выборке ($n=2048$, допуск $10^{-10}$, лимит 30 "
        r"итераций и 800 флеш-вызовов)}",
        r"\label{tab:newton}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Метод & Расходится, & Расходится, & Итераций & Время, мс & Время, мс & RTF \\",
        r" & \% (1-я поп.) & \% (итог) & & (медиана) & (среднее) & \\",
        r"\midrule",
        row("Standalone Newton", sn, timing["sn_rtf"]),
        row("Neural-Newton", nn, timing["nn_hybrid_rtf"]),
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\parbox{\textwidth}{\footnotesize " + note + r"}",
        r"\end{table}",
        "",
    ])


def build_post_newton(step3: dict) -> str:
    pn = step3["post_newton"]
    b = step3["baseline"]
    rp = pn["rel_P_percent"]
    rt = pn["rel_T_percent"]
    # mean is not stored in step3 post_newton; use p95/max/median.
    def cell(block: dict, key: str) -> str:
        return rf"${_tex_num(block.get(key), '.1e')}$" if key != "n" else ""

    rows = [
        " & ".join([
            r"$\delta P$, \%",
            rf"${_tex_num(rp['median'], '.1e')}$",
            rf"${_tex_num(rp['p95'], '.1e')}$",
            rf"${_tex_num(rp['max'], '.1e')}$",
        ]) + r" \\",
        " & ".join([
            r"$\delta T$, \%",
            rf"${_tex_num(rt['median'], '.1e')}$",
            rf"${_tex_num(rt['p95'], '.1e')}$",
            rf"${_tex_num(rt['max'], '.1e')}$",
        ]) + r" \\",
    ]
    return "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Относительная погрешность восстановления $P$ и $T$ после "
        r"уточнения Ньютоном для основного запуска seed~0 (полная тестовая "
        r"выборка, 2048 точек; допуск $10^{-10}$ по невязке $(\rho,e)$). Значения "
        rf"посчитаны на {b['converged_final']} сошедшейся точке "
        rf"({_comma(b['converged_final_percent'])}~\%)}}",
        r"\label{tab:post-newton-error}",
        r"\small",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Величина & Медиана & 95-й перцентиль & Максимум \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\parbox{\textwidth}{\footnotesize $\delta P=|P_{\mathrm{out}}-P|/P$, "
        r"$\delta T=|T_{\mathrm{out}}-T|/T$ на точках, где Ньютон сошёлся (все "
        r"сошедшиеся точки дают невязку $(\rho,e)$ ниже $10^{-10}$). "
        rf"Несошедшиеся ${b['failed']}$ точек в статистику не входят.}}",
        r"\end{table}",
        "",
    ])


def build_memory(bench: dict) -> str:
    mem = bench["memory"]
    lookup = mem["lookup"]
    net = mem["network"]
    kib = int(lookup["float32_kib"])
    nbytes = int(lookup["float32_bytes"])
    entries = int(lookup["entries"])
    res = int(lookup["resolution"])
    values = 2 * entries
    net_kib = net["float32_kib"]
    ratio = kib / net_kib
    return "\n".join([
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Объёмы двух хранимых объектов в float32, задающих одно "
        r"отображение $(P,T,z_1)\mapsto(\rho,e)$: веса сети и значения $(\rho,e)$ "
        rf"в узлах регулярной сетки ${res}\times{res}\times{res}$. Прямое "
        r"сопоставление «во сколько раз меньше» некорректно: объекты разной "
        r"природы (параметры гладкого отображения и значения в узлах); отношение "
        rf"объёмов ${kib}/{_comma(net_kib, '.1f')}\approx{_comma(ratio, '.1f')}$}}",
        r"\label{tab:memory}",
        r"\begin{tabular}{@{}l c c c@{}}",
        r"\toprule",
        r"Представление & Хранимых чисел & Байт & КиБ \\",
        r"\midrule",
        rf"Веса PINN-Neural-Newton & {_int(net['n_parameters'])} & "
        rf"{_int(net['float32_bytes'])} & {_comma(net_kib, '.1f')} \\",
        rf"Таблица: $(\rho,e)$ в ${res}^3$ узлах & {_int(values)} & "
        rf"{_int(nbytes)} & {_int(kib)} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\parbox{\textwidth}{\footnotesize Объём~--- $4$ байта на значение в "
        rf"float32. У сети хранятся только параметры: ${_int(net['n_parameters'])}"
        rf"\cdot4 = {_int(net['float32_bytes'])}$~байт "
        rf"$\approx{_comma(net_kib, '.1f')}$~КиБ. У таблицы хранятся "
        rf"${res}^3 = {_int(entries)}$ узла, и в каждом узле~--- значения "
        rf"$(\rho,e)$: $2\cdot{_int(entries)} = {_int(values)}$ значений "
        rf"(${_int(values)}\cdot4 = {_int(nbytes)}$~байт $= {_int(kib)}$~КиБ "
        rf"$= 2$~МиБ). Координаты узлов $(\log P,T,z_1)$ на регулярной сетке не "
        r"хранятся, а восстанавливаются из шага. Для обращения "
        r"$(\rho,e)\to(P,T)$ таблице нужен отдельный итерационный шаг (поиск узла "
        r"и интерполяция), поэтому она~--- вспомогательное хранилище, а не готовый "
        r"решатель, и сравнение объёмов не является сравнением качества или "
        r"стоимости обращения.}",
        r"\end{table}",
        "",
    ])


def build_baseline(baseline: dict) -> str:
    methods = baseline["methods"]
    cold = methods["cold"]
    knn = methods["knn"]
    pinn = methods["pinn"]

    def pn_med(m: dict, key: str) -> str:
        pn = m["newton"].get("post_newton") or {}
        block = pn.get(key) or {}
        val = block.get("median")
        return rf"${_tex_num(val, '.2e')}$" if val is not None else "---"

    def row(name: str, m: dict, with_raw: bool) -> str:
        raw = m.get("raw") if with_raw else None
        nw = m["newton"]
        if raw:
            acc = _fmt(raw.get("domain_accuracy_percent"), ".1f")
            mp = _fmt(raw.get("mae_P_bar"), ".2f")
            mt = _fmt(raw.get("mae_T_K"), ".2f")
            mb = _fmt(raw.get("mae_beta"), ".4f")
        else:
            acc = mp = mt = mb = "---"
        return " & ".join([
            name, acc, mp, mt, mb,
            _fmt(nw["f_div_1_percent"], ".1f"),
            _fmt(nw["f_div_2_percent"], ".1f"),
            _fmt(nw["mean_iterations_converged"], ".2f"),
            pn_med(m, "rel_P_percent"),
            pn_med(m, "rel_T_percent"),
        ]) + r" \\"

    return "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Сравнение начальных приближений при одном и том же решателе "
        r"Ньютона. kNN~--- обратно-взвешенная интерполяция по $k="
        rf"{baseline['reference'].get('k', 8)}$ соседям из фиксированной опорной "
        rf"выборки {_int(baseline['reference']['n'])} состояний; доля расхождений и "
        rf"погрешности после Ньютона посчитаны на той же подвыборке "
        rf"{baseline['subset']['n']} точек.}}",
        r"\label{tab:baseline-knn}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l cccccccccc@{}}",
        r"\toprule",
        r"Начальное & Точность & MAE $P$, & MAE $T$, & MAE $\beta$ & "
        r"$f_{\mathrm{div}}^1$, & $f_{\mathrm{div}}^2$, & Итер. & $\delta P$, \% & "
        r"$\delta T$, \% \\",
        r"приближение & \%, & бар & К & & \% & \% & & (медиана) & (медиана) \\",
        r"\midrule",
        row("Холодный старт", cold, with_raw=False),
        row("kNN-интерполяция", knn, with_raw=True),
        row("PINN (обученная сеть)", pinn, with_raw=True),
        r"\bottomrule",
        r"\end{tabular*}",
        r"\par\smallskip",
        r"\parbox{\textwidth}{\footnotesize У всех трёх столбцов одинаковый "
        r"решатель Ньютона (тот же, что и в таблице~\ref{tab:newton}), допуск "
        r"$10^{-10}$ по невязке $(\rho,e)$, лимит 30 итераций и 800 флеш-вызовов на "
        r"точку; различается только начальное приближение. Точность и MAE "
        r"относятся к самому начальному приближению (у холодного старта оно "
        r"фиксировано, поэтому ошибки не приводятся). $\delta P$, $\delta T$~--- "
        r"относительная погрешность восстановленных после Ньютона $P$ и $T$ на "
        r"сошедшихся точках.}",
        r"\end{table}",
        "",
    ])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _decimal_point(path: str) -> str:
    """Return the file text with a digit-comma-digit turned into a point."""
    import re

    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    return re.sub(r"(?<=[0-9]),(?=[0-9])", ".", text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="run the consistency asserts only; do not write")
    args = parser.parse_args(argv)

    bench = _load("benchmark_results.json")
    # domain_timing_table.tex and domain_timing.json are derived from the same
    # benchmark_results.json; regenerate them here so there is one entry point.
    sys.path.insert(0, RUNS)
    import domain_timing  # noqa: E402
    domain_timing.main()
    step3 = _load("step3_checks.json")
    diag = _load("diagnostics.json")
    timing = _load("domain_timing.json")
    multiseed = _opt("multiseed_summary.json")
    baseline = _opt("baseline_comparison.json")
    lam = _opt("lambda_ablation.json")

    run_asserts(bench, step3, diag, timing, multiseed, baseline)
    if args.check:
        print("[make_tables] --check: asserts passed, nothing written")
        return 0

    # Delegate to the existing, already-tested generators where they accept
    # the canonical JSON verbatim (keeps one source of truth per table).
    from multiseed import latex_table as multiseed_table
    from step2_diagnostics import latex_tables as diagnostics_tables
    from step3_checks import latex_fragments as step3_tables

    _write("protocols_table.tex", build_protocols(bench, multiseed, baseline))
    _write("ablation_table.tex", build_ablation(bench))
    if lam is not None:
        _write("lambda_ablation_table.tex", build_lambda_ablation(lam))
    _write("step3_tables.tex", step3_tables(step3))
    # domain_timing_table.tex is produced by runs/domain_timing.py from the
    # same benchmark_results.json; regenerate it here to keep one entry point.
    _write("newton_table.tex", build_newton(bench))
    _write("post_newton_table.tex", build_post_newton(step3))
    _write("memory_table.tex", build_memory(bench))
    if multiseed is not None:
        _write("multiseed_table.tex", multiseed_table(multiseed))
    if baseline is not None:
        _write("baseline_table.tex", build_baseline(baseline))
    _write("diagnostics_tables.tex", diagnostics_tables(diag))

    # Item 7 of basket A: the thesis uses a decimal point everywhere.  The
    # two delegated generators (runs/domain_timing.py, runs/step3_checks.py,
    # both outside the editable area) still emit decimal commas; normalise
    # their fragments here so a regeneration cannot reintroduce the comma.
    # Only the decimal separator is touched.
    for name in ("step3_tables.tex", "domain_timing_table.tex"):
        _write(name, _decimal_point(os.path.join(RUNS, name)))

    print("[make_tables] wrote 11 tables to runs/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
