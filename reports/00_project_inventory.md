# 00 — Инвентаризация проекта

**Проект:** «Обращение уравнения состояния бинарной смеси CH₄ + n-C₇H₁₆ методом PINN-Neural-Newton»
**Этап:** 0 — аудит и безопасная очистка (код не изменялся).
**Дата:** 11.12.2026.

> Этот отчёт — карта проекта. Детальные дефекты по каждому модулю находятся в
> отчётах `01`–`05`; план исправлений — в `07_repair_plan.md`.

---

## 1. Структура проекта (дерево верхнего уровня)

```
Курсовая/
├── src/            # Python-исходники (ядро + обучение + эксперименты)
├── scripts/        # Stage A–C: детерминированная переоценка (eval/timing/diagnostics)
├── runs/           # артефакты экспериментов: чекпоинты абляций, JSON-сводки, .tex-таблицы, логи, скрипты
├── results/        # детерминизм, калибровка бюджета, диагностика fuse
├── models/         # основные чекпоинты: best.pt, last.pt, baseline_no_pinn.pt, baseline/
├── data/           # .npz выборки (smoke, test_2048, heldout)
├── configs/        # eval.yaml, tables.yaml
├── thesis/         # LaTeX-исходники курсовой + собранный PDF + рисунки
├── docs/           # статья Iben et al. (PDF) + извлечённый текст
├── reports/        # отчёты аудита (этот каталог)
├── texput.log      # УДАЛЁН (временный файл TeX)
└── .gitignore
```

---

## 2. Исходные Python-модули (`src/`)

| Файл | Роль | Назначение | Основные зависимости |
|---|---|---|---|
| `eos_pr.py` (1837 стр.) | **ядро** | PR EOS: параметры компонентов, правило смешения, корни Z, фугитивности, внутренняя энергия, плотность, TPD-устойчивость, PT-flash, двухфазный flash, якобианы, Standalone Newton (3 формулировки) | numpy, scipy (brentq, root) |
| `dataset.py` (692) | **ядро** | Генератор выборок `(P,T,z)→(ρ,e,z₁,domain,β,x1,y1)`, нормировка MinMax, `ThermoDataset`/`DataLoader` | `eos_pr`, numpy, torch |
| `model.py` (87) | **ядро** | `MultiTaskMLP`: ствол + регрессия (sigmoid) + классификация (3 логита) | torch |
| `loss.py` (266) | **ядро** | `HybridLoss` = (1−λ)·MSE + λ·CE + λ_pinn·L_physics; дифференцируемый PR-штраф `DifferentiablePR` | `eos_pr` (COMPONENTS, K_IJ, R), torch |
| `train.py` (746) | **ядро** | Обучение Adam, периодическая регенерация данных, чекпоинты, нормировщик, графики, `load_checkpoint` | dataset, loss, model, torch |
| `neural_newton.py` (416) | **ядро** | Neural-Newton: уточнение предсказания сети, детерминированные бюджеты, fallback `(P,β)`/`(P,T)`/reseed | `eos_pr` |
| `evaluate.py` (469) | вспомогательный | Оценка на hold-out + Neural-Newton → `runs/evaluation_report.json` | dataset, train, neural_newton |
| `benchmark.py` (1835) | вспомогательный (главный эксперимент) | Абляция PINN vs baseline, SN vs NN, карта сходимости, RTF, память, LaTeX | dataset, benchmark_tables, loss, neural_newton, train |
| `benchmark_tables.py` (202) | вспомогательный | Сборка LaTeX-таблиц из `benchmark_results.json` | — |
| `multiseed.py` (693) | вспомогательный | Multi-seed (сокращённый протокол), `multiseed_summary.json`, таблица | train, benchmark, dataset |
| `lambda_ablation.py` | вспомогательный | Абляция λ_pinn, обучение/оценка сетей λ∈{0,1e-4,1e-3,1e-2} | train, loss, benchmark |
| `baseline_knn.py` | вспомогательный | kNN-интерполяция как альтернативный старт Ньютона | dataset, benchmark, train |
| `post_newton_error.py` | вспомогательный | Относительная погрешность δP/δT после Ньютона | benchmark, dataset, train |
| `step2_diagnostics.py` | вспомогательный | Обусловленность κ(J), шум, confusion | eos_pr, benchmark |
| `step2_plots.py` | вспомогательный | Рисунки по `diagnostics.json` | — |
| `test_eos.py` | тест | 14 unit-тестов ядра (все проходят) | `eos_pr` |

---

## 3. Скрипты экспериментов

### 3.1 `scripts/` (Stage A–C, детерминированный переоценщик)

| Файл | Назначение | Читает | Пишет |
|---|---|---|---|
| `calibrate_budget.py` | Калибровка лимита flash-вызовов (распределение, чувствительность) | `models/best.pt`, test | `results/calibration/*.json` |
| `check_determinism.py` | Проверка бит-в-бит воспроизводимости при разных workers | model, test | `results/determinism/*` |
| `diagnose_fuse.py` | Диагностика аномалии emergency fuse при workers=10 | model, test | `results/diagnose_fuse.json` |
| `run_eval.py` | Единая детерминированная оценка всех чекпоинтов | `configs/eval.yaml` | `results/cache/<name>.npz` |
| `run_timing.py` | Изолированный тайминг (1 поток, 1 CPU) | eval.yaml | `results/timing/` |
| `run_diagnostics.py` | κ, шум, self-consistency | `results/cache/main.npz` | `results/diagnostics/` |
| `make_tables.py` | **Единственный** генератор 11 .tex-таблиц главы 3 | canonical JSON в `runs/` | `runs/*_table.tex` |

### 3.2 `runs/*.py` (служебные скрипты-постобработки)

| Файл | Назначение | Статус |
|---|---|---|
| `build_lambda_summary.py` | Оценка λ-чекпоинтов → `runs/lambda_ablation.json` | актуальный |
| `domain_timing.py` | Агрегация `benchmark_results.json` → `domain_timing.json`/`.tex` | актуальный |
| `step3_checks.py` | Post-Newton, шум, self-consistency → `step3_checks.json` | актуальный, но пересекается с `scripts/run_diagnostics.py` |
| `train_lambda_grid.py` | Фоновое обучение λ∈{0,1e-4,1e-2} | одноразовый |
| `smoke_lambda_eval.py` | 15-строчный smoke-скрипт (`lambda_ablation.evaluate_run`) | **временный/отладочный** |
| `err_idx.npy` | Сохранённый массив индексов ошибок (136 Б) | **временный**, назначение неясно |

---

## 4. Конфигурации

| Файл | Назначение |
|---|---|
| `configs/eval.yaml` | Stage B: список чекпоинтов (main/baseline/ablation_*), бюджеты Ньютона, subset |
| `configs/tables.yaml` | Stage C: имена кэшей и чекпоинтов для таблиц |
| `runs/config.json` | Резолвед-конфиг основного прогона (seed 0, 32768/8192, 150 эпох) |
| `runs/baseline/config.json`, `runs/lambda_ablation/*/config.json`, `runs/multiseed/seed_*/config.json`, `runs/smoke_run/config.json` | конфиги отдельных прогонов |

**Важно:** `configs/eval.yaml` и `configs/tables.yaml` **не читаются** ни одним модулем `src/` — их использует только `scripts/` (см. отчёт 05).

---

## 5. Обученные модели

| Путь | Эпоха | λ_pinn | seed | Протокол |
|---|---|---|---|---|
| `models/best.pt` | 148 | 1e-3 | 0 | основной (32768/8192, 150 эп., regen=10) |
| `models/last.pt` | 150 | 1e-3 | 0 | последняя эпоха основного |
| `models/baseline/best.pt`, `models/baseline/last.pt` | 150 | 0.0 | 0 | baseline (λ=0) |
| `models/baseline_no_pinn.pt` | 150 | 0.0 | 0 | **копия** `models/baseline/best.pt` (совпадают epoch/val_score) |
| `runs/lambda_ablation/lambda_{0,1e-4,1e-2}/best.pt` | 150 | 0/1e-4/1e-2 | 0 | λ-абляция |
| `runs/multiseed/seed_{0,1,2}/best.pt` | 35 | 1e-3 | 0/1/2 | сокращённый протокол (без регенерации) |
| `runs/smoke_models/{best,last}.pt` | — | — | — | smoke |

**Наблюдение:** `models/baseline_no_pinn.pt` и `models/baseline/best.pt` имеют одинаковые
`epoch=150` и `val_score=0.000136643` — это одна и та же сеть (дубликат по назначению).

---

## 6. Данные

| Файл | Назначение | Состояние |
|---|---|---|
| `data/test_2048.npz` | Основная тестовая выборка 2048 (512/512/1024) | **валидна** (2/200 меток расходятся с текущим EOS) |
| `data/heldout.npz` | Демонстрационная hold-out 256 | **устарела** (7/200 меток — unstable single-phase, см. 02) |
| `data/smoke.npz` | Smoke 100 | **устарела** (28/100 меток — unstable single-phase) |

Все `.npz` содержат `input_min/max`, `target_min/max` (нормировщик, вычисленный по самому файлу).

---

## 7. Результаты экспериментов (`runs/`, `results/`)

| Файл | Источник | Актуальность |
|---|---|---|
| `runs/benchmark_results.json` | `src/benchmark.py` (2026-12-11 01:19) | **канонический** для основной главы |
| `runs/lambda_ablation.json` | `build_lambda_summary.py` (2026-12-11 04:31) | канонический (λ-абляция) |
| `runs/multiseed_summary.json` | `src/multiseed.py` | канонический (сокращённый протокол) |
| `runs/baseline_comparison.json` | `src/baseline_knn.py` | канонический (kNN) |
| `runs/step3_checks.json`, `runs/diagnostics.json`, `runs/domain_timing.json`, `runs/post_newton_error.json` | соответств. скрипты | частично устарели / пересекаются |
| `runs/evaluation_report.json` | `src/evaluate.py` (2026-12-08, budget=60 s) | **устарел** (старый wall-clock решатель; 2036/2048) |
| `runs/evaluation_report.json` vs `benchmark_results.json` | — | **несогласованы** (2036 vs 1977 сошлось) |
| `results/determinism/*` | check_determinism | актуальный |
| `results/calibration/*` | calibrate_budget | актуальный |
| `results/diagnose_fuse.json` | diagnose_fuse | диагностический |
| `runs/*.log` (14 файлов), `results_*.log` (3) | stdout прогонов | служебные |

---

## 8. LaTeX, документация, вспомогательное

- `thesis/main.tex`, `thesis/sections/{intro,problem,methodology,experiments,literature,conclusion}.tex`, `titlepage.tex`, `spbudiploma.sty` — **исходники курсовой**.
- `thesis/main.pdf` — собранный PDF (55 стр.). `thesis/main_example.*`, `titlepage_example.tex` — шаблонные примеры (не часть курсовой).
- `thesis/_dbg/p{6,7,9,26,29,34}.png` — отладочные превью страниц (см. `.gitignore`).
- `thesis/build.log`, `main.{aux,log,out,toc}` — артефакты сборки LaTeX (в `.gitignore`).
- `docs/Iben_2021_Inversion_EoS_multi-task_NN_Newton.pdf`, `docs/iben_text.txt` — литература.
- `README.md` в `src/`, `data/`, `thesis/`; корневого README нет.

---

## 9. Граф зависимостей основных модулей

```
                         ┌─────────────┐
                         │  eos_pr.py  │  (ядро; numpy, scipy)
                         └──────┬──────┘
              ┌─────────────────┼───────────────────┬───────────────┐
              │                 │                   │               │
        ┌─────▼─────┐    ┌──────▼──────┐     ┌──────▼──────┐  ┌─────▼──────────┐
        │dataset.py │    │ neural_newton│     │  loss.py    │  │test_eos.py     │
        └─────┬─────┘    └──────────────┘     └──────┬──────┘  └────────────────┘
              │                                       │
        ┌─────▼─────┐                                 │
        │  model.py │                                 │
        └─────┬─────┘                                 │
              │                                       │
        ┌─────▼───────────────────────────────────────▼──────┐
        │                    train.py                        │ (dataset, loss, model)
        └─────┬───────────────┬───────────────┬──────────────┘
              │               │               │
      ┌───────▼──────┐ ┌──────▼──────┐ ┌──────▼────────┐
      │ evaluate.py  │ │benchmark.py │ │ multiseed.py  │
      └───────┬──────┘ └──────┬──────┘ └──────┬────────┘
              │               │               │
              │        ┌──────▼──────┐  ┌─────▼──────────┐
              │        │benchmark_   │  │ lambda_ablation │──► benchmark, train, loss
              │        │tables.py    │  └─────┬───────────┘
              │        └─────────────┘        │
              │                        ┌──────▼────────┐  ┌────────────────┐
              │                        │ baseline_knn  │  │post_newton_err │──► benchmark, train, dataset
              │                        └───────────────┘  └────────────────┘
              │                        ┌────────────────┐ ┌────────────────┐
              └────────────────────────┤step2_diag      │ │step2_plots     │
                                       └────────────────┘ └────────────────┘

scripts/*.py ──► benchmark.py, dataset.py, train.py, eos_pr.py, neural_newton.py
runs/*.py    ──► те же (через sys.path на src/)
```

Ключевые факты о зависимостях:
- `eos_pr.py` **не зависит** ни от одного модуля проекта — это чистый лист ядра.
- `neural_newton.py` **не зависит от torch** (намеренно, чтобы worker-процессы были лёгкими).
- `benchmark.py` — «хаб» экспериментов: его импортируют `multiseed`, `lambda_ablation`, `baseline_knn`, `post_newton_error`, `step2_diagnostics`, `scripts/*`.
- Все эксперименты используют **единый** `neural_newton.refine_point`/`refine_batch` и **единый** `eos_pr.PengRobinson`.

---

## 10. Классификация скриптов

**Основные (производят числа курсовой):**
`src/benchmark.py`, `src/lambda_ablation.py`, `src/multiseed.py`, `src/baseline_knn.py`, `src/post_newton_error.py`, `src/step2_diagnostics.py`, `src/step2_plots.py`, `scripts/make_tables.py`.

**Вспомогательные:**
`src/evaluate.py`, `src/benchmark_tables.py`, `scripts/{run_eval,run_timing,run_diagnostics,check_determinism,calibrate_budget,diagnose_fuse}.py`, `runs/{build_lambda_summary,domain_timing,step3_checks}.py`.

**Устаревшие / дублирующие:**
- `src/evaluate.py` — старый одиночный оценщик (wall-clock, `runs/evaluation_report.json` от 08.12 не согласован с benchmark); перекрывается `scripts/run_eval.py`.
- `src/step2_diagnostics.py` и `runs/step3_checks.py` **дублируют** `scripts/run_diagnostics.py` (κ, шум, self-consistency).
- `runs/smoke_lambda_eval.py` — отладочный.
- `runs/err_idx.npy` — назначение неясно.

**Дублирующие данные:**
- `models/baseline_no_pinn.pt` = `models/baseline/best.pt`.

---

## 11. Временные файлы (кандидаты на удаление)

- `__pycache__/` (runs/, scripts/, src/) — кэш байткода.
- `*.pyc` — скомпилированные модули.
- `texput.log` (в корне) — мусор TeX.

Все они удалены (см. `06_cleanup_log.md`). Логи `.log` и LaTeX-артефакты **не** удалялись (не однозначно временные / перечислены в `.gitignore` и нужны для трассировки).
