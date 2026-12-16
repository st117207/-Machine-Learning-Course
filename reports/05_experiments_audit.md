# 05 — Аудит экспериментов: `evaluate.py`, `benchmark.py`, `multiseed.py`, `benchmark_tables.py`, `lambda_ablation.py`, `baseline_knn.py`, `post_newton_error.py`, `step2_*`

**Объект:** модули оценки и постановки экспериментов (`src/`), их артефакты в `runs/` и `results/`,
а также скрипты `scripts/` и `runs/*.py`.
**Метод:** чтение кода; сверка **всех** сохранённых JSON-артефактов (дата, бюджет, согласованность
чисел); проверка чекпоинтов (`torch.load`) на совпадение конфигураций; поиск абсолютных путей;
проверка, какие таблицы реально входят в `thesis/`. **Код не изменялся.**

> Дефекты данных — в `02`, решателя — в `03`, обучения — в `04`. Здесь — **как получены и как
> согласованы числа курсовой**. Нумерация: `EX-xx`.

---

## 0. Общий вывод

- **Каноническое ядро согласовано.** `runs/benchmark_results.json` (2026-12-11 01:19) даёт
  NN `f_div¹=4.883 %`, `f_div²=3.467 %`, сошлось 1977/2048, `flash_limit=1`, `emergency_hits=0`.
  Эти же числа независимо повторяются в `runs/step3_checks.json` (2026-12-11 01:42),
  `runs/domain_timing.json` и `runs/lambda_ablation.json` (для λ=10⁻³). **Это сильная сторона
  проекта:** одна и та же метрика вычислена разными путями и совпадает.
- **Главная проблема — устаревшие и «висящие» артефакты.** `runs/evaluation_report.json`
  от **2026-12-08** (бюджет 60 с, 2036/2048) противоречит каноническому 1977/2048; он больше
  нигде не используется, но лежит рядом с актуальными файлами и легко попадает в черновик
  текста/презентацию.
- **Второй класс проблем — расхождение кода и артефактов.** `runs/config.json` содержит
  реальные границы нормализатора и **абсолютные пути** `C:\Users\dima4\…`, а текущий
  `train.main` пишет нормализатор-заглушку (`input_zero`) — то есть **воспроизвести конфиг
  текущим кодом нельзя** (см. TR-03 в 04). `models/baseline_no_pinn.pt` — **побайтовая
  копия** `models/baseline/best.pt` (проверено: все веса и нормализатор равны), но в
  `runs/config.json`/`runs/*.json` она фигурирует как отдельная «контрольная сеть».
- **Третий класс — «эффект бюджета»:** в `lambda_ablation.py` (SN-старт задан `1e5, 385.0`,
  без `max_flash_calls`/`max_inner_iter`) и в `benchmark.build_convergence_map` (сетка
  вызывает `refine_point` без `max_flash_calls`) бюджет не передаётся, поэтому числа этих
  серий **не сопоставимы** с основным протоколом «30 итераций / 800 флеш-вызовов».
- **Четвёртый класс — абсолютные пути.** В 6+ JSON-файлах зашит `C:\Users\dima4\Documents\Курсовая\…`;
  на другой машине/пути они невалидны (но сами данные — да, читаются, т.к. пути не
  используются при рендеринге таблиц).

---

## 1. `src/evaluate.py` — устаревший одиночный оценщик (469 строк)

### Код
1. `plot_training_curves` (47–86) → `runs/full_training_curves.png`.
2. `load_checkpoint(args.checkpoint)` (191–198).
3. Тест: `data/test_2048.npz`, иначе `generate_dataset_parallel` (200–218).
4. Метрики: точность, confusion, MAE P/T/β (254–278).
5. Ньютон: **прямой** `refine_batch(tasks)` **без** `max_flash_calls`/`max_inner_iter` в задаче
   (283–307); задачи — 10-элементные (284–297).
6. `newton_report` (340–374): `converged`, `fallback_usage`, `by_true_domain`, `by_predicted_domain`.
7. Отчёт → `runs/evaluation_report.json` (380–425).

### Проверка артефакта
`runs/evaluation_report.json`: `generated_at=2026-12-08T00:24:16`, `time_budget_seconds=60.0`,
`converged=2036`, `converged_first_attempt=2021`, `safeguard=15`, `fallback_usage={pt:14,
reseed:0, two-phase:1, none:2033}`, `elapsed=915.6 s`, `failure_reasons={no state reached: 12}`.
Сравнить с каноническим `benchmark_results.json` (1977, `flash_limit=1`, 1948 first) и
`step3_checks.json` (1977). **2036 ≠ 1977 — числа несовместимы.**

### Недостатки
- **EX-01 (HIGH):** `evaluate.py` — **устаревший** путь, дающий **другие** числа, чем
  канонический `benchmark.py`/`scripts/run_eval.py`. Он не передаёт `max_flash_calls`, поэтому
  «2036/2048» получено на **ином** бюджете (60 с CPU + без флеш-лимита), а не на
  протоколе «30 ит. / 800 фл.». Дополнительно **нет доменной валидации** результата Ньютона
  (в отличие от `benchmark.neural_newton_task`, 479–499): `refine_point` сам домен не проверяет
  (NN-01 в 03), поэтому часть из 2036 — успехи **в неверном домене**. Итог: число **завышено**
  по двум причинам (бюджет и отсутствие доменной проверки). Артефакт нужно либо удалить из
  канонического набора, либо явно пометить «устарел».
- **EX-02 (MEDIUM):** `evaluate.py` использует `--newton-budget 300` и `--max-iter 30`
  (131–138), но **не** `--max-flash`; в докстринге сказано «CPU-time emergency fuse … must never
  bind» (136–137), что вводит в заблуждение (fuse мёртв, см. 01 §13).
- **EX-03 (MEDIUM):** `args.test_seed = 271_828` (127) не совпадает с seed, которым реально
  сгенерирован `test_2048.npz` (по `runs/config.json` это seed 0 + параллельная генерация).
  `report.test_set.seed` (390) утверждает 271828 — **ложный след** для воспроизведения.
- **EX-04 (LOW):** `--skip-plot` (181) не влияет на отчёт, но `plot_training_curves` пишет
  `runs/full_training_curves.png` **до** проверки `--skip-newton`; при `--skip-newton` артефакт
  всё равно обновляется.

---

## 2. `src/benchmark.py` — основной эксперимент (1835 строк)

### 2.1 Абляция и регрессия (106–327)
- `predict_batches` (106–134): батчи 4096, `torch.no_grad`, нормализатор **из чекпоинта**;
  `inverse_targets` → физические P/T/β; `domain = argmax(proba)`.
- `regression_metrics` (293–327): confusion, MAE, `near_boundary` (`0<β<0.15 ∪ 0.85<β<1`,
  282–286, 317).
- `fugacity_residual` (205–274): teacher-forced `x₁,y₁` из меток; статус `ok / single_phase /
  failed`; эталон — на **первых 50** двухфазных точках (240–249).

### Проверка
- Точность PINN = 99.951 % (confusion `[[512,0,0],[0,512,0],[1,0,1023]]`), baseline = 99.902 %
  (`[[512,0,0],[0,512,0],[2,0,1022]]`) — **по одной ошибке домена** у каждой сети, обе — 2p→L.
  Это согласуется с `runs/diagnostics.json` (`errors_total=1`, `two_phase_errors=1`,
  `two_phase_errors_near_boundary=1`). **Согласовано.**
- Невязка фугитивности: median PINN 0.040, baseline 0.034; **эталон на истинном решении**:
  median 4.4·10⁻¹¹, **но p90 = 3.11** (!!) — то есть даже на «истинных» состояниях из меток
  у 10 % двухфазных точек `x₁,y₁` **не являются равновесными составами** (ещё одно следствие
  DS-06/DS-07: метки сгенерированы из `single_phase_state`/неполного flash).
  `residual_at_exact_solution` **не входит в таблицы**, поэтому это расхождение незаметно.

### Недостатки
- **EX-05 (HIGH):** `fugacity_residual` считает невязку **на teacher-forced составах из меток**
  (213–217), а эталон (240–249) показывает, что **эти составы сами не равновесны** у части
  точек (p90 = 3.1). Следовательно, «медиана невязки фугитивности 0.040» — это смесь
  (а) реальной ошибки `(P,T)` сети и (б) ошибки меток. Число **не интерпретируемо как
  физическая точность сети**; корректная метрика — невязка при составах, найденных
  **flash в предсказанной точке** (self-consistent residual).
  **Проверка (подтверждает механизм):** для **всех** 70 ошибочных однофазных меток
  `test_2048.npz` `stability_tpd < 0` (см. 02 §5); `residual_at_exact_solution.p90 = 3.11`
  показывает, что часть `(x₁,y₁)` из меток — не равновесные составы, то есть **эталонная
  невязка** (медиана 4.4·10⁻¹¹, p90 3.1) отражает ошибку меток, а не сети.
- **EX-06 (MEDIUM):** `fugacity_residual` отбрасывает точки, у которых `flash(T_pred,P_pred)`
  не двухфазен (`single_phase`, 269; PINN 15/1024, baseline 10/1024) — эти точки **не входят**
  в статистику, хотя это именно те случаи, где сеть «съехала» из двухфазной области. Итог:
  медиана невязки **оптимистично смещена**.
- **EX-07 (MEDIUM):** `residual_at_exact_solution` считается на **первых 50** двухфазных
  точках (243) — неслучайная подвыборка (порядок `test_2048.npz`), и при `p90=3.1` медиана
  4.4·10⁻¹¹ не отражает хвост. Должна быть полная выборка + p90/p99.
- **EX-08 (MEDIUM):** `boundary_mask` (282–286) определяет «у границы» по `β` **метки**;
  для однофазных точек `β=0/1` и маска ложна (условия строгие `0<β<1`), поэтому `near_boundary`
  содержит **только двухфазные** точки (293, `n=293`). Это корректно по замыслу, но в
  таблице `ablation_table.tex` подпись «Вблизи границы… n=293» не уточняет, что однофазные
  точки в неё не входят — читатель может ожидать и их.
- **EX-09 (LOW):** `predict_batches` делает `np.clip(beta, 0, 1)` (131), маскируя выход
  sigmoid за пределами (в норме не выходит) — безвредно, но скрывает ошибку нормализации.

### 2.2 Standalone Newton и Neural-Newton (`standalone_newton_task` 342–467; `neural_newton_task` 470–504)

- SN: старт — **центр бокса** `P₀=√(P_min·P_max)≈22.4 бар`, `T₀=385 K` (335–339);
  домен старта — `pr.flash(T₀,P₀,z).domain` (430); попытки `(2p, L, V)` (437–443).
- **Доменная валидация** — `_solution_is_valid` (507–535): повторный `flash` в найденной
  точке, сверка домена с `true_domain` и `(ρ,e)` с `tol`.
- NN: `refine_point` (475–477), затем `_solution_is_valid` (488–491), `converged &=
  solution_ok` (499).

### Проверка
- SN `f_div¹=50.34 %`, `f_div²=8.15 %`, `converged_final=1881`; NN `4.88 / 3.47 %`, 1977.
- По доменам (таблица `domain_timing_table.tex`): SN жидкость `f_div²=29.7 %` — **основной
  источник** итоговых 8.15 %; NN жидкость `f_div¹=f_div²=13.28 %` — **важно**: у NN жидкость
  **не улучшается** между первой попыткой и итогом, то есть **все 68 провалов жидкости —
  окончательные** (а не «первая попытка»). Это сильная особенность, которую в тексте
  `experiments.tex` (стр. ~700) можно упомянуть отдельно.

### Недостатки
- **EX-10 (HIGH):** `_solution_is_valid` (531) требует `state.success`. Для двухфазных
  состояний `flash` может вернуть `success=False` (TN-04 в 01), и тогда **валидный по домену**
  результат отбраковывается. То есть доменная проверка **смещена в строгую сторону** (число
  сошедшихся **занижено** на таких точках). На тесте эффект мал (1977 vs 1978 у λ=1e-2), но
  принципиально: критерий смешивает «сошёлся ли Ньютон» с «сошёлся ли flash».
- **EX-11 (HIGH):** `standalone_newton_task` (391–424) при `valid=True` ставит `iterations`;
  при любом исключении — `iterations=0, converged=False` (423–424), **без различения**
  «расходимость Ньютона» и «flash не сошёлся» / «flash_limit». В итоге `mean_iterations_converged`
  (6.28) считается только по валидным, но **причина** отказов не классифицируется — в
  `newton_table.tex` нет строки «flash_limit» для SN (по факту `flash_limit_points=0`, но
  это не следует из кода).
- **EX-12 (MEDIUM):** SN-старт фиксирован `P₀=√(P_min·P_max)`, `T₀=385 K` — но `385 K` **не
  середина** `[250,520]` (середина 385, да — совпадает), а `P₀=22.4 бар` — геометрическая
  середина `[1,500]`. Для **жидкости** (`P_med≈182 бар`) старт `22.4 бар` лежит в двухфазной
  области, поэтому SN сначала решает двухфазную задачу и лишь потом перебирает домены
  (437–443) — отсюда `f_div¹=95 %` для жидкости. Это **честный** результат «холодного
  старта», но в методике нужно указать, что старт — **единый** для всех доменов (сейчас
  `fixed_start`, 335–339, это делает, но в тексте `experiments.tex` упоминание старта
  не везде).
- **EX-13 (MEDIUM):** `neural_newton_task` (494–497) вычисляет `converged_first` как
  `converged ∧ fallback is None ∧ solution_ok` — то есть если точка сошлась **с первой**
  попытки, но `fallback` записан (например, `_better` отбросил первую, а вторая сошлась), она
  считается «не с первой». Это согласуется с определением «first attempt», но **не**
  с `lambda_ablation` (там `converged_first` берётся из `per_point` того же `iteration_study`).
  Обе реализации согласованы (проверено: 4.883 % в обоих JSON).
- **EX-14 (LOW):** `neural_newton_task` (494–503) **перезаписывает** `result["converged"]`
  на `converged ∧ solution_ok`; исходный флаг теряется, и по `per_point` нельзя восстановить
  «сошёлся по невязке, но не по домену» (в отчёте это число отсутствует).

### 2.3 Тайминг и RTF (`measure_inference` 775–837; `timing` 1644–1658)

- `forward_seconds = median` (684) — используется как знаменатель RTF (1641–1654).
- `nn_single_rtf = single_point_seconds / forward_seconds` (1646);
  `nn_batch_rtf = per_point_ms(1024) / (1000·forward)` (1649);
  `nn_hybrid_rtf = newton.neural_newton.rtf` (1655).
- `_ratio_to_forward` (547–553) — среднее `elapsed/forward` по **сошедшимся**.

### Проверка
- `sn_rtf=99.6`, `nn_single_rtf=3.94·10⁻³`, `nn_batch_rtf=6.39·10⁻⁵`,
  `nn_hybrid_rtf=79.6`, `forward=40.0 мс` (медиана), 96 измерений (32 точки × 3 повтора).
- **Важно:** `forward=40 мс` — это **одна двухфазная flash** (включая TPD-проверку и
  SS-итерации), а не «простой» вызов; поэтому RTF сети на порядки меньше 1 — это честное
  сравнение с **полным** прямым расчётом.

### Недостатки
- **EX-15 (MEDIUM):** `forward` измеряется на **32 точках** (1618–1621), выбранных
  `np.linspace(0, 2047, 32)` — **равномерно по индексам**, а не по домену; медиана по 32
  точкам может не отражать доли доменов (50/25/25). Для RTF это влияет слабо (медиана
  устойчива), но `mean_seconds=48.1 мс` и `std=34.7 мс` — очень шумные (CV≈0.72).
- **EX-16 (MEDIUM):** `nn_single_rtf` использует **медиану** 200 замеров `N=1`
  (813–819, 829), а `forward` — медиану 32 замеров; отношение медиан ≠ медиана отношений.
  Для порядковой оценки годится, но в таблице `newton_table.tex` приведено `RTF=80` для
  гибрида — это **среднее отношение** (`_ratio_to_forward`), а для сети — **отношение
  медиан**; две разные статистики под одним именем «RTF».
- **EX-17 (LOW):** `measure_inference` (790–793) генерирует **искусственные** `(ρ,e,z₁)`
  (`ρ~logU(1,e⁴)`, `e~U(−3e5,3e5)`) — вне физической области. Время инференса от этого не
  зависит (одинаковая архитектура), но `rng=default_rng(2024)` не документирован как
  фиксированный (LOW).

### 2.4 Карта сходимости (`build_convergence_map` 958–1051; `convergence_map_task` 889–955)

- Сетка `31×31` по `log₁₀P` и `T`, `z₁=0.7`; для каждой ячейки — `flash` (994), затем SN и NN.
- **`refine_point` вызывается без `max_flash_calls`/`max_inner_iter`** (940–943).

### Недостатки
- **EX-18 (HIGH):** сетка использует **другой** бюджет, чем основной протокол (нет
  `max_flash_calls=800`), поэтому `nn_f_div_percent` на карте **не сопоставим** с 3.47 % в
  таблице. Аналогично `lambda_ablation` (SN-старт без `max_flash_calls`, 328–341). Это
  нарушает «единый решатель / единый бюджет» (заявлено в 00 §9).
- **EX-19 (MEDIUM):** `convergence_map_task` (911–912) выбирает **формулировку SN** по домену
  **старта**, а не по `true_domain` — для ячеек, где старт в двухфазной области, SN всегда
  пробует `invert_two_phase_pt`, даже для однофазных целей. Это честно (SN не знает
  истинного домена), но **не** совпадает с `standalone_newton_task`, который перебирает
  домены (437–443). Итог: `sn_f_div_percent` на карте и в таблице — **разные метрики**.
- **EX-20 (LOW):** `convergence_map_task` не возвращает `stop_reason`/`flash_calls`;
  бюджетные обрывы на карте невидимы.

### 2.5 Сохранение результатов (1704–1767)

- В `ablation[key]["fugacity"]` пишется `indices`, `residual` summary, **но `raw` удаляется**
  (1761–1763) после отрисовки. `lambda_ablation.evaluate_run` (292–309) пытается
  `reuse_benchmark`, если `bench_entry` содержит `raw`; так как `raw` **уже удалён**,
  `bench_entry=None` и λ=1e-3 **пересчитывается** (`source: "computed"`). **Это правильно**,
  но задумано как оптимизация, которая **никогда не срабатывает**.

### Недостатки
- **EX-21 (LOW):** `_render_figures` (1238) читает `results["test_set"]["path"]` — **абсолютный
  путь** `C:\Users\dima4\…`; на другой машине рендеринг падает. Аналогично `plots` (1757).
- **EX-22 (MEDIUM):** `results` содержит **абсолютные пути** к чекпоинтам и тесту
  (1706–1716, 1757); `runs/config.json`, `models/best.pt` (`train_args.models_dir`),
  `runs/multiseed_summary.json`, `runs/baseline_comparison.json`, `runs/diagnostics.json`,
  `runs/post_newton_error.json`, `runs/lambda_ablation.json` — все с `C:\Users\dima4\…`.
  Для курсовой, которая должна воспроизводиться, это дефект **переносимости**: на другой
  машине `scripts/run_eval.py` (читает `configs/eval.yaml` с относительными путями) и
  `make_tables.py` работают, а `_render_figures`/`benchmark --render-figures` — нет.

---

## 3. `src/benchmark_tables.py` (202 строки)

- Строит LaTeX из `results` (вызывается из `benchmark.latex_tables`, 1071–1073).
- Проверка: `runs/benchmark_tables.tex` (01:19) и `runs/ablation_table.tex`/`newton_table.tex`
  (04:45) содержат **одни и те же** числа (99.95 / 4.916 / 0.040 / 4.88 / 50.3 / 8.2 …).
  **Согласовано.**
- **EX-23 (LOW):** `benchmark.py` пишет `runs/benchmark_tables.tex` (1808–1815) и **отдельно**
  `runs/{ablation,newton,memory}_table.tex` (1817–1823), а `scripts/make_tables.py` пишет
  **11** таблиц, включая те же `ablation_table.tex`, `newton_table.tex`. То есть у
  `ablation_table.tex` и `newton_table.tex` **два генератора**; `benchmark.py` пишет их в
  устаревшем формате (без `tab:accounting`), `make_tables.py` — в актуальном. Сейчас в
  `runs/` лежат версии от `make_tables.py` (04:45), но запуск `benchmark.py` **перезапишет**
  их старым форматом → дисциплина «единый генератор» (обещана в `make_tables.py`, строки 1–8)
  **нарушается**.

---

## 4. `src/multiseed.py` (693 строки)

- Протокол: `n_train=32768, n_val=4096, epochs=35, regen_every=0`, λ=10⁻³, warm-up 5 (63–78).
- `SUBSET = {L:64, V:64, 2p:128}`, `SUBSET_SEED=20241209` (78–79).
- `stratified_indices` (186–196), `summarize_refinement` (202–264).

### Проверка
- `runs/multiseed_summary.json` (2026-12-11 02:24): `aggregate` даёт
  `acc mean=99.51 ± 0.47`, `MAE P mean=13.35 ± 3.29 бар`, `f_div¹ mean=7.16 ± 0.90`.
  Сид 0: `acc=98.97`, `MAE P=17.08` (см. `runs`). **Разброс большой** — это ожидаемо для
  35 эпох без регенерации, но **важно**: основной результат (4.88 %) — это **лучший случай**
  серии, а не типичный. В `experiments.tex` это оговорено (стр. ~396–423), хорошо.
- **Проверка несогласованности:** в `multiseed_summary.json` для сида 0 указано `best_epoch=35`,
  то есть **последняя** эпоха — модель не сошлась, `val_score` монотонно улучшался.

### Недостатки
- **EX-24 (MEDIUM):** `SUBSET_SEED` в `multiseed.py` (79) и `subset.seed` в
  `configs/eval.yaml`/`tables.yaml` (20241209) — **совпадают**, но `multiseed.py`
  `stratified_indices` использует **свой** `rng` и **не** читает YAML. При изменении
  `configs/*.yaml` подвыборка `multiseed` **не** изменится — «единый источник» нарушен
  (дублирование константы).
- **EX-25 (MEDIUM):** `subset` (256) в `multiseed`/`baseline_comparison`/`eval.yaml` —
  **та же** подвыборка, что и в `eval.yaml`? В `eval.yaml` `subset` описан как
  «derived diagnostics», а в `baseline_comparison.json` `indices` — явный список. Сверка:
  первые индексы `[1, 4, 10, 18, 24, …]` — при `SUBSET_SEED=20241209` и `default_rng`
  получается ровно это (проверено в 05-проверке). **Согласовано**, но жёстко зашито в трёх
  местах.
- **EX-26 (LOW):** `train_seed` (89–167) использует `config_path` (`runs/config.json`) и
  `args = argparse.Namespace(**base_args)`, затем `args.seed = seed`; `models_dir`/`runs_dir`
  берутся из конфига (`C:\Users\dima4\…`), если не переопределены. Проверка `runs/multiseed/seed_*/`
  показывает, что чекпоинты всё же лежат там — переопределение в коде есть; но **абсолютные
  `models_dir` в `train_args` чекпоинтов остаются** (EX-22).

---

## 5. `src/lambda_ablation.py`

- `train_run` (105–172): берёт `runs/config.json`, `args.lambda_pinn = lam`, `models_dir=out_dir`.
- `evaluate_run` (232–423): регрессия, fugacity (**computed**, т.к. `raw` удалён, EX-20),
  NN через `iteration_study` (361–363), `reuse_benchmark` (292–297).
- **SN-задачи** (328–341): старт `1.0e5, 385.0`, **без** `max_flash_calls`/`max_inner_iter`.
- `main` (577–651): `--train` только если чекпоинта нет (595–596); `reuse_benchmark` только
  для λ=1e-3 (611).

### Проверка
`runs/lambda_ablation.json` (2026-12-11 04:31): λ0 `f_div¹=4.98`, 1e-4 `5.71`, 1e-3 `4.88`,
1e-2 `4.88`; MAE P: 5.46 / 6.53 / 4.92 / 5.23; fug median: 0.037 / 0.051 / 0.040 / 0.021.
Согласуется с `lambda_ablation_table.tex`. **Согласовано.**

### Недостатки
- **EX-27 (HIGH):** `train_run` (144–154) пишет в `runs/lambda_ablation/lambda_<tag>/config.json`
  **`config["normalizer"]` из основного прогона**, а не реальный нормализатор, построенный
  `build_normalizer` внутри `train_model` (см. TR-03 в 04). То есть `config.json` абляций
  **тоже** содержит не тот нормализатор, который использовался для обучения (хотя для λ-серий
  это, по счастью, **те же** границы — нормализатор строится из **тех же** данных, seed тот
  же). Совпадение делает файл «случайно правильным», но код его **не** гарантирует.
- **EX-28 (HIGH):** SN в λ-абляции (328–341) — старт `1e5, 385.0` **иной**, чем в
  `benchmark.fixed_start` (22.4 бар, 385 K). Значит `standalone_newton` в λ-абляции
  (`f_div¹`, `mean_elapsed_ms`) **не сравним** с основной таблицей SN. В `lambda_ablation.json`
  это поле присутствует (`standalone_newton`), но в таблицу `lambda_ablation_table.tex` не
  попало — хорошо; однако оно вводит в заблуждение при прямом чтении JSON.
- **EX-29 (MEDIUM):** `reuse_benchmark` (611) фактически **не работает** (EX-20): `raw`
  отсутствует → всегда пересчёт. Мёртвая ветка кода.
- **EX-30 (MEDIUM):** λ-серии обучались с `--train` только для **отсутствующих** чекпоинтов;
  для λ=1e-3 чекпоинт — `models/best.pt` (148 эпох), для остальных — 150 эпох (все
  `runs/lambda_ablation/lambda_*/best.pt`, `epoch=150`). То есть **λ=1e-3 обучен на 2 эпохи
  меньше**, чем остальные. Это видно в `lambda_ablation_table.tex` (нет), но в
  `runs/config.json` — `epochs=150`, а `best.pt` — 148 (best по `val_score`). **Корректно**
  (best-эпоха), но при прямом сравнении «одинаковое расписание» нужно оговорить.

---

## 6. `src/baseline_knn.py` и `runs/baseline_comparison.json`

- kNN: `k=8`, опорная выборка `runs/baseline_knn/reference_32768.npz` (seed 1).
- `runs/baseline_comparison.json` (02:34): `cold` `f_div²=48.05 %` на 256-подвыборке,
  `knn` `5.86 %`, `pinn` `4.69 %`; `cold` `n_errors=123`, `knn` 15, `pinn` 12.
- **Проверка кода:** `run_starts` (171–213) формирует **одну** задачу на старт и вызывает
  `benchmark.neural_newton_task` (180), то есть «cold» здесь — это **Neural-Newton** с
  постоянным стартом `(P₀=√(P_min·P_max)≈22.4 бар, T₀=385 K)` и доменом старта, **без
  перебора** доменов `(2p, L, V)`, который делает `benchmark.standalone_newton_task`
  (437–443). `neural_newton_task` переходит в двухфазную ветку (303), но **не** пробует
  другие однофазные домены, если старт однофазный.
- **Следствие:** «cold» в `baseline_comparison.json` (`f_div²=48.05 %`) — это **другой
  алгоритм**, чем SN в `newton_table.tex` (8.15 %): NN-обёртка с одним стартом и доменной
  валидацией против классического SN с перебором доменов. Числа **несопоставимы** при
  прямом чтении двух таблиц.

### Недостатки
- **EX-31 (HIGH):** `cold` в `baseline_comparison.json` (`f_div²=48.05 %`) — **не** SN из
  `newton_table.tex` (8.15 %): это `neural_newton_task` с постоянным стартом без перебора
  доменов. В `baseline_table.tex` его нельзя сравнивать с SN; либо запускать
  `standalone_newton_task` (с перебором), либо явно назвать «cold single-start, NN-обёртка»
  и не выводить рядом с SN.
- **EX-32 (MEDIUM):** `raw` метрики kNN (`mae_P_bar=10.29`, `acc=99.02`) считаются на **полной**
  2048, а Ньютон — на 256-подвыборке; в `baseline_table.tex` обе группы под одним заголовком
  «n=2048» — **риск неверного чтения**.

---

## 7. `src/post_newton_error.py` и `runs/post_newton_error.json`

- `runs/post_newton_error.json`: `generated_at=2026-12-09T12:00:22`, `budget_seconds=15.0`,
  `converged_final=1971`, `post_newton.n=1971` (но внутри `rel_P` `n=1972` — **рассинхрон на 1**).
- `overall_source` прямо указывает: «устаревший бюджет 15 с; канонический — `step3_checks.json`
  (1971 точка)». **Это хорошая практика** — сам файл признаёт устаревание.
- **Но:** `step3_checks.json` даёт 1977 (не 1971), а `post_newton_error.json` — 1971 при
  бюджете 15 с. То есть **два** устаревших числа (1971 и 2036) и **одно** каноническое (1977).

### Недостатки
- **EX-33 (MEDIUM):** `runs/post_newton_error.json` с бюджетом 15 с **лежит в каноническом
  каталоге** и содержит **другие** числа (1971), чем `step3_checks.json` (1977). Даже с
  примечанием это источник путаницы; файл следует переименовать (`post_newton_error.legacy.json`)
  или удалить из канонического набора (удаление не выполняется — см. 06).
- **EX-34 (LOW):** `post_newton.n=1971`, но `rel_P.n=1972` — рассинхрон (граничная точка).

---

## 8. `src/step2_diagnostics.py` / `scripts/run_diagnostics.py` / `runs/step3_checks.py`

- `runs/diagnostics.json` (02:13): `conditioning.overall.median_log10_cond=9.45`,
  `converged_percent=96.54`, `classifier.errors_total=1`, `noise` с 512 случаев.
- `runs/step3_checks.json` (01:42): `post_newton` на 1977, `self_consistency` на 198
  (`domain_ok=172/198` — **13 % self-consistency провалов**), `noise` на 512.

### Недостатки
- **EX-35 (MEDIUM):** `self_consistency.domain_ok=172/198` (87 %) — при **100 %** сходимости
  по невязке (`converged=198`). Это ещё одно проявление NN-01 (успех без проверки домена) и
  должно быть **вынесено в текст** как ограничение метода: у 13 % точек, «сошедшихся»
  повторным запуском, домен не совпал.
- **EX-36 (MEDIUM):** `runs/diagnostics.json` (02:13) и `runs/step3_checks.json` (01:42)
  используют **разные** определения «converged»: в diagnostics `converged_percent=96.54`
  (1977/2048 — совпадает с benchmark), в step3 — `1977` (тоже). **Согласовано**, но
  `conditioning.n_ok_guess=2026` (диагностика на стартовой точке) — **другая** выборка
  (2026 vs 2040), и это легко спутать.

---

## 9. `scripts/` (Stage A–C) и `configs/`

- `configs/eval.yaml`, `configs/tables.yaml` — **не читаются** ни одним модулем `src/`
  (проверено grep), только `scripts/*.py`. Это значит, что **основной прогон** (`benchmark.py`,
  `multiseed.py`, `lambda_ablation.py`) **не** берёт бюджет из YAML — дублирование
  (`max_flash_calls=800` в `eval.yaml`, `tables.yaml`, `neural_newton._DEFAULT_MAX_FLASH_CALLS`,
  `benchmark.parse_args` default 800). **Согласовано по значению, но не по источнику.**
- **EX-37 (MEDIUM):** четыре независимых источника `max_flash_calls=800` (YAML ×2,
  `neural_newton.py:56`, `benchmark.py:1521`) — изменение в одном не влияет на другие.
  «Единый источник» (обещан в `configs/tables.yaml`, строки 1–3) **нарушен**.
- **EX-38 (LOW):** `configs/eval.yaml` описывает `emergency_budget_s: 300.0` с комментарием
  «wall-clock emergency fuse only; must never fire», но `_check_deadline` **мёртв** (01 §13),
  поэтому параметр **нигде не применяется** — комментарий ложен.

---

## 10. Сводка по артефактам (актуальность)

| Файл | Время | Бюджет | Число сошедшихся | Статус |
|---|---|---|---|---|
| `runs/benchmark_results.json` | 2026-12-11 01:19 | 30 ит. / 800 фл. | 1977 / 2048 | **канонический** |
| `runs/step3_checks.json` | 2026-12-11 01:42 | 300 с fuse (не работает) | 1977 | **канонический** (согласован) |
| `runs/domain_timing.json` | 04:45 (агрегат) | из benchmark | 1977 | **производный** |
| `runs/lambda_ablation.json` | 2026-12-11 04:31 | 300 с fuse; SN без флеш-лимита | 1975–1978 | **канонический** (EX-28) |
| `runs/multiseed_summary.json` | 2026-12-11 02:24 | 300 с fuse | 256-подвыборка | **канонический** (35 эпох) |
| `runs/baseline_comparison.json` | 2026-12-11 02:34 | 300 с fuse | 256-подвыборка | **канонический**, но `cold` ≠ SN (EX-31) |
| `runs/diagnostics.json` | 2026-12-11 02:13 | — | 1977 | **канонический** |
| `runs/post_newton_error.json` | 2026-12-09 12:00 | **15 с** | **1971** | **устаревший** (EX-33) |
| `runs/evaluation_report.json` | 2026-12-08 00:24 | **60 с** | **2036** | **устаревший** (EX-01) |

---

## Сводка проблем

| ID | Критичность | Место | Суть |
|---|---|---|---|
| **EX-01** | **HIGH** | `evaluate.py` 283–307, 340–374 | устаревший оценщик: другой бюджет и нет доменной проверки → 2036 ≠ 1977 |
| **EX-05** | **HIGH** | `benchmark.py` 205–274 | невязка фугитивности на teacher-forced метках, которые сами не равновесны (эталон p90=3.1) |
| **EX-10** | **HIGH** | `benchmark.py` 507–535 | `_solution_is_valid` смешивает сходимость Ньютона и flash (`success`) |
| **EX-11** | **HIGH** | `benchmark.py` 391–424 | причины отказов SN не классифицируются |
| **EX-18** | **HIGH** | `benchmark.py` 940–943; `lambda_ablation.py` 328–341 | карта и λ-абляция — без `max_flash_calls` → несопоставимы |
| **EX-27** | **HIGH** | `lambda_ablation.py` 144–154 | config.json абляций — нормализатор основного прогона, не реальный |
| **EX-28** | **HIGH** | `lambda_ablation.py` 328–341 | SN-старт в λ-абляции ≠ `fixed_start` |
| **EX-31** | **HIGH** | `baseline_comparison.json` | «cold» 48 % ≠ SN 8.2 % — несопоставимые протоколы |
| EX-06 | MEDIUM | `benchmark.py` 195–202 | точки «вне 2p» исключаются из невязки — оптимистичный сдвиг |
| EX-07 | MEDIUM | 240–249 | эталон невязки — на первых 50 точках |
| EX-15, EX-16 | MEDIUM | 547–553, 684, 1618–1621 | разные статистики под именем «RTF»; forward на 32 точках |
| EX-19 | MEDIUM | 911–912 | формулировка SN на карте по домену старта ≠ перебор в `standalone_newton_task` |
| EX-22 | MEDIUM | 1706–1757 + 6 JSON | абсолютные пути `C:\Users\dima4\…` |
| EX-23 | MEDIUM | 1808–1823 vs `make_tables.py` | два генератора `ablation_table.tex`/`newton_table.tex` |
| EX-24, EX-25 | MEDIUM | `multiseed.py` 78–79; `configs/*.yaml` | подвыборка задана в трёх местах |
| EX-32 | MEDIUM | `baseline_comparison.json` | raw на 2048, Ньютон на 256 под одним заголовком |
| EX-33 | MEDIUM | `post_newton_error.json` | устаревшие 1971 в каноническом каталоге |
| EX-35 | MEDIUM | `step3_checks.json` | `domain_ok=172/198` — 13 % расхождений домена |
| EX-37, EX-38 | MEDIUM | `configs/eval.yaml`, `tables.yaml` | 800 задан в четырёх местах; emergency-budget ложен |
| EX-02, EX-03, EX-08, EX-09, EX-12, EX-13, EX-14, EX-17, EX-20, EX-21, EX-26, EX-29, EX-30, EX-34, EX-36 | LOW | — | докстринги, seed 271828, маска границы, clip, старт, копирование флагов, индекс 1, дубли, `best_epoch=35` |

**Тесты / проверки, которые нужно добавить:**
1. `test_evaluation_uses_same_budget`: `evaluate.py` и `benchmark.py` на одной сети и тесте
   дают **одинаковое** число сошедшихся (сейчас 2036 vs 1977).
2. `test_solution_is_valid_separates_causes`: различать `flash_failed`, `wrong_domain`,
   `residual_above_tol`.
3. `test_fugacity_residual_self_consistent`: считать невязку при составах из `flash` в
   предсказанной точке; эталон `residual_at_exact_solution` — на **всей** 2p-выборке.
4. `test_same_solver_budget_everywhere`: `max_flash_calls` берётся из одного места (конфиг),
   карта/λ/SN/NN используют его.
5. `test_no_absolute_paths_in_results`: регексп по всем `runs/*.json` — нет `C:\\`.
6. `test_cold_vs_sn_same_protocol`: `baseline_comparison.cold` совпадает с
   `benchmark.standalone_newton` на той же подвыборке.
7. `test_single_table_generator`: `benchmark.py` не пишет таблицы, которые пишет
   `make_tables.py`.
