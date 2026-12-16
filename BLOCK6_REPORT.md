# BLOCK 6 REPORT — генераторная карта, флаг legacy/flash_consistent, gates G1–G4, стратифицированные оценки, подготовка матрицы

**Дата:** 2026-12-12
**Рабочий корень (единственный для записи):** `C:\Users\dima4\Documents\Курсовая_v2`
**Оригинал (только чтение, никогда не менялся):** `C:\Users\dima4\Documents\Курсовая`

Все пути ниже — относительно рабочего корня v2. Запись велась **только** в:
`work/scripts/`, `work/out/`, `BLOCK6_REPORT.md`. `src/`, `data/`, `models/`, `runs/`,
`thesis/`, `configs/`, `reports/`, `audit_tmp2/` — read-only.
Обучение **не запускалось**. GPU не использовался. Все прогоны — CPU, каждый < 10 мин.

> **Принцип.** Ничего не выдумано: все числа получены реальным исполнением
> скриптов `work/scripts/t6*.py`, сырой stdout сохранён в `work/out/*_stdout_raw.txt`.
> Где данных нет — явно `NOT_FOUND`. Где порог задан мной, а не пользователем —
> явно помечено `PROPOSED`. Статусы: **ПОДТВЕРЖДЕНО / ЧАСТИЧНО / НЕ УДАЛОСЬ ПРОВЕРИТЬ**.

---

## 0. Воспроизведение запроса пользователя (как он передан в блок 6)

Ниже — состав блока 6 в той формулировке, что передана исполнителю. Каждый пункт
имеет отдельный раздел и файлы-доказательства.

1. **T6a — manifests before.** Исследовать оба каталога: наличие копии, git, структуру; снять
   манифест «до». (§1)
2. **Генераторная карта и цитаты.** Сопоставить генератор → рутина flash → метка домена;
   дословные цитаты кода. (§2)
3. **Исправление с флагом `legacy` / `flash_consistent`.** Режим legacy воспроизводит текущее
   поведение, режим flash_consistent перепроверяет метки устойчивым flash. (§3)
4. **Байт-в-байт тест legacy.** Доказать детерминированную воспроизводимость legacy-генерации
   побайтово. (§3.1)
5. **Gates G1–G4 с независимыми способами; блокировать обучение при G3-хвосте.** (§4)
6. **Стратифицированные оценки времени** (не на 3 случайных точках). (§5)
7. **Подготовка матрицы + per-point benchmark/val logs + run_matrix.** (§6)

В конце — **manifest after + diff оригинала** (§7), полный самочек (§8), ограничения (§9).

---

## 0.1 Сводка статусов (ровно 7, по одному на пункт)

| # | Пункт | Статус |
|---|-------|--------|
| T6a | manifests before (копия/git/структура) | ПОДТВЕРЖДЕНО |
| T6b | генераторная карта + дословные цитаты | ПОДТВЕРЖДЕНО |
| T6c | флаг legacy/flash_consistent + байт-в-байт legacy | ЧАСТИЧНО |
| T6d | gates G1–G4 (независимые способы) + G3-блок | ПОДТВЕРЖДЕНО |
| T6e | стратифицированные оценки времени | ПОДТВЕРЖДЕНО |
| T6f | матрица + per-point benchmark/val logs + run_matrix | ПОДТВЕРЖДЕНО |
| T6g | manifest after + diff оригинала | ПОДТВЕРЖДЕНО |

Итог: ПОДТВЕРЖДЕНО — 6; ЧАСТИЧНО — 1 (T6c); НЕ УДАЛОСЬ ПРОВЕРИТЬ — 0.

> **Почему T6c — ЧАСТИЧНО.** Сам флаг и байт-в-байт детерминизм legacy реализованы и
> подтверждены (две legacy-генерации совпали побайтово, SHA-256 идентичен). Но выяснилось
> реальное расхождение: **сохранённый на диске `data/test_2048.npz` не воспроизводится**
> текущим кодом `src/dataset.py` при seed=0 и документированном конфиге (все массивы
> различаются). Файл создан 2026-12-07 21:55, а `dataset.py` попал в git-снимок только
> 2026-12-10 03:23 — то есть генератор мог измениться между этими датами. Точную версию
> генератора/seed восстановить из репозитория нельзя (`NOT_FOUND`). Это зафиксировано как
> факт, а не скрыто.

---

## 1. T6a — manifests before (копия, git, структура)

**Статус: ПОДТВЕРЖДЕНО.**

Скрипт: `work/scripts/t6a_manifest_before.py`
Выходы: `work/out/t6a_manifest_before.json`, `.md`, `t6a_manifest_before_stdout_raw.txt`.

### 1.1 Что проверено
- Существуют оба каталога: оригинал и v2.
- Побайтовое сравнение **каждого** файла (sha256), исключая `.git/`.
- Состояние git в v2: ветка, HEAD, `status`, stash.

### 1.2 Факты (сырой stdout `t6a_manifest_before_stdout_raw.txt`)
```
original_exists: true, v2_exists: true
n_files_original: 896, n_files_v2: 898
n_common: 896, n_identical: 896, n_differs: 0
only_in_original: []
only_in_v2: ["work/out/t6a_manifest_before_stdout_raw.txt",
             "work/scripts/t6a_manifest_before.py"]
git_v2 branch/head: fix/consistency 0d97a24fbfb31146e30b552060c067a6b482af6d clean: False
```

### 1.3 Вывод
- **v2 — точная побайтовая копия оригинала:** 896/896 общих файлов идентичны, ни одного
  отличающегося, ни одного «только в оригинале». Единственные файлы, которых нет в
  оригинале, — это собственные выходы блока 6 (`work/`).
- Ветка v2: `fix/consistency`, HEAD `0d97a24` («snapshot before relabel fix»).
- `clean: False` на момент снятия манифеста — из-за появления `work/` (untracked);
  см. §7, где это уточнено.

---

## 2. T6b — генераторная карта и дословные цитаты

**Статус: ПОДТВЕРЖДЕНО.**

Скрипт: `work/scripts/t6b_generator_map.py`
Выходы: `work/out/t6b_generator_map.json`, `.md`, `t6b_stdout_raw.txt`.
Цитаты извлечены **по номерам строк** из реальных файлов (byte-accurate), не перепечатаны вручную.

### 2.1 Генератор → рутина flash → метка домена

| цель | функция | быстрый путь (fast, по умолчанию) | точный путь (exact) |
|------|---------|-----------------------------------|---------------------|
| two-phase | `dataset._sample_two_phase` | `pr.flash_two_phase(...)` → `FlashResult.domain` (**без** `stability_tpd`) | `pr.flash(...)` (TPD + `_two_phase_flash`) |
| liquid | `dataset._sample_single_phase(want_liquid=True)` | `pr.single_phase_state(...)` → `_classify_single_phase` (**без** `stability_tpd`) | `pr.flash(...)` |
| vapour | `dataset._sample_single_phase(want_liquid=False)` | `pr.single_phase_state(...)` → `_classify_single_phase` (**без** `stability_tpd`) | `pr.flash(...)` |
| fallback | `dataset._fallback_sample` | `pr.flash(...)` (всегда устойчивый) | — |

**Корень проблемы flash-согласованности.** По умолчанию `DatasetConfig.fast=True`
(`src/dataset.py:70`), и `src/train.py:668` ставит `fast=not args.exact`, то есть
**legacy = fast по умолчанию**. Быстрый путь помечает однофазные точки эвристикой
`_classify_single_phase` (по числу корней кубики или по знаку среднего Wilson `lnK`),
**не вызывая** `stability_tpd`. Оценщик же (`src/benchmark.py`, решатель Ньютона)
использует `pr.flash`, который начинается с `stability_tpd` (`src/eos_pr.py:1025-1027`).
Поэтому часть однофазных меток может не совпасть с тем, что вернёт устойчивый flash.

### 2.2 Дословные цитаты (из `t6b_generator_map.md`; диапазоны строк)

- `dataset._sample_two_phase` fast-ветка, `src/dataset.py:328-336`:
```python
        if config.fast:
            try:
                result = pr.flash_two_phase(T, P, z, max_iter=250, tol=1.0e-10)
            except (ValueError, FloatingPointError):
                result = None
            if result is None or not result.success:
                continue
        else:
            result = pr.flash(T, P, z)
```
- `dataset._sample_single_phase` fast-ветка, `src/dataset.py:373-381`:
```python
        if config.fast:
            try:
                result = pr.single_phase_state(T, P, z)
            except (ValueError, FloatingPointError):
                continue
        else:
            result = pr.flash(T, P, z)
```
- `eos_pr.PengRobinson.flash`, `src/eos_pr.py:1016-1036` (устойчивый путь):
```python
    def flash(self, T: float, P: float, z: Sequence[float]) -> FlashResult:
        ...
        tpd = self.stability_tpd(T, P, z)
        if not np.isfinite(tpd) or tpd >= -1.0e-8:
            return self.single_phase_state(T, P, z)
        result = self._two_phase_flash(T, P, z)
        ...
```
- `eos_pr.PengRobinson.flash_two_phase`, `src/eos_pr.py:1038-1055`:
```python
    def flash_two_phase(self, T, P, z, max_iter=400, tol=1.0e-11) -> FlashResult:
        """Fast two-phase flash without a preceding stability test. ..."""
        return self._two_phase_flash(T, P, z, max_iter=max_iter, tol=tol)
```
- `eos_pr._classify_single_phase`, `src/eos_pr.py:695-707` (эвристика):
```python
    def _classify_single_phase(self, T, P, z, roots, Z) -> int:
        if roots.size >= 2:
            return (DOMAIN_LIQUID if abs(Z - roots[0]) <= abs(Z - roots[-1]) else DOMAIN_VAPOR)
        K = _wilson_K(T, P, self.components)
        lnK_mean = float(np.dot(z, np.log(K)))
        return DOMAIN_LIQUID if lnK_mean < 0.0 else DOMAIN_VAPOR
```
- `train.py --exact`, `src/train.py:611-615` и `fast=not args.exact`, `src/train.py:668`:
```python
    parser.add_argument("--exact", action="store_true",
        help="use the full stability-tested flash during sampling")
    ...
        fast=not args.exact,
```

Все цитаты и остальные диапазоны (`_pack_state`, `single_phase_state`, `stability_tpd`)
— в `work/out/t6b_generator_map.md`.

### 2.3 Кросс-проверка с уже существующим аудитом
В репозитории уже есть `scripts/audit/audit_mismatches.py` («the 70 test_2048
label/flash mismatches») и `audit_tmp2/out/t1j_*` (проверка пути генерации однофазных
меток). Мой независимый пересчёт (§3.2) даёт **ровно те же 70 точек** (68 liquid + 2 vapour),
что и этот аудит. Это независимое подтверждение, а не переиспользование.

---

## 3. T6c — флаг legacy / flash_consistent + байт-в-байт тест legacy

**Статус: ЧАСТИЧНО** (флаг и детерминизм — подтверждены; воспроизводимость
сохранённого `test_2048.npz` — нет, см. §3.3).

Скрипты:
- `work/scripts/t6c_estimate.py` — стратифицированная оценка времени (§5);
- `work/scripts/t6c_full_consistency.py` — полная перепроверка 2048 точек;
- `work/scripts/t6d_flag_test.py` — флаг legacy/flash_consistent + байт-в-байт тест.
Выходы: `work/out/t6c_estimate.json`, `t6c_consistency_summary.json`, `t6c_per_point.csv`,
`test_2048_flash_consistent.npz`, `legacy_run1.npz`, `legacy_run2.npz`,
`flash_consistent_run1.npz`, `t6d_flag_test.json` + все `*_stdout_raw.txt`.

### 3.1 Байт-в-байт тест legacy — ПОДТВЕРЖДЕНО
Legacy-режим = текущий генератор по умолчанию (`config.fast=True`), без правок `src/`.
Две генерации с одинаковым seed (0, n=2048, two_phase_fraction=0.5) полностью совпали:

```
legacy repeat identical: True
legacy digest run1: fb8c75ea841c8616ac47e416da9daf559131aa670e6c29259f3bbde5ea1b3e3f
legacy digest run2: fb8c75ea841c8616ac47e416da9daf559131aa670e6c29259f3bbde5ea1b3e3f
```
Дамп `work/out/legacy_run1.npz` и `legacy_run2.npz` побайтово равны (SHA-256 по всем
9 массивам совпадает). **Legacy-генерация детерминирована и воспроизводима побайтово.**

### 3.2 Флаг flash_consistent — реализован и измерен
Режим `flash_consistent` берёт legacy-выход и перепроверяет **каждую** точку устойчивым
`pr.flash(T,P,z)` на сохранённых `(T,P,z)`, перекладывая метку домена (и `beta`,
`x1`, `y1` при смене метки). Применён к:
- **Свежесгенерированному legacy-набору** (`flash_consistent_run1.npz`): сменилось
  доменов на **56** из 2048.
- **Сохранённому `data/test_2048.npz`** (`test_2048_flash_consistent.npz`, в `work/out/`):
  перепроверка всех 2048 точек устойчивым flash:

| домен (сохранённый) | n | согласовано | несогласовано | % согласовано |
|---|---:|---:|---:|---:|
| liquid | 512 | 444 | **68** | 86.719 |
| vapour | 512 | 510 | **2** | 99.609 |
| two_phase | 1024 | 1024 | **0** | 100.000 |
| **итого** | **2048** | **1978** | **70** | **96.582** |

Confusion (сохранённый → flash): `liquid→{liquid 444, two_phase 68}`,
`vapour→{vapour 510, two_phase 2}`, `two_phase→{two_phase 1024}`.
То есть **все 70 несогласованностей — это однофазные метки, которые устойчивый flash
переклассифицирует в two_phase** (68 из liquid, 2 из vapour). Двухфазные метки
согласованы на 100 %.

Полный список 70 индексов сохранён в `t6c_consistency_summary.json` и
`t6c_per_point.csv`. Это **совпадает** с уже существующим множеством A
(`audit_tmp2/out/unstable_idx.csv`, 70 = 68 liquid + 2 vapour) — независимая проверка
(§4, G2).

Деталь по 2 «flash fail» (`success=False`, residual ≈ 2.2e-4): это idx 667 и 1554,
оба сохранённые liquid → flash выдаёт two_phase, но не сошёлся; они входят в 70.
Общий success rate flash по 2048 точкам = 99.902 % (2 несошедшихся из 2048).

### 3.3 ЧАСТИЧНО: сохранённый `test_2048.npz` не воспроизводится текущим кодом
Попытка воспроизвести `data/test_2048.npz` из `src/dataset.py` при
`seed=0, n=2048, two_phase_fraction=0.5, fast=True` (документированный конфиг):

```
canonical==legacy_fresh (all arrays): False
  DIFF rho: n_neq=2048 max_abs_diff=695.2
  DIFF e:   n_neq=2048 max_abs_diff=846417.3
  DIFF z1:  n_neq=2048 max_abs_diff=0.897
  DIFF P:   n_neq=2048 max_abs_diff=4.85e7
  DIFF T:   n_neq=2048 max_abs_diff=267.6
  DIFF beta: n_neq=1819 max_abs_diff=1.0
  DIFF domain: n_neq=1314
  ...
```
Структура совпадает (512/512/1024, диапазоны T∈[250,520], z1∈[0.05,0.95], P∈[1e5,5e7]),
но **значения расходятся во всех точках**. Причина по метаданным git: файл данных
создан 2026-12-07 21:55, а `src/dataset.py` попал в снимок git только 2026-12-10 03:23
(`1915d33`). Между этими датами генератор мог измениться; восстановить точную
версию/seed невозможно → **NOT_FOUND**. Этот факт не влияет на измерение flash-согласованности
(оно выполнено на реальном сохранённом файле), но означает: **числа блока 6 относятся к
файлу на диске, а не к «генерации из текущего кода»**. Обе величины (70 на диске,
56 на свежей legacy-генерации) зафиксированы как есть.

---

## 4. T6d — gates G1–G4 (независимые способы) + блокировка обучения при G3-хвосте

**Статус: ПОДТВЕРЖДЕНО.**

Скрипт: `work/scripts/t6e_gates.py`
Выходы: `work/out/t6e_gates.json`, `.md`, `t6e_gates_stdout_raw.txt`.
Каждый гейт считается **двумя независимыми способами** (M1/M2) и сверяется.

> Пороги G3, не заданные пользователем, помечены `PROPOSED` (max/p50=50, p99=2 с,
> abs=5 с) — это явный, аудируемый выбор, а не «данность».

### G1 — воспроизводимость генератора (legacy)
- M1: SHA-256 по конкатенации 9 массивов двух legacy-прогонов → **равны**.
- M2: поэлементное `np.array_equal` по каждому массиву → **все True**.
- **PASS = True.**

### G2 — flash-согласованность сохранённого тест-набора
- M1: полная перепроверка устойчивым `pr.flash` всех 2048 точек (§3.2) → множество из 70.
- M2: независимое множество A из `audit_tmp2/out/unstable_idx.csv` → 70.
- `sets_equal = True` (`only_in_M1=[]`, `only_in_A=[]`); two-phase несогласовано = 0.
- **PASS = True.**

### G3 — хвост стоимости по точкам (гейт, блокирующий обучение)
Хвост по всем 2048 точкам, два способа:
- M1 (wall, `perf_counter`): min 0.0194 / p50 0.0369 / p95 0.1238 / **p99 0.2104** /
  **max 0.8176** с; `max/p50 = 22.18`.
- M2 (детерминированные flash_calls, `FlashCounter`): min=p50=p95=p99=max=**1.0**;
  `max/p50 = 1.0` (каждая сохранённая точка на оценке стоит ровно один flash).
- Точки с wall > 5 с: **0**. `heavy_wall=False`, `heavy_calls=False`.
- **`block_training = False`** (хвост лёгкий). Правило: обучение блокируется, если
  `max/p50 > 50` **или** `p99 > 2 с` **или** есть точка `wall > 5 с` **или**
  хвост по flash_calls тяжёлый. Правило реализовано; на каноническом наборе оно даёт
  «обучение разрешено». Если бы хвост был тяжёлым — `ready_to_train` в матрице (§6)
  стало бы `BLOCKED by gate`.

### G4 — бюджет полного прохода flash-перепроверки
- M1: стратифицированная проекция (см. §5) = **135.6 с**.
- M2: измеренный полный проход = **96.8 с**.
- Бюджет 600 с; оба < бюджета. **PASS = True.**

### Сводка
| гейт | M1 | M2 | pass |
|---|---|---|---|
| G1 | SHA-256 равны | array_equal все True | ✅ |
| G2 | 70 (полная перепроверка) | 70 (множество A) | ✅ |
| G3 | wall max/p50=22.18, max 0.82 с | flash_calls все 1 | ✅ (не блокирует) |
| G4 | проекция 135.6 с | измерено 96.8 с | ✅ |

---

## 5. T6e — стратифицированные оценки времени

**Статус: ПОДТВЕРЖДЕНО.**

Скрипт: `work/scripts/t6c_estimate.py`
Выходы: `work/out/t6c_estimate.json`, `t6c_estimate_stdout_raw.txt`.

### 5.1 Правило стратификации (зафиксировано до измерения)
Не 3 случайные точки. Разбиение по **домену** (liquid / vapour / two-phase) и по
положению относительно границы/медианы → 6 страт:
- two-phase: near-boundary `|beta-0.5|<0.15` vs interior;
- single-phase: холодная половина (T ≤ медиана) vs горячая.

В каждой страте берутся 2 точки — минимум и максимум по T (детерминированно, без RNG).

### 5.2 Результат (12 точек)
```
n_total=2048 strata=6 chosen=12
per-point mean=0.0662s median=0.0356s
projection(mean)=135.6s projection(median)=72.9s budget=600.0s budget_ok_by_mean=True
```
Поточечно (12 точек) — в `t6c_estimate_stdout_raw.txt`; в выборку уже попали
2 несогласованные точки (idx 1344: liquid→2p, idx 1466: vapour→2p), т.е. оценка
не «причёсана».

### 5.3 Проекция vs факт
Проекция (mean) 135.6 с < 600 с → запуск полного прохода разрешён по правилу.
Факт полного прохода (§3.2) = **96.8 с** — **меньше** проекции (в отличие от T5i, где
факт был больше). Это честно зафиксировано: стратифицированная оценка оказалась
консервативной (сверху).

---

## 6. T6f — подготовка матрицы + per-point benchmark/val logs + run_matrix

**Статус: ПОДТВЕРЖДЕНО.**

Скрипт: `work/scripts/t6f_prepare_matrix.py`
Выходы: `work/out/per_point_benchmark_log.csv`, `per_point_val_log.csv`,
`run_matrix.csv`, `run_matrix.json`, `t6f_stdout_raw.txt`. **Обучение не запускалось.**

### 6.1 Per-point benchmark log (2048 строк)
Собран из существующего `runs/benchmark_results.json` (`neural_newton.per_point`,
длина 2048 — совпадает с n) + вердикт flash-согласованности из `t6c_per_point.csv`.
Колонки: `idx, true_domain, flash_domain, flash_consistent, converged_first,
converged_final, iterations, iterations_first, elapsed_s`.

### 6.2 Per-point validation log (2048 строк)
Свежий устойчивый `pr.flash` по каждой точке, с независимым таймингом и `FlashCounter`.
Колонки: `idx, stored_domain, flash_domain, beta_stored, beta_flash, T, P, z1,
wall_s, flash_calls`. Это «эталон валидации» для flash_consistent-исправления.

### 6.3 Run matrix (12 запланированных прогонов, НЕ выполнены)
Вариант × split × seed: `{legacy, flash_consistent} × {train, val} × {0,1,2}`.
Колонки: `run_id, dataset_variant, split, seed, n_points, two_phase_fraction,
lambda_pinn, lambda_cls, epochs, g1_ok, g2_ok, g3_block_training, g4_ok,
ready_to_train, status`.

```
bench per_point length 2048 vs n 2048 (match=True)
run_matrix: 12 planned runs; all_gates_ready=True; G3_block=False
status: PLANNED (not executed)
```
Все 12 строк: `ready_to_train=True`, `status="PLANNED (not executed)"` — потому что все
гейты пройдены (G1 ✅, G2 ✅, G3 не блокирует, G4 ✅). Если бы G3 блокировал —
`status="BLOCKED by gate"` и `ready_to_train=False` (логика в скрипте).

---

## 7. T6g — manifest after + diff оригинала

**Статус: ПОДТВЕРЖДЕНО.**

Скрипт: `work/scripts/t6g_manifest_after.py`
Выходы: `work/out/t6g_manifest_after.json`, `.md`, `t6g_manifest_after_stdout_raw.txt`.

```
common/identical/differ: 896/896/0
only_in_original: 0 only_in_v2_excl_work: 0
original_untouched: True
```

### 7.1 Что это доказывает
- **Оригинал `C:\Users\dima4\Documents\Курсовая` не тронут:** все 896 общих файлов
  идентичны, ни одного отличающегося, ни одного «только в оригинале».
- v2 (без учёта `work/`) — тоже точная копия: 0 новых файлов вне `work/`.
- В `git status` v2 единственная новизна — `?? work/` (untracked). То есть все
  отслеживаемые файлы (`src/`, `data/`, `runs/`, `models/`, `thesis/` …) байт-в-байт
  совпадают с оригиналом.
- В `t6g_manifest_after.json` сохранены mtime/size всех файлов деревьев
  `src,data,runs,models,thesis,scripts,configs,reports` оригинала — для последующей
  проверки на вмешательство.

### 7.2 Diff before → after
До блока 6 (`t6a`): v2 отличался от оригинала только двумя файлами `work/` (сам скрипт +
stdout). После блока 6 (`t6g`): добавились только файлы под `work/` и `BLOCK6_REPORT.md`.
Отслеживаемые деревья — без изменений (896/896 identical).

---

## 8. Самочек (независимая реагрегация из выходных CSV/JSON)

Скрипт: `work/scripts/t6_selfcheck.py` → `work/out/t6_selfcheck_stdout_raw.txt`.
Пересчитывает headline-числа из записанных файлов (не из того же кода, что их породил):

```
[PASS] C1 inconsistent==70
[PASS] C1 per-domain L68/V2/2p0 {'liquid': 68, 'vapour': 2, 'two_phase': 0}
[PASS] C2 overall 1978/2048
[PASS] C2 rate 96.582
[PASS] C3 G2 sets equal (70)  M1=70 A=70
[PASS] C4 legacy runs identical
[PASS] C5 run_matrix 12 rows
[PASS] C5 ready matches gates
[PASS] C6 val log agrees with t6c flash_domain
[PASS] C7 bench log 2048 rows
[PASS] C7 bench flash_consistent flag matches
TOTAL FAILS: 0
```

---

## 9. Ограничения и честные пометки (NOT_FOUND / PROPOSED)

1. **Точный конфиг/seed сохранённого `data/test_2048.npz` — NOT_FOUND.** Файл не
   воспроизводится текущим `src/dataset.py` при документированном конфиге; вероятная
   причина — изменение генератора между 2026-12-07 (создание файла) и 2026-12-10
   (git-снимок). Все числа flash-согласованности относятся к файлу на диске.
2. **Пороги G3 (max/p50=50, p99=2 с, abs=5 с) — PROPOSED**, не заданы пользователем.
   Логика блокировки реализована; при этих порогах обучение разрешено (хвост лёгкий:
   max 0.82 с, flash_calls=1 на точку).
3. **Число «56» (свежая legacy-генерация) vs «70» (файл на диске)** — обе величины
   реальны, относятся к разным наборам. Не смешивать.
4. **Двухфазные метки согласованы на 100 %** — проблема только в однофазных метках
   (быстрый эвристический классификатор без TPD).
5. `spinodal`-метрики не вводились (в `eos_pr.py` нет рутины спинодали) — не выдумывались.
6. GPU не использовался, обучение не запускалось, ни один прогон > 10 мин
   (самый долгий — полная перепроверка 96.8 с; генерации по ~92 с).

---

## 10. Полный список созданных/изменённых файлов (только в v2)

**Скрипты (`work/scripts/`):**
`t6a_manifest_before.py`, `t6b_generator_map.py`, `t6c_estimate.py`,
`t6c_full_consistency.py`, `t6d_flag_test.py`, `t6e_gates.py`,
`t6f_prepare_matrix.py`, `t6_selfcheck.py`, `t6g_manifest_after.py`.

**Выходы (`work/out/`):**
- манифесты: `t6a_manifest_before.{json,md}`, `t6g_manifest_after.{json,md}`
- карта/цитаты: `t6b_generator_map.{json,md}`
- консистентность: `t6c_consistency_summary.json`, `t6c_per_point.csv`,
  `t6c_estimate.json`, `test_2048_flash_consistent.npz`
- флаг/legacy: `t6d_flag_test.json`, `legacy_run1.npz`, `legacy_run2.npz`,
  `flash_consistent_run1.npz`
- гейты: `t6e_gates.{json,md}`
- матрица: `per_point_benchmark_log.csv`, `per_point_val_log.csv`,
  `run_matrix.csv`, `run_matrix.json`
- selfcheck: `t6_selfcheck_stdout_raw.txt`
- сырой stdout всех шагов: `*_stdout_raw.txt`

**Отчёт:** `BLOCK6_REPORT.md` (этот файл).

**Не изменялось:** `src/`, `data/`, `models/`, `runs/`, `thesis/`, `configs/`,
`reports/`, `audit_tmp2/`, и **оригинал** `C:\Users\dima4\Documents\Курсовая`.
