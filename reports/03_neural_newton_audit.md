# 03 — Аудит Neural-Newton решателя `src/neural_newton.py`

**Объект:** `src/neural_newton.py` (416 строк) — обёртка над обратными задачами
`eos_pr.PengRobinson` (`invert_single_phase`, `invert_two_phase`, `invert_two_phase_pt`,
`newton_seed`), которая уточняет старт Ньютона, предсказанный сетью, и ведёт учёт
детерминированного бюджета (`FlashCounter`, `max_flash_calls`, `max_inner_iter`).
Вспомогательно проверены `src/eos_pr.py` (`flash` 1016–1036, `_two_phase_flash` 787–876,
`forward_two_phase` 1064–1095, `temperature_for_beta` 1113–1170, `invert_*` 1360–1731,
`FlashCounter` 74–105, `_check_deadline` 402–418) и внешняя валидация
`src/benchmark.py` (`_solution_is_valid` 507–535, `neural_newton_task` 470–504,
`standalone_newton_task` 352–467).

**Метод:** построчное чтение + вызов `refine_point` на контрольных задачах
(2 однофазные, 1 двухфазная точка при T=400 K, P=50 бар, z₁=0.7; 6 сценариев старта) +
сверка с кодом вызывающей стороны. Скрипты запускались из `%TEMP%\opencode`; **исходные
файлы проекта не изменялись, модели не переобучались.**

---

## 0. Общий вывод

- **Положительно.** Модуль не зависит от PyTorch (важно для `ProcessPoolExecutor`),
  каждый воркер держит собственный экземпляр `PengRobinson` (`_worker_model`, 71–76);
  бюджет flash-вызовов (`cap_for`, 225–238) — настоящий детерминированный предел,
  а не wall-clock; на контрольных задачах корректный старт сходится за 2 итерации
  и 102 flash-вызова с невязкой 2.2·10⁻¹³; бит-в-бит детерминизм подтверждён
  `results/determinism/determinism.json` (отчёт `fix_consistency_final.md`, §1).
- **Главная системная проблема — «успех» здесь означает только невязку `(ρ,e)`.**
  Ни одна ветка `refine_point` не проверяет, что найденное состояние лежит в том
  фазовом домене, который требуется (и не сверяет его с `predicted_domain`).
  Валидация домена вынесена в `benchmark._solution_is_valid`, то есть **вне решателя**.
  Прямое следствие в коде: двухфазная точка, отнесённая сетью к однофазным
  (`predicted_domain=0`), решается `invert_single_phase` и **помечается `converged=True`
  в двухфазном состоянии** с `beta=nan` (сценарий C, §2) — классификатор домена
  не влияет на исход уточнения вообще.
- **Бюджет «спасает» в неправильную сторону.** Когда `(P,β)`-ветка зависает в
  однофазном старте (сценарий B), из 800 flash-единиц тратится 513 на первые две попытки,
  и на reseed остаётся всего 287; точка возвращается как `flash_limit` без всякого
  состояния. Тот же механизм даёт `flash_limit_points=1` в основном прогоне.
- **Заявленный предохранитель не существует.** `emergency_hits` всегда 0 не потому,
  что предохранитель «не срабатывает», а потому что `_check_deadline` в `eos_pr.py`
  не вызывается ни разу; параметр `budget`/`time_budget` ни на что не влияет
  (см. TN-* в отчёте 01, здесь — NN-06).
- **Сверх контекста (новое):** в однофазной ветке (289–300) не передаётся
  `time_budget`, и `max_flash_calls` взят как `cap_for(1.0)` (100 % бюджета), хотя
  комментарий модуля обещает 60/35/50; `_clip_guess` расширяет старт до T∈[50,1500] K
  и P∈[10²,10⁹] Па, но `invert_two_phase` не ограничивает β-параметр и не отбраковывает
  старт до первого дорогого вычисления; `result.domain` для `(P,β)`-формулировки
  **всегда** `DOMAIN_TWO_PHASE` (зашит в `eos_pr.py:1730`), а для однофазной —
  результат отдельного `flash` (1540), то есть разные ветки дают домен разной надёжности;
  `refine_batch` при `workers>1` маскирует падение пула и молча переходит в serial,
  но `flash_limit` в общем `stop_reason` точки **перезаписывается** `converged`
  при любой успешной попытке (305–307), так что частичный бюджетный обрыв не виден.

---

## 1. Контрольные сценарии (проверено)

Точка: `pr.flash(400 K, 50 бар, z=[0.7, 0.3])` → domain=2, ρ=…, β=0.7073.

| # | predicted_domain | Старт | Результат | Вывод |
|---|---|---|---|---|
| A | 2 | точный (P,T,β) | converged, res=2.2e-13, 2 ит., 102 fl | эталон ок |
| B | 2 | однофазный старт (30 МПа, 250 K) | **fail**, `flash_limit`, 513 fl, `P=nan` | бюджет съеден первой веткой (NN-03) |
| C | **0** | однофазный старт | **converged**, domain=2, **β=nan**, 9 ит. | домен не проверяется (NN-01) |
| D | 2 | β=0.99, (1.2 МПа, 330 K) | converged, fallback=`pt`, 6 ит., 513 fl | retry работает (ок) |
| E | 2 | NaN-старт | fail, `iteration_limit` | `_clip_guess` не помог — старт (10⁵,400) тоже плох |
| F | 0 (жидкость) | двухфазный старт | converged, domain=0 | `invert_single_phase` ушёл в жидкость |

Сценарий C воспроизводит **смену ветки**: предсказанный класс 0, найденный домен 2 —
и модуль возвращает `converged=True`. Снаружи это ловит только
`benchmark._solution_is_valid` (benchmark.py:479–499). Другой реальный
вызывающий — `src/evaluate.py:283–306` — зовёт `refine_batch` **без** всякой
доменной валидации и считает `converged` по `r["converged"]` (evaluate.py:309),
поэтому в `runs/evaluation_report.json` (устаревший, 2036/2048 от 08.12.2026)
двухфазные точки, решённые через однофазную ветку, засчитаны как успешные
(с `beta=nan`).

---

## 2. Дефекты

### NN-01 — «Успех» без проверки фазового домена; `predicted_domain` влияет на ветку, но не на результат

**Критичность:** CRITICAL
**Место:** `src/neural_newton.py:265–310` (`refine_point`); фактические
`eos_pr.py:1540` (`invert_single_phase` возвращает `domain=flash(...)`, но `converged`
от него не зависит), `eos_pr.py:1471, 1730` (`invert_two_phase*` возвращают
`domain=DOMAIN_TWO_PHASE` **безусловно**); `benchmark.py:479–499`.
**Описание:** `_solved` (115–119) проверяет только `result.converged and residual < tol`.
`refine_point` возвращает `out["domain"] = int(result.domain)` и `converged=_solved(...)`,
но нигде не сравнивает `result.domain` с `predicted_domain` и не требует, чтобы
для двухфазной цели `beta` была конечной и `0<β<1`. Ветка выбирается по
`predicted_domain` (265), а в single-ветке двухфазный retry (303) при успехе
возвращает двухфазный домен — и это засчитывается как «успех однофазной» точки.
**Почему это проблема:** решение обратной задачи `F(P,T)= (ρ,e)` имеет несколько
корней (стабильный, метастабильные L/V, двухфазный). Невязка `(ρ,e)` — не
инъективная функция состояния: два различных фазовых состояния могут иметь
одинаковые `(ρ,e)` (см. TN-07 в отчёте 01). Проверка только невязки не отличает
правильный корень от ложного.
**Математическое/физическое обоснование:** в двухфазной области `e(ρ)` неоднозначна:
`e = (1−β) e_L + β e_V`, а `ρ` — по аддитивности объёмов. Существует континуум
`(P,T)` с `(ρ,e)` из неверного домена. Ньютон в ветви `invert_single_phase`
использует `forward_single_phase` (стабильный корень кубики), который в
двухфазной области даёт **метастабильную** ветвь — так что сходимость туда —
закономерность, а не случайность.
**Влияние на результаты:** в `runs/benchmark_results.json` NN-точки
`converged_first=1948` и `converged_final=1977` **после** внешнего фильтра
`_solution_is_valid`. Если фильтр снять (или использовать `refine_point` напрямую,
как в `evaluate.py:304`), счётчики вырастут — из известной бухгалтерии уже видно
22 двухфазных точки с κ-исключением, из них 15 — «выход сети вне двухфазной
области» (fix_consistency_final §2.2); эти 15 и есть кандидаты на NN-01.
`f_div^1=4.88 %`, `f_div^2=3.47 %` (а также λ-абляция `f^1=4.88…5.71 %`) целиком
зависят от внешнего фильтра — в самом решателе «конвергенции» без домена нет.
В сетке 31×31 тот же фильтр даёт `nn_f_div_percent=8.64 %` (83 из 961); без
фильтра доля «успехов» была бы выше. Устаревший `runs/evaluation_report.json`
(2036/2048) не имеет этого фильтра — именно поэтому его число больше (часть
разницы может быть этим дефектом, часть — другим протоколом).
**Как исправить:** добавить в `refine_point` финальную доменную валидацию:
```python
def _domain_ok(result, predicted_domain, tol) -> bool:
    if not result.converged or result.residual >= tol: return False
    if result.domain == DOMAIN_TWO_PHASE:
        return result.beta is not None and math.isfinite(result.beta) \
               and 1e-6 < result.beta < 1-1e-6
    return result.beta is None and result.domain in (0, 1)
```
и либо (а) проваливать результат, если `result.domain != predicted_domain`
(строгий протокол), либо (б) перезапускать ветку по `result.domain`, а не по
`predicted_domain`, записывая оба поля (`predicted_domain`, `solved_domain`) в
возвращаемый dict. В `InversionResult` добавить `domain_checked: bool`.
**Тесты:** `test_refine_point_single_branch_two_phase_target_reports_domain_mismatch`
(сценарий C: `predicted_domain=0`, истина — двухфазная → `converged=False` или
`solved_domain != predicted_domain`); `test_refine_point_two_phase_requires_finite_beta`;
`test_refine_point_never_returns_converged_with_nan_beta`.

---

### NN-02 — `_better` принимает несходившийся результат с residual < 0.1·tol как «лучший» и **теряет** сходимость

**Критичность:** HIGH
**Место:** `src/neural_newton.py:122–141` (`_better`), использование в `keep` (245–248).
**Описание:** `_better` возвращает `True`, если `candidate.residual < 0.1*tol` даже
при `candidate.converged == False`, и `best is None`. `keep` затем заменяет
`result` таким кандидатом. После этого `_solved(result, tol)` на строке 305
(и в условиях `if not _solved(...)` на 276/279/302) **не считает** его сходившимся,
потому что `converged=False`; и при этом `residual ≈ 1e-11…1e-12`, то есть
невязка на 1–2 порядка **лучше** допуска.
**Почему это проблема:** `_better` и `_solved` используют разные критерии:
один считает `residual < 0.1·tol` «почти решённым», другой — «провалом».
В итоговом dict появляются точки с `converged=false` и `residual≈1e-12`:
флаг и невязка противоречат друг другу. Хуже: такой несходящийся кандидат
с `residual<0.1·tol` может **заменить** уже найденный сходящийся результат?
Нет — строка 135 `if _solved(candidate, tol): return True` проверяется раньше,
а `keep` вызывает `_better(candidate, result)`, так что сходящийся `result`
не перебивается несходящимся (возвращается `False` на строке 137). Но в
обратную сторону — сходящийся кандидат **всегда** перебивает несходящийся,
даже если у несходящегося невязка на порядки меньше. Итог: поле `residual`
в JSON несовместимо с `converged`.
**Математическое/физическое обоснование:** критерий сходимости должен быть
единым. Порог `0.1·tol` фактически означает «мы сошлись на 1 порядок сильнее
допуска» — это достаточное условие корректности невязки, но не отражено
в `InversionResult.converged`.
**Влияние на результаты:** часть `converged_final=1977` (и `1881` SN) может быть
недосчитана из-за таких точек. Внешний `_solution_is_valid`
(benchmark.py:535) принимает по невязке `max(dρ/ρ, de/e) < max(tol, 1e-8)` — то
есть при `tol=1e-10` порог внешней проверки фактически `1e-8`, а не `tol`:
внешний фильтр **ослабляет** невязку, а `_solved` — **усиливает** (берёт `tol`).
Возникает тройной набор порогов: `0.1·tol` (в `_better`), `tol` (в `_solved`),
`max(tol, 1e-8)` (в `_solution_is_valid`). Точки с `residual ∈ (tol, 1e-8)`
могут пройти внешнюю проверку по невязке, но быть отброшены флагом
`converged=false` — или наоборот, попасть в «успех» при `converged=true` от
формулировки, но с невязкой `1e-9`, если внешний фильтр ослаблен.
**Как исправить:** согласовать критерий: либо в `_better` не принимать
несходящийся результат как «лучший» (только хранить как «промежуточный» для
диагностики), либо в `_solved` добавить `or (residual < 0.1*tol and result.domain_checked)`,
но **тогда это должно быть единым правилом** и явно задокументировано
(«сходимость = residual < 0.1·tol»), и `_solved`, и `_better` должны
использовать одну функцию. Предлагаю:
```python
def _residual_ok(result, tol): return math.isfinite(result.residual) and result.residual < tol
def _solved(result, tol): return result is not None and result.converged and _residual_ok(result, tol)
```
и **удалить** `residual<0.1*tol` из `_better`.
**Тесты:** `test_better_does_not_prefer_unsolved_over_solved`; `test_solved_and_better_use_same_threshold`;
`test_converged_false_residual_below_tol_is_not_reported_as_success`.

---

### NN-03 — Двухфазная ветка тратит 60 % бюджета на `(P,β)` и до 35 % на `(P,T)` **до** проверки, лежит ли старт в двухфазной области

**Критичность:** HIGH
**Место:** `src/neural_newton.py:265–287` (`refine_point`), `225–238` (`cap_for`);
`eos_pr.py:1647–1657` (`invert_two_phase`), `1080–1094` (`forward_two_phase`),
`eos_pr.py:1097–1111` (`_beta_extended`).
**Описание:** в двухфазной ветке порядок: (1) `invert_two_phase` (P,β) — 60 %,
(2) если не решено — `invert_two_phase_pt` — 35 %, (3) только если
`not _in_two_phase(pr, P0, T0, z)` — reseed — 50 %. `_in_two_phase` (151–155)
делает один flash **после** двух дорогих попыток. Проверка «старт вне
двухфазной области» — не предусловие, а постфактум. `forward_two_phase` для
однофазного (P,β) бросает `RuntimeError` только после `temperature_for_beta`
(до 81 flash-вызова в `n_scan`), `_beta_extended` при каждом шаге сканирования
делает `_two_phase_flash` (до 160 итераций) плюс `single_phase_state`. В сценарии B
это дало 513 flash-вызовов на первые две попытки и `flash_limit` без результата.
**Почему это проблема:** детерминированный бюджет задуман как гарантия
«точка не может зациклиться», но он **тратится на доказательство, что старт
неверный**, и после этого не остаётся на reseed. Детерминизм соблюдён,
но полезность бюджета — нет.
**Математическое/физическое обоснование:** если `(P0,T0)` однофазно, то
`β(T,P0)` не определена (скачок 0→1 через `_beta_extended`), и весь
`temperature_for_beta` — поиск корня функции с разрывом: он либо находит
границу фаз, либо не находит ничего. Это заведомо бесполезная работа.
**Влияние на результаты:** `flash_limit_points=1` (0.049 %) в основном прогоне
и `flash_limit_percent=0.0488 %` в сетке 31×31 (там `refine_point` вызывается
с дефолтными лимитами: `benchmark.py:940–943` передаёт только 10 полей,
`extra` пуст → `max_flash_calls=800`, `max_inner_iter=1e6`). Точки, отнесённые
сетью к двухфазным, но со стартом в однофазной области, не решаются даже при
корректной двухфазной цели (15 из 22 κ-исключений — «выход сети вне двухфазной
области», см. fix_consistency_final §2.2). Возможно, именно эти точки попадают
в `f_div^2=3.47 %` (71 точка) и в `nn_f_div_percent=8.64 %` сетки (83 из 961).
**Как исправить:** перед веткой 1 выполнить **дешёвую** проверку старта
(один `flash(P0,T0)` — `_in_two_phase` уже есть) и, если старт вне двухфазной
области, идти сразу в reseed:
```python
if not _in_two_phase(pr, P0, T0, z):
    seed = pr.newton_seed(...)
    if seed is not None: P0, T0 = seed
```
и только потом `(P,β)`/`(P,T)`. Дополнительно: в `forward_two_phase` перед
`temperature_for_beta` вызвать `_in_two_phase` и сразу бросить `RuntimeError`
(одна flash-единица вместо 81).
**Тесты:** `test_two_phase_branch_reseeds_before_expensive_attempts` (сценарий B:
`flash_calls < 200`, `fallback="reseed"`, `converged=True`);
`test_forward_two_phase_single_phase_start_costs_one_flash`.

---

### NN-04 — `result.domain` двухфазных формулировок — константа, а не проверка

**Критичность:** MEDIUM
**Место:** `src/neural_newton.py:345` (`out["domain"] = int(result.domain)`);
`eos_pr.py:1473` и `eos_pr.py:1730` (`domain=DOMAIN_TWO_PHASE` жёстко);
`eos_pr.py:1540` (`invert_single_phase` — `flash(...).domain` без проверки `success`).
**Описание:** `InversionResult.domain` для `invert_two_phase`/`invert_two_phase_pt`
всегда `2`, независимо от того, куда сошёлся Ньютон. `refine_point` копирует это
в `out["domain"]`. Внешний код (`benchmark.neural_newton_task:479`) сравнивает
`result["domain"] == true_domain` и считает домен «правильным» — то есть для
двухфазных точек сравнение **тавтологично**, а для однофазной ветки
домен зависит от `flash` с возможным `success=False` (TN-04 в отчёте 01).
**Почему это проблема:** поле `domain` в возвращаемом dict выглядит как
проверенное, но для двухфазной ветки это константа. Диагностика «сколько
точек сошлось в неверном домене» по этому полю невозможна.
**Математическое/физическое обоснование:** домен — свойство состояния
`flash(T*,P*,z)`, а не формулировки Ньютона. Если Ньютон сошёлся на
метастабильной однофазной ветви (возможен при совпадении `(ρ,e)`), `domain`
должен отражать **фактический** фазовый анализ, а не формулировку.
**Влияние на результаты:** `domain_ok` в `runs/step3_checks.json` /
`diagnostics.json` (172/198 верных домена в self-consistency, 19/198 — неверный)
считается по `result["domain"]`, а не по `flash(P*,T*)`. Для двухфазных
точек число «верных домена» завышено; для однофазных — надёжно.
**Как исправить:** в `refine_point` после успеха пересчитать домен:
```python
final_state = pr.flash(result.T, result.P, z)
domain = int(final_state.domain)
beta = float(final_state.beta) if final_state.domain == DOMAIN_TWO_PHASE else math.nan
```
и вернуть `domain_source: "flash"`.
**Тесты:** `test_refine_point_recomputes_domain_with_flash`;
`test_inversion_result_domain_is_not_constant`.

---

### NN-05 — `_in_two_phase` проглатывает исключения и не отличает `success=False` от двухфазности

**Критичность:** MEDIUM
**Место:** `src/neural_newton.py:151–155` (`_in_two_phase`);
`eos_pr.py:1029–1036` (`flash` возвращает `success=False, domain=2`).
**Описание:**
```python
try: return pr.flash(T, P, z).domain == DOMAIN_TWO_PHASE
except Exception: return False
```
`flash` при несошедшемся двухфазном flash (TN-04 отчёта 01) возвращает
`FlashResult(success=False, domain=2)` — и `_in_two_phase` вернёт `True`,
хотя это несошедшееся состояние. `except Exception: return False` прячет
`FlashBudgetExceeded` (детерминированный обрыв) и любые ошибки EOS, так что
решение «нужен reseed или нет» принимается по ложной информации.
**Почему это проблема:** `_in_two_phase` используется в условии (279)
`if not _solved(...) and not _in_two_phase(...)`. Ложное `True` **отключает**
reseed — точка без него не решается; ложное `False` — запускает дорогой
reseed на точке, где он не нужен. `except Exception` также съедает
`FlashBudgetExceeded` (который должен был всплыть как `flash_limit`), и
тогда `stop_reason` не фиксируется — обрыв бюджета в этом месте
**неотличим** от «функция вернула False».
**Математическое/физическое обоснование:** «двухфазность» — свойство
сошедшегося flash. Невязка `success=False` означает, что фазовое равновесие
не найдено; считать такое состояние двухфазным некорректно.
**Влияние на результаты:** точки, где `_in_two_phase` ложно-True, пропускают
reseed и попадают в расхождение — часть из 71 в `f_div^2`. В сценарии B
с ошибкой EOS этот путь не проявлялся, но механизм есть.
**Как исправить:**
```python
def _in_two_phase(pr, P, T, z):
    state = pr.flash(T, P, z)          # пусть FlashBudgetExceeded всплывает
    return bool(state.success) and int(state.domain) == DOMAIN_TWO_PHASE
```
и в `refine_point` ловить `FlashBudgetExceeded` вокруг `_in_two_phase` явно.
**Тесты:** `test_in_two_phase_false_when_flash_fails`;
`test_in_two_phase_propagates_flash_budget_exceeded`.

---

### NN-06 — Заявленный CPU-предохранитель не работает: `budget`/`time_budget`/`emergency_hits` — фикция

**Критичность:** MEDIUM (документационная ложь + потеря защиты)
**Место:** `src/neural_newton.py:62–66` (`_DEFAULT_EMERGENCY_BUDGET`),
`167–169` (docstring), `213` (`budget = ...`), `255` (`time_budget=budget`),
`311–312` (`if counter.emergency_hits > 0`), `33–34` (docstring);
в ядре `eos_pr.py:402–418` (`_check_deadline` определён, но **не вызывается**),
`1393–1395`, `1643–1645` (`deadline = process_time() + budget` — передаётся,
но не используется).
**Описание:** модуль обещает: «CPU-time *emergency* fuse… must never fire in a
normal run; its firings are counted in `counter.emergency_hits`». В ядре
`_check_deadline` не вызывается ни из `temperature_for_beta`, ни из
`_two_phase_flash`, ни из `invert_*`. Параметр `deadline` в
`invert_two_phase`/`invert_two_phase_pt` вычисляется и передаётся, но
`_check_deadline(deadline, ...)` нигде не стоит. Следовательно
`counter.emergency_hits` **структурно всегда 0**, а ветка
`if counter.emergency_hits > 0: stop_reason = "emergency_fuse"` (311–312)
недостижима.
**Почему это проблема:** (а) пользователь считает, что есть страховка от
вычислительного разгона; её нет; (б) числа `emergency_hits=0` в
`benchmark_results.json` (SN и NN) **не являются измерением** — это
тождественный ноль; (в) `budget=300 s` в `benchmark.py:1520` и в задаче
`refine_point` ничего не ограничивает.
**Математическое/физическое обоснование:** детерминированный бюджет
(`max_flash_calls`) защищает от «зацикливания по количеству работы», но не
от «одного flash-вызова, который сам по себе занимает часы» (например, 81
точка сканирования × 160 итераций × scipy `root`). CPU-fuse — единственная
защита от этого класса, и она отсутствует.
**Влияние на результаты:** `emergency_hits=0` в `runs/benchmark_results.json`
(SN, NN, NN-baseline) — **артефакт**, а не факт. В курсовой нельзя писать
«emergency fuse не срабатывал»: его нет.
**Как исправить:** либо реализовать предохранитель (вызвать
`self._check_deadline(deadline, "temperature_for_beta")` в горячих циклах
`eos_pr.py` и `self._check_deadline(...)` в `invert_*`), либо убрать его из
документации и из `neural_newton` (`budget` → необязательный `None`,
`emergency_hits` → удалить или явно писать `"not_implemented": True`).
**Тесты:** `test_emergency_fuse_fires_on_cpu_runaway` (замокать
`time.process_time`); `test_emergency_hits_zero_is_not_hardcoded`.

---

### NN-07 — Однофазная ветка игнорирует бюджетную схему 60/35/50 и не передаёт `time_budget`

**Критичность:** MEDIUM
**Место:** `src/neural_newton.py:288–303` (single-ветка), `290` (`cap_for(1.0)`),
`291–294` (`invert_single_phase` без `time_budget`);
комментарий `220–222` («shares (0.60 / 0.35 / 0.50)»).
**Описание:** в двухфазной ветке доли 0.60 / 0.35 / 0.50 (`cap_for`), в
однофазной — первая попытка `cap_for(1.0)` (100 % бюджета) и retry `0.90`,
причём `invert_single_phase` **не принимает** `time_budget` (сигнатура
`eos_pr.py:1476–1485`). Документация `refine_point` (166–169) утверждает, что
«`budget` is only a CPU-time emergency fuse», а в single-ветке он вообще не
передаётся.
**Почему это проблема:** (а) фактический бюджет попыток разный для двух
веток, и точка, ошибочно отнесённая сетью к однофазным (классификатор
ошибается в 1/2048 по `diagnostics.json`, но при ошибочной метке — в ~8 %
`dataset`, отчёт 02), получает **другой** профиль затрат, чем точка,
отнесённая к двухфазным; (б) `time_budget` не согласован между ветками,
что делает RTF/время несравнимыми; (в) при успехе первой попытки
(сценарий F) `flash_calls=53` — это нормально, но в случае провала
retry 0.90 может упираться в бюджет 800 — тоже `flash_limit`.
**Математическое/физическое обоснование:** одинаковое физическое состояние
должно решаться за одинаковое число единиц работы независимо от класса,
который ему присвоила сеть (иначе «скорость NN» — свойство классификатора,
а не физики).
**Влияние на результаты:** `flash_limit_points=1` в основном прогоне;
доменные времена (`domain_timing.json`: liquid NN 57 мс, two_phase 5276 мс)
отражают **разные** бюджетные схемы, а не физическую сложность.
**Как исправить:** единая схема долей в обеих ветках (`0.60 / 0.35 / 0.50`),
добавить `time_budget: float | None = None` в `invert_single_phase`
(симметрично двум другим), передавать `budget` везде.
**Тесты:** `test_single_and_two_phase_branches_use_same_budget_shares`;
`test_invert_single_phase_accepts_time_budget`.

---

### NN-08 — `_clip_guess` расширяет старт до T∈[50,1500] K и P∈[10²,10⁹] Па — вне области PR и данных

**Критичность:** MEDIUM
**Место:** `src/neural_newton.py:96–112` (`_clip_guess`);
`eos_pr.py:1137–1141` (`temperature_for_beta`: Tmin=120, Tmax=0.995·Tc,max);
`loss.py:124–125` (`T∈[50,1500]`, `P∈[1,1e10]`).
**Описание:** `_clip_guess` клампит P0 до `[1e2, 1e9]` Па и T0 до `[50,1500]` K.
Обучающие данные и тест лежат в `P∈[1e5,5e7]`, `T∈[250,520]` (`train.py:604–607`).
Критическая температура n-C₇H₁₆ — 540.2 K, а при T=1500 K PR-α (m<0.45)
даёт экстраполяцию далеко за пределы применимости кубики. Старт (P=1e9, T=50)
физически бессмыслен.
**Почему это проблема:** (а) старт вне области данных противоречит идее
«сеть — старт Ньютона»: если сеть выдала мусор, лучше явно
сообщить `invalid_guess`, чем «спасать» клампом; (б) кламп в 1500 K/P=1e9
— это уже не коррекция, а случайное число; (в) `invert_two_phase` при
таком старте потратит весь бюджет (сценарий E: NaN → старт (1e5,400) →
`iteration_limit`).
**Математическое/физическое обоснование:** PR EOS применимо в окрестности
данных; фугитивности при `T→1500 K` и `P→1e9` — численно определимы,
но физически (и в терминах кубического корня `Z>B`, `Z<20`) сомнительны.
`temperature_for_beta` сам ограничивает Tmax≈537 K, так что старт с T0=1500 K
бесполезен и заведомо приведёт к `RuntimeError`/`ValueError`.
**Влияние на результаты:** точки с «мусорным» стартом сети (0.16 %
ошибок классификатора, 71 расхождение в `f_div^2`) не диагностируются
как «плохой старт»: они получают `converged=False` и тратят бюджет. В
`step3_checks.json` `guess_errors` (δP⁽⁰⁾ 3.38 % vs 5.35 %) считаются по
**неклиппенным** предсказаниям — расхождение.
**Как исправить:** ограничить кламп областью данных + запас:
`P0 ∈ [0.1·P_min, 10·P_max]`, `T0 ∈ [T_min−50, min(1.05·T_max, 0.99·Tc_max)]`;
если предсказание вне — записать `"guess_clipped": True` и, по желанию,
`fallback="invalid_guess"` вместо тихой подмены. Нижнюю границу T для
`temperature_for_beta` согласовать с `_clip_guess`.
**Тесты:** `test_clip_guess_inside_training_domain`;
`test_clip_guess_marks_clipped_flag`; `test_clip_guess_rejects_nan`.

---

### NN-09 — `stop_reason` перезаписывается: частичный `flash_limit` теряется при последующем успехе

**Критичность:** LOW
**Место:** `src/neural_newton.py:250–263` (`run`), `305–312`.
**Описание:** `run` при `FlashBudgetExceeded` ставит `stop_reason="flash_limit"`
(259). Затем, если итоговая попытка сходится, строка 306–307
`if converged: stop_reason = "converged"` **перезаписывает** `flash_limit`.
Если вторая попытка тоже упирается в бюджет, но первая уже сошлась,
`stop_reason` будет `converged` — и это правильно для *итога*, но
`flash_limit` для *попытки* теряется. `benchmark.iteration_study`
(701–710) считает `flash_limit_points` по `stop_reason ∈ {flash_limit, emergency_fuse}`
— такие точки не попадут в статистику частичных обрывов.
**Почему это проблема:** диагностика «сколько попыток упёрлось в бюджет,
но точка всё равно решена» невозможна.
**Математическое/физическое обоснование:** не влияет на физику, но влияет
на интерпретацию «бюджет 800 не связывает».
**Влияние на результаты:** `flash_limit_percent=0.0488 %` (1 точка) может быть
занижено. Поле `errors[-1]` (348) тоже показывает только последнюю ошибку.
В сетке 31×31 (`benchmark.py:940–943`) в `refine_point` вообще не передаются
`max_flash_calls`/`max_inner_iter`, и `stop_reason` там не сохраняется — статистики
бюджетных обрывов по сетке нет вовсе.
**Как исправить:** вернуть `attempt_stop_reasons: list[str]` (по попыткам) и
`final_stop_reason` отдельно.
**Тесты:** `test_stop_reason_records_all_attempts`.

---

### NN-10 — `refine_batch` при падении пула молча переходит в serial; `errors` в `refine_point` не сохраняются

**Критичность:** LOW
**Место:** `src/neural_newton.py:355–395` (`refine_batch`), `240`, `324–331`.
**Описание:** `except Exception` (391–393) перехватывает **любую** ошибку пула
(включая `OSError`/`PermissionError` при создании процесса, `KeyboardInterrupt`
не ловится, но `MemoryError` — да) и запускает serial. `refine_point` хранит
`errors: list[str]` (240) и возвращает только `errors[-1]` (326, 348) — история
попыток теряется.
**Почему это проблема:** (а) при параллельном прогоне на 10 воркерах
(как в `benchmark.py:1515`) молчаливый fallback в serial означает
«параллелизм не проверен»; (б) потеря `errors` мешает диагностике.
**Математическое/физическое обоснование:** нет — инженерный дефект.
**Влияние на результаты:** времена RTF/медианы могут быть сняты в serial
без предупреждения; `results/determinism` этот случай не покрывает.
**Как исправить:** fallback только для `OSError`/`RuntimeError` с
`logger.warning`; добавить `"errors": errors` в возвращаемый dict.
**Тесты:** `test_refine_batch_parallel_failure_logs_warning`;
`test_refine_point_returns_error_list`.

---

### NN-11 — Документация вводит в заблуждение: `fallback`/`stop_reason` описаны не так, как ведут себя

**Критичность:** LOW
**Место:** `src/neural_newton.py:171–180` (docstring `refine_point`), `19–30`
(docstring модуля).
**Описание:** docstring обещает `fallback ∈ {"beta","pt","reseed","two-phase"}`,
но в двухфазной ветке первый успех даёт `fallback=None`, `invert_two_phase`
даже при успехе после `(P,β)`-провала не помечается `"beta"` (tag `None`
на 271). `"two-phase"` (303) — не «ретрай двухфазной постановки», а
«single-ветка на двухфазном retry». `stop_reason="emergency_fuse"` недостижим (NN-06).
**Почему это проблема:** читатель JSON думает, что `fallback="beta"` существует
и что `"two-phase"` — двухфазная ветка. Методика (`thesis/sections/methodology.tex`
§Ньютоновское уточнение) описывает fallback-схему по этим тегам, значит,
текст курсовой ссылается на несуществующие значения.
**Математическое/физическое обоснование:** тег `fallback` — это метка
*формулировки*, в которой найдено решение; от неё зависит, какое условие
равновесия (β или T) использовалось как ограничение. Если `(P,β)`-ветка
на самом деле не помечается, то нельзя проверить, что именно она даёт
на 15–20 % меньшую невязку/итерации (заявление в docstring 10–14).
**Влияние на результаты:** подсчёт «сколько точек решено fallback-ом» по
`fallback` в `benchmark_results.json` некорректен: `"beta"` не появляется
никогда, а `"two-phase"` — другое.
**Как исправить:** привести docstring и коды в соответствие; тег `"beta"` для
успеха `(P,β)` после `(P,T)`-провала; отдельный `"pt_two_phase"` для 303.
**Тесты:** `test_fallback_tags_match_docstring`.

---

### NN-12 — `_failure`/ветка `result is None` может вернуть `fallback`, указывающий на «успех», при полностью провальной точке

**Критичность:** LOW
**Место:** `src/neural_newton.py:324–331`.
**Описание:** `keep` (245–248) принимает `fallback` и для несошедшегося
результата с `residual<0.1·tol` (NN-02). Затем если `result.P` не конечен,
возвращается `failed` с `fallback=fallback` и `safeguard=True`, хотя
попытки провалились. `failed["error"]` — только последняя ошибка.
**Почему это проблема:** `safeguard` — это признак «точку спас retry», и
именно по нему `evaluate.py:311–314` считает `converged_first_attempt =
converged & ~safeguard`. Если провальная точка помечена `safeguard=True`,
она не попадает в first-attempt-статистику, хотя и не решена.
**Математическое/физическое обоснование:** нет — инженерный дефект
семантики флагов; физического смысла `safeguard` у провала нет.
**Влияние на результаты:** `safeguard` в JSON не означает «спасено»;
`converged_with_safeguard` и `converged_first_attempt` в `evaluation_report.json`
могут быть смещены на таких точках (на текущем прогоне их, вероятно, мало).
**Как исправить:** `safeguard = bool(converged and fallback is not None)`;
в `failed` всегда `safeguard=False`.
**Тесты:** `test_failed_point_has_safeguard_false`.

---

## 3. Сводная таблица

| ID | Критичность | Место | Суть |
|---|---|---|---|
| NN-01 | **CRITICAL** | `neural_newton.py:265–310`; `eos_pr.py:1471,1540,1730` | «Успех» без проверки фазового домена; `predicted_domain` не влияет на итог |
| NN-02 | **HIGH** | `neural_newton.py:122–141` | `_better` принимает `residual<0.1·tol` при `converged=False`; критерий расходится с `_solved` |
| NN-03 | **HIGH** | `neural_newton.py:265–287,225–238` | Дорогие попытки до проверки старта → reseed не получает бюджета |
| NN-04 | MEDIUM | `neural_newton.py:345`; `eos_pr.py:1473,1730` | `domain` двухфазных формулировок — константа 2 |
| NN-05 | MEDIUM | `neural_newton.py:151–155` | `_in_two_phase` глотает исключения и не проверяет `success` |
| NN-06 | MEDIUM | `neural_newton.py:62–66,213,255,311–312`; `eos_pr.py:402–418` | Emergency-fuse не существует; `emergency_hits` ≡ 0 |
| NN-07 | MEDIUM | `neural_newton.py:288–303` | Однофазная ветка: 100 %/90 %, без `time_budget` |
| NN-08 | MEDIUM | `neural_newton.py:96–112` | `_clip_guess` до T=1500 K, P=1e9 Па |
| NN-09 | LOW | `neural_newton.py:250–263,305–312` | Частичный `flash_limit` теряется |
| NN-10 | LOW | `neural_newton.py:355–395,240` | Тихий fallback в serial; `errors` не сохраняются |
| NN-11 | LOW | `neural_newton.py:171–180,19–30` | Docstring о `fallback`/`stop_reason` не соответствует коду |
| NN-12 | LOW | `neural_newton.py:324–331` | `safeguard=True` у проваленной точки |

---

## 4. Тесты, которые нужно добавить

1. `test_refine_point_single_branch_two_phase_target_reports_domain_mismatch` — сценарий C: `predicted_domain=0`, истина — двухфазная → результат не «успех» без домена.
2. `test_refine_point_two_phase_requires_finite_beta` — для двухфазного успеха `beta` конечна и `0<β<1`.
3. `test_refine_point_never_returns_converged_with_nan_beta`.
4. `test_better_does_not_prefer_unsolved_over_solved`; `test_solved_and_better_use_same_threshold`.
5. `test_two_phase_branch_reseeds_before_expensive_attempts` — сценарий B: `flash_calls < 200`, `converged=True`.
6. `test_forward_two_phase_single_phase_start_costs_one_flash`.
7. `test_refine_point_recomputes_domain_with_flash`.
8. `test_in_two_phase_false_when_flash_fails`; `test_in_two_phase_propagates_flash_budget_exceeded`.
9. `test_emergency_fuse_fires_on_cpu_runaway`; `test_emergency_hits_zero_is_not_hardcoded`.
10. `test_single_and_two_phase_branches_use_same_budget_shares`; `test_invert_single_phase_accepts_time_budget`.
11. `test_clip_guess_inside_training_domain`; `test_clip_guess_marks_clipped_flag`; `test_clip_guess_rejects_nan`.
12. `test_stop_reason_records_all_attempts`.
13. `test_refine_batch_parallel_failure_logs_warning`; `test_refine_point_returns_error_list`.
14. `test_fallback_tags_match_docstring`; `test_failed_point_has_safeguard_false`.
15. Регрессия: на `data/test_2048.npz` с `models/best.pt` сравнить `refine_point` с и без внешнего `_solution_is_valid` — расхождение = число ложных «успехов» NN-01 (ожидается ≥ числа точек с κ-исключением «вне двухфазной области», 15 по `fix_consistency_final.md` §2.2).
