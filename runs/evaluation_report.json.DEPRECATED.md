# УСТАРЕЛО / НЕКАНОНИЧЕСКОЕ — `runs/evaluation_report.json`

**Статус:** устаревший (stale), неканонический. **Файл сохранён без изменений** как исторический
артефакт; этот sidecar только помечает его, исходные данные не переписаны и не удалены.

## Почему устарел

- `generated_at = 2026-12-08T00:24:16` — до перезапуска основного benchmark.
- `newton_refinement.time_budget_seconds = 60.0` — старый wall-clock бюджет, а не текущий
  детерминированный протокол (30 итераций / 800 flash-вызовов на точку).
- `newton_refinement.converged = 2036` из 2048 — расходится с каноническим счётом
  (1948 с первой попытки, 1977 после повторов; см. ниже).
- Доменная проверка выполнена в ином режиме, отличном от канонического прогона.

## С чем НЕ смешивать (канонические источники)

- `runs/benchmark_results.json` — канонический перезапуск `benchmark.py`
  (1948/2048 первая попытка, 1977/2048 после повторов, `flash_limit=1`, `emergency_hits=0`).
- `runs/step3_checks.json` — независимая сверка того же счёта и бухгалтерии точек.
- `runs/post_newton_error.json` — тоже устарел (см. соседний sidecar
  `post_newton_error.json.DEPRECATED.md`).

## Использование

Файл не использовать как источник чисел для курсовой. Все числа брать только из
канонического ядра (`benchmark_results.json`, `step3_checks.json`, `diagnostics.json`,
`multiseed_summary.json`, `baseline_comparison.json`, `domain_timing.json`,
`lambda_ablation.json`).
