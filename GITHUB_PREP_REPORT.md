# Отчёт: подготовка проекта к публикации на GitHub

Рабочая копия: `C:\Users\dima4\Documents\Курсовая_v2` (оригинал `C:\Users\dima4\Documents\Курсовая` не трогался).
Ничего не коммитировалось, не пушилось, не удалялось и не перемещалось. Существующие файлы не изменялись.
Созданы только новые файлы: `.gitignore.proposed`, `.gitattributes`, `README.md`, `requirements.txt`, `GITHUB_PREP_REPORT.md`.

---

## ШАГ 0. Состояние репозитория (дословно) — ПОДТВЕРЖДЕНО

```
$ cd C:\Users\dima4\Documents\Курсовая_v2
$ git rev-parse --show-toplevel
C:/Users/dima4/Documents/Курсовая_v2
$ git rev-parse HEAD
e3d5b8252d504bd6057d5d3f74b2bdab9dfc3f90
$ git branch --show-current
fix/consistency
$ git status --porcelain | Select -First 60
 M thesis/sections/conclusion.tex
 M thesis/sections/experiments.tex
 M thesis/sections/intro.tex
 M thesis/sections/literature.tex
 M thesis/sections/methodology.tex
 M thesis/sections/problem.tex
 M thesis/titlepage.tex
?? BLOCK6_REPORT.md
?? runs_v2/lam0-seed0/
?? runs_v2/lam0-seed1/
?? runs_v2/lam0-seed2/
?? runs_v2/lam0.001-seed0/
?? runs_v2/lam0.001-seed1/
?? runs_v2/lam0.001-seed2/
?? runs_v2/models/
?? runs_v2/run_matrix.csv
?? runs_v2/test_2048_fc.npz
?? runs_v3/
?? thesis/images/b15/
?? thesis/images/b16/
?? thesis/images/make_figs19.py
?? thesis/tables_v3/
?? work/
```

### Уже существующие целевые файлы (не перезаписывались)

| Файл | Наличие | Действие |
|------|---------|----------|
| `.gitignore` | **СУЩЕСТВУЕТ** (отслеживается git, 12 строк) | создан `.gitignore.proposed`; различия ниже |
| `.gitattributes` | нет | создан `.gitattributes` |
| `README.md` (корень) | нет (есть `src/README.md`, `data/README.md`, `thesis/README.md`) | создан `README.md` |
| `requirements.txt` | нет | создан `requirements.txt` |
| `LICENSE` (корень) | нет (есть `thesis/LICENSE` — лицензия шаблона) | НЕ создавался (решает автор) |

Текущий `.gitignore` (дословно, 12 строк):

```
__pycache__/
*.pyc
*.log
!runs/*.log
texput.log
thesis/main.pdf
thesis/main.aux
thesis/main.log
thesis/main.out
thesis/main.toc
thesis/_dbg/
results/cache/
```

**Различия `.gitignore` → `.gitignore.proposed`:**
- удалено/заменено: `thesis/main.pdf` (игнорировался) → `!thesis/main.pdf` (главный PDF НЕ игнорируется);
- добавлено: LaTeX-мусор (`*.aux *.log *.toc *.out *.synctex.gz *.fls *.fdb_latexmk *.bbl *.blg *.lof *.lot *.nav *.snm *.vrb`), Python-кэши (`.venv/ venv/ env/ .pytest_cache/ .mypy_cache/ .ipynb_checkpoints/ *.egg-info/`), IDE/ОС (`.vscode/ .idea/ Thumbs.db Desktop.ini .DS_Store`), временное (`*.bak *.tmp *~`);
- добавлено: `runs_v2/` целиком; `work/*` + `!work/out/` + `work/out/*` + `!work/out/sn128/`; `!runs_v3/logs/*.log`; `!work/out/sn128/stdout.log`;
- сохранено без изменений: `__pycache__/`, `*.pyc`, `*.log`, `!runs/*.log`, `texput.log`, `thesis/main.aux`, `thesis/main.log`, `thesis/main.out`, `thesis/main.toc`, `thesis/_dbg/`, `results/cache/`;
- файлов > 50 МБ не найдено → точных путей для игнора по размеру нет (в файле это отмечено комментарием).

### Уже отслеживаются, но попадают под правила игнора (игнор на них не действует)

- `runs/*.log` — 12 отслеживаемых файлов: `runs/baseline.log`, `runs/baseline_train.log`, `runs/benchmark.log`, `runs/eval.log`, `runs/eval2.log`, `runs/eval_final.log`, `runs/full_train.log`, `runs/lambda_eval.log`, `runs/lambda_train.log`, `runs/multiseed.log`, `runs/post_newton.log`, `runs/step3_checks.log` (правило `*.log`, частично перекрыто `!runs/*.log`);
- `runs_v2/matrix_config.ps1`, `runs_v2/run_matrix.ps1` (под новым правилом `runs_v2/`).
Отслеживаемых `__pycache__`, `*.pyc`, `.aux`, `.bak` и т.п. нет (`git ls-files | grep -Ei "__pycache__|\.pyc$|\.vscode/|\.idea/|\.ipynb_checkpoints|\.egg-info"` → 0).

---

## ШАГ 1. Инвентаризация — ПОДТВЕРЖДЕНО

### 1.1 Размеры верхнего уровня (МБ), по убыванию

```
work/                  48.84 MB  1374 files  max 1.80 MB
thesis/                19.46 MB   173 files  max 0.77 MB
.git/                  15.23 MB
runs_v3/                9.32 MB   104 files  max 0.81 MB
reports/                9.29 MB    58 files  max 1.43 MB
runs_v2/                8.97 MB   106 files  max 0.81 MB
audit_tmp2/             8.06 MB   601 files  max 0.66 MB
runs/                   7.56 MB    96 files  max 1.80 MB
docs/                   2.62 MB     2 files  max 2.57 MB
src/                    0.73 MB    26 files  max 0.09 MB
models/                 0.67 MB     5 files  max 0.13 MB
results/                0.60 MB    14 files  max 0.24 MB
scripts/                0.32 MB    49 files  max 0.03 MB
data/                   0.14 MB     4 files  max 0.12 MB
BLOCK6_REPORT.md        0.03 MB
AUDIT_REPORT.md         0.02 MB
runs_v3_run_matrix.ps1  0.02 MB
results_diagnose.log    0.01 MB
results_determinism.log 0.01 MB
configs/                0.00 MB     2 files
results_calibration.log 0.00 MB
.gitignore              0.00 MB
TOTAL                 131.90 MB (без .git)
```

### 1.2 Файлы > 5 МБ

Не найдено ни одного (`=== FILES > 5 MB ===` — пусто). Максимальный файл в рабочей копии — **1.80 МБ** (`runs/baseline_knn/reference_32768.npz`, отслеживается git: `git ls-files runs/baseline_knn` → входит в 95 отслеживаемых файлов `runs/`).

### 1.3 Файлы > 50 МБ

**Нет.** `=== FILES > 50 MB === none`.

### 1.4 Расширения по занимаемому месту (топ-25)

```
    34.60 MB    206 files  .png
    32.94 MB    491 files  .json
    11.15 MB     83 files  .pt
     8.94 MB     81 files  .pdf
     8.66 MB     30 files  .npz
     4.60 MB    403 files  .py
     3.97 MB    510 files  .txt
     3.86 MB    179 files  .csv
     3.26 MB    165 files  .md
     1.36 MB    252 files  .tex
     1.15 MB     37 files  .pyc
     1.14 MB     96 files  .log
     0.29 MB      8 files  .patch
     0.14 MB     13 files  .ps1
     0.11 MB      3 files  .fls
     0.10 MB      2 files  .diff
     0.10 MB      3 files  .aux
     0.08 MB      3 files  .jpg
     0.07 MB      3 files  .fdb_latexmk
     0.04 MB      2 files  .orig
     0.04 MB      8 files  .sty
     0.03 MB      1 files  .bak
     0.02 MB      3 files  .out
     0.02 MB     30 files  (none)
     0.01 MB      3 files  .toc
```

### 1.5 Размер `.git` (`git count-objects -vH`)

```
count: 1028
size: 15.11 MiB
in-pack: 0
packs: 0
size-pack: 0 bytes
prune-packable: 0
garbage: 0
size-garbage: 0 bytes
```

---

## ШАГ 2. Секреты и личные данные — ПОДТВЕРЖДЕНО (секретов нет), ЧАСТИЧНО (пути)

### 2.1 Шаблоны секретов (api_key, token, secret, password, Authorization, PRIVATE KEY, sk-, ghp_)

Поиск:
```
grep -rInE "api[_-]?key|apikey|secret|password|passwd|Authorization:|BEGIN [A-Z ]*PRIVATE KEY|sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,}|xox[bap]-" \
  --include=*.py --include=*.ps1 --include=*.json --include=*.yaml --include=*.yml --include=*.md --include=*.tex --include=*.cfg --include=*.toml --include=*.sty .
```
Результат: **пусто** — НИ ОДНОГО совпадения.

Поиск `token` с присваиванием:
```
grep -rInE "(token|TOKEN)\s*[:=]" --include=*.py --include=*.ps1 --include=*.json --include=*.yaml --include=*.yml .
```
Результат: только ложные срабатывания — скрипты аудита текста (`audit_tmp2/scripts/t2b_percent_scan.py:129,137`, `t4d_decimal_scan.py:30`, `t4e_verify.py`/`t4f_selfcheck.py:113,127`, `t4g_tables_vs_json.py:527,529`, `t4o_verify.py:151`, `work/scripts/b16_15_g5_inventory.py:381`), где `token` = «числовой токен в тексте/PDF». Секретов нет.

Итого: **секретов не обнаружено**.

### 2.2 Абсолютные пути `C:\Users\dima4`

Сканирование всех `*.py *.ps1 *.json *.yaml *.yml *.md *.tex`:
- **187 файлов, 796 вхождений (787 строк)** с `dima4`.
- Из них вне `work/` и `audit_tmp2/` (т.е. уже отслеживаемые или попадающие в коммит) — **48 файлов**:
  - `BLOCK6_REPORT.md` (4), `reports/04_training_audit.md` (1), `reports/05_experiments_audit.md` (6), `reports/08_tpd_validation.md` (1);
  - `results/determinism/determinism.json` (2), `results/diagnose_fuse.json` (234);
  - `runs/baseline_comparison.json` (2), `runs/benchmark_results.json` (6), `runs/config.json` (2), `runs/diagnostics.json` (2), `runs/evaluation_report.json` (2), `runs/lambda_ablation.json` (5), `runs/lambda_ablation/lambda_0/config.json` (2), `runs/lambda_ablation/lambda_1e-2/config.json` (2), `runs/lambda_ablation/lambda_1e-4/config.json` (2), `runs/multiseed/seed_0/config.json` (2), `runs/multiseed/seed_0/evaluation.json` (1), `runs/multiseed/seed_1/config.json` (2), `runs/multiseed/seed_1/evaluation.json` (1), `runs/multiseed/seed_2/config.json` (2), `runs/multiseed/seed_2/evaluation.json` (1), `runs/multiseed_summary.json` (4), `runs/post_newton_error.json` (4);
  - `runs_v2/` — 6 × `config.json` (по 2) + 6 × `benchmark_results.json` (по 6) + `runs_v2/matrix_config.ps1` (2);
  - `runs_v3/` — 6 × `config.json` (по 2) + 6 × `benchmark_results.json` (по 6).
  - Остальные 139 файлов — в `work/` (в коммит не попадут: `work/` игнорируется, кроме `work/out/sn128/`).
- В `src/`, `scripts/`, `configs/`, `models/`, `data/` — **0 вхождений** (проверено отдельно).
- Формат: в JSON это `"models_dir": "C:\\Users\\dima4\\Documents\\Курсовая_v2\\..."` и т.п.; в Markdown/скриптах — `C:/Users/dima4/...`.
- Не исправлялось (запрещено условиями). **Это личный путь пользователя и он попадёт в публичный репозиторий** — см. Риски.

### 2.3 Секретные файлы по имени (`.env*`, `*.pem`, `*.key`, `id_rsa*`, `*.pfx`, `*.p12`, `credentials*`, `*secret*`)

`find . -path ./.git -prune -o \( -name ".env*" -o -name "*.pem" -o -name "*.key" -o -name "id_rsa*" -o -name "*.pfx" -o -name "*.p12" -o -name "credentials*" -o -name "*secret*" \) -print`
Результат: **пусто**.

### 2.4 IDE и кэши

- `.vscode/`, `.idea/`, `.ipynb_checkpoints/`, `.pytest_cache/`, `.mypy_cache/`, `.venv/`, `venv/`, `*.egg-info` — **не найдены**.
- `__pycache__/` — найдены 8 каталогов (все не отслеживаются git):
  `audit_tmp2/scripts/__pycache__`, `runs/__pycache__`, `scripts/audit/__pycache__`, `scripts/__pycache__`, `src/__pycache__`, `work/out/__pycache__`, `work/out/mini_v3_t12f/bak_src/__pycache__`, `work/out/mini_v3_t12f/cur_src/__pycache__`, `work/scripts/__pycache__`.
- Отслеживаемых кэшей/IDE-файлов: **0**.

---

## ШАГ 3. Созданные файлы

### A) `.gitignore.proposed` — ПОДТВЕРЖДЕНО

Создан (т.к. `.gitignore` уже существует). Содержимое и различия — см. ШАГ 0.

**Решение по `data/`, `models/`, `runs_v3/`:** оставить всё.
Обоснование: все файлы в этих папках заведомо ≤ 5 МБ (максимум по каждой: `data/` 0.12 МБ `test_2048.npz`; `models/` 0.13 МБ `best.pt`/`last.pt`/`baseline_no_pinn.pt`/`baseline/*`; `runs_v3/` 0.81 МБ `benchmark_results.json`). Правило «оставить метрики json/csv/txt/log и чекпойнты ≤ 5 МБ» выполнено для всех файлов, игнорировать нечего. Чтобы `*.log` не съедал логи серии, в `.gitignore.proposed` добавлено `!runs_v3/logs/*.log`.

**Проверка правил `.gitignore.proposed` в изоляции** (текущий `.gitignore` имеет приоритет, поэтому использован `git ls-files --others -i --exclude-from=.gitignore.proposed`):

```
thesis/main.aux                                IGNORED
thesis/main.pdf                                NOT ignored
runs_v2/run_matrix.csv                         IGNORED
runs_v2/lam0-seed0/config.json                 IGNORED
work/out/b15/b15_0_stdout_raw.txt              IGNORED
work/out/b15b/raw/step11_run1.txt              IGNORED
work/scripts/aggregate_matrix.py               IGNORED
src/__pycache__/benchmark.cpython-312.pyc      IGNORED
work/out/sn128/per_point_sn.csv                NOT ignored
work/out/sn128/stdout.log                      NOT ignored
runs_v3/lam0-seed0/per_point.csv               NOT ignored
runs_v3/logs/lam0-seed0.log                    NOT ignored
models/best.pt                                 NOT ignored
data/test_2048.npz                             NOT ignored
thesis/images/b15/fig16_1.png                  NOT ignored
```

### B) `.gitattributes` — ПОДТВЕРЖДЕНО

```gitattributes
# Пометки бинарных файлов. Нормализация концов строк НЕ настраивается
# сознательно: sections/*.tex в CRLF, titlepage.tex в LF — иначе git покажет
# изменёнными все файлы.

*.pdf   binary
*.png   binary
*.jpg   binary
*.pt    binary
*.npz   binary
```
(`.jpg` добавлен, т.к. в `thesis/images/graph.jpg` есть бинарный jpg; `.tex`/text-файлы не помечены — нормализация EOL не трогается.)

### C) `README.md` — ПОДТВЕРЖДЕНО

Создан. Название, автор (Белобородов Д.А., СПбГУ, науч. рук. Павлов С.А., 2026), суть (CH₄–C₇H₁₆, PR, k₁₂=0.035, сеть 3→64→128→128→64→(3|3), 33 734 параметра, старт для демпфированного Ньютона по невязке (ρ,e), Iben et al. 2021 DOI 10.1080/17415977.2021.2009822), честный результат (эффект штрафа по фугитивностям в пределах разброса сидов не обнаружен; на однофазных быстрее холодного старта ~70×, на двухфазных медленнее ~2×; SN 124/128 vs NN 127/128, p=0.375), структура (дерево 2 уровня), сборка PDF, воспроизведение (команды из `src/README.md`, `data/README.md`), окружение, ограничения, лицензия «НЕ ВЫБРАНА — решает автор».

Числа сверены с файлами: `src/eos_pr.py:219` (`K_IJ = [[0,0.035],[0.035,0]]`), `src/model.py` (3→64→128→128→64→3|3; сумма параметров 256+8320+16512+8256+195+195 = 33 734), `thesis/sections/conclusion.tex` и `thesis/tables_v3/sn-nn.tex` (124/127, p=0.375; медианы времени 2.9149/0.0401 с и 1.6716/3.4218 с).

### D) `requirements.txt` — ПОДТВЕРЖДЕНО

Собран из `import`/`from` в `src/`, `scripts/`, `src/train.py` (корневого `train.py` нет — обучение в `src/train.py`). Сторонние пакеты: `torch`, `numpy`, `scipy`, `matplotlib`, `psutil`, `yaml` (PyYAML), `threadpoolctl`. Версии подтверждены `importlib.metadata` / `python -c "import torch;...`:

```
PYTHON 3.12.10
torch          2.15.0+cpu
numpy          2.5.4
scipy          1.18.1
matplotlib     3.11.2
psutil         7.2.2
PyYAML         6.0.3
threadpoolctl  3.8.0
```

### E) `LICENSE` — НЕ создавался (по условию)

Что видно в `thesis/` (только чтение, без сети):
- `thesis/LICENSE` — **MIT License, Copyright (c) 2019 Toskin Nikolay** (полный текст MIT, 21 строка).
- `thesis/spbudiploma.sty` и `thesis/spbudiploma_tempora.sty`, строки 2–5: `% Автор: Тоскин Николай, itonik@me.com`, ссылка `https://github.com/itonik/spbu_diploma/`, далее ссылки на нормативные документы СПбГУ.
- `thesis/titlepage_example.tex` (строки 1–2) — тот же заголовок «Автор: Тоскин Николай, itonik@me.com».
- `thesis/README.md` — README шаблона `spbu_diploma` (описание структуры шаблона и правил вёрстки), явной строки о лицензии в README нет.
- `thesis/titlepage.tex` — производная от `titlepage_example.tex` («Адаптировано из titlepage_example.tex (автор: Тоскин Николай)»), уже с персональными данными автора ВКР.
→ Шаблонные файлы распространяются под MIT (требуют сохранения копирайта Toskin Nikolay). Лицензия на собственный код работы автором не выбрана.

---

## ШАГ 4. Проверка результата — ПОДТВЕРЖДЕНО

### 4.1 `git status --porcelain -uall | Measure-Object`

```
Count = 1622
```
(7 изменённых отслеживаемых `thesis/...` — были в шаге 0; 1615 неотслеживаемых путей.)

### 4.2 Неотслеживаемые и не игнорируемые (текущий `.gitignore`) — что попадёт в первый коммит

Итого: **1615 файлов, 81.72 МБ** (< 200 МБ, красного флага нет).

```
1304 files   47.78 MB  work
 134 files   16.38 MB  thesis
  86 files    8.93 MB  runs_v3
  86 files    8.60 MB  runs_v2
   1 file     0.03 MB  BLOCK6_REPORT.md
   1 file     0.01 MB  README.md
   1 file     0.00 MB  .gitignore.proposed
   1 file     0.00 MB  requirements.txt
   1 file     0.00 MB  .gitattributes
```

Первые 40 путей:
```
.gitattributes
.gitignore.proposed
BLOCK6_REPORT.md
README.md
requirements.txt
runs_v2/lam0-seed0/DONE
runs_v2/lam0-seed0/ablation_table.tex
runs_v2/lam0-seed0/benchmark_results.json
runs_v2/lam0-seed0/benchmark_tables.tex
runs_v2/lam0-seed0/config.json
runs_v2/lam0-seed0/history.json
runs_v2/lam0-seed0/memory_table.tex
runs_v2/lam0-seed0/newton_table.tex
runs_v2/lam0-seed0/per_point.csv
runs_v2/lam0-seed0/plots/batch_inference_scaling.png
runs_v2/lam0-seed0/plots/pinn_vs_baseline_error.png
runs_v2/lam0-seed0/training_curves.png
runs_v2/lam0-seed1/DONE
runs_v2/lam0-seed1/ablation_table.tex
runs_v2/lam0-seed1/benchmark_results.json
runs_v2/lam0-seed1/benchmark_tables.tex
runs_v2/lam0-seed1/config.json
runs_v2/lam0-seed1/history.json
runs_v2/lam0-seed1/memory_table.tex
runs_v2/lam0-seed1/newton_table.tex
runs_v2/lam0-seed1/per_point.csv
runs_v2/lam0-seed1/plots/batch_inference_scaling.png
runs_v2/lam0-seed1/plots/pinn_vs_baseline_error.png
runs_v2/lam0-seed1/training_curves.png
runs_v2/lam0-seed2/DONE
...
```
Файлы > 1 МБ среди неотслеживаемых (все — в `work/`, т.е. в коммит не должны попасть): `work/out/t12a_regen5_seed0.npz` 1.80 МБ, `work/out/b16/b16_3_numbers.json` 1.35 МБ, `work/out/b15b/thesis_before/main.pdf` 1.17 МБ, два `work/out/b16/g13_*.json` по 1.15 МБ, `work/out/train20k_fc.npz` 1.13 МБ, `work/out/train20k_legacy.npz` 1.13 МБ.

**Если применить `.gitignore.proposed`** (`git ls-files --others --exclude-from=.gitignore.proposed`): **246 файлов, 26.54 МБ** (thesis 135 / 17.15 МБ, runs_v3 104 / 9.32 МБ, work/out/sn128 2 / 0.04 МБ, BLOCK6_REPORT.md, `.gitattributes`, `.gitignore.proposed`). Красного флага (>200 МБ) нет в обоих вариантах.

### 4.3 `git check-ignore -v` на контрольных путях

Текущее состояние (`.gitignore` как есть + `thesis/.gitignore`):
```
$ git check-ignore -v <path>
thesis/main.aux                          thesis/.gitignore:7:*.aux	thesis/main.aux
thesis/main.pdf                          .gitignore:6:thesis/main.pdf	thesis/main.pdf      <-- ИГНОРИРУЕТСЯ (нарушение требования; лечится .gitignore.proposed)
runs_v2/run_matrix.csv                 (NOT ignored)                                      <-- не игнорируется (лечится .gitignore.proposed: runs_v2/)
src/__pycache__                          .gitignore:1:__pycache__/	src/__pycache__        <-- игнорируется ✓
work/out/sn128/per_point_sn.csv          (NOT ignored) ✓
work/out/sn128/stdout.log                .gitignore:3:*.log	work/out/sn128/stdout.log       <-- игнорируется (лечится !work/out/sn128/stdout.log)
work/out/b15                             (NOT ignored)                                      <-- не игнорируется (лечится .gitignore.proposed: work/* + work/out/*)
work/out/b15/b15_0_stdout_raw.txt        (NOT ignored)
```

С `.gitignore.proposed` (в изоляции, см. 3A):
```
thesis/main.aux                          IGNORED
thesis/main.pdf                          NOT ignored   ✓
runs_v2/run_matrix.csv                   IGNORED       ✓
runs_v2/lam0-seed0/config.json           IGNORED       ✓
src/__pycache__/...pyc                   IGNORED       ✓
work/out/sn128/per_point_sn.csv          NOT ignored   ✓
work/out/sn128/stdout.log                NOT ignored   ✓
work/out/b15/b15_0_stdout_raw.txt        IGNORED       ✓
work/out/b15b/raw/step11_run1.txt        IGNORED       ✓
work/scripts/aggregate_matrix.py         IGNORED       ✓
```

### 4.4 Существующие файлы не изменились

`git status --porcelain` (после работы):
```
 M thesis/sections/conclusion.tex
 M thesis/sections/experiments.tex
 M thesis/sections/intro.tex
 M thesis/sections/literature.tex
 M thesis/sections/methodology.tex
 M thesis/sections/problem.tex
 M thesis/titlepage.tex
?? .gitattributes
?? .gitignore.proposed
?? BLOCK6_REPORT.md
?? README.md
?? requirements.txt
?? runs_v2/lam0-seed0/
?? runs_v2/lam0-seed1/
?? runs_v2/lam0-seed2/
?? runs_v2/lam0.001-seed0/
?? runs_v2/lam0.001-seed1/
?? runs_v2/lam0.001-seed2/
?? runs_v2/models/
?? runs_v2/run_matrix.csv
?? runs_v2/test_2048_fc.npz
?? runs_v3/
?? thesis/images/b15/
?? thesis/images/b16/
?? thesis/images/make_figs19.py
?? thesis/tables_v3/
?? work/
```
По сравнению с шагом 0 добавились только `??`-строки: `.gitattributes`, `.gitignore.proposed`, `README.md`, `requirements.txt` (и отчёт `GITHUB_PREP_REPORT.md`). Все 7 ` M`-строк идентичны выводу шага 0 — ни один существующий файл не изменён. ✓

---

## «Что попадёт в коммит»

- **Сейчас (текущий `.gitignore`)**: 1615 неотслеживаемых файлов, **81.72 МБ** (в т.ч. `work/` 47.78 МБ и `runs_v2/` 8.60 МБ — нежелательны). Плюс `thesis/main.pdf` НЕ попадёт (игнорируется строкой 6 `.gitignore`).
- **После применения `.gitignore.proposed`**: 246 файлов, **26.54 МБ** — `thesis/` (включая `main.pdf`, `images/b15`, `images/b16`, `tables_v3`), `runs_v3/`, `work/out/sn128/` (2 файла), `BLOCK6_REPORT.md`, `.gitattributes`, `README.md`, `requirements.txt`.
- Оба варианта **< 200 МБ** — красный флаг не поднимается. Файлов > 50 МБ нет.

## «Риски»

1. **Личные данные**: `thesis/titlepage.tex` содержит ФИО автора и руководителя (БЕЛОБОРОДОВ Дмитрий Александрович, Павлов Семён Анатольевич). При публичном репозитории они станут публичными; `thesis/main.pdf` с титульником — тоже, если его добавить (сейчас игнорируется).
2. **Абсолютные пути `C:\Users\dima4\...`**: 187 файлов / 796 вхождений в `*.py *.ps1 *.json *.yaml *.md *.tex`; в публикуемых (после `.proposed`) — 48 файлов, включая `runs_v3/*/config.json`, `runs_v3/*/benchmark_results.json`, `results/diagnose_fuse.json` (234 вхождения), `runs/*.json`, `reports/*.md`, `BLOCK6_REPORT.md`; уже отслеживается в `results/`, `runs/`, `reports/`. Раскрывает имя пользователя Windows `dima4`. Не исправлялось.
3. **Секреты**: не найдено (ни ключей, ни `.env`/`.pem`/`.key`/`id_rsa`, ни IDE-кэшей в индексе). Риск низкий.
4. **Сторонний PDF в `docs/`**: `docs/Iben_2021_Inversion_EoS_multi-task_NN_Newton.pdf` (2.57 МБ, отслеживается git) — копия статьи Elsevier. Публикация в открытом репозитории может нарушать авторские права. Аналогично `thesis/main_example.pdf` (шаблон).
5. **Крупные файлы**: > 50 МБ нет, Git LFS не требуется (максимум 1.80 МБ). Но `work/` (47.78 МБ, 1304 файла) и `runs_v2/` (8.60 МБ) без `.gitignore.proposed` уйдут в коммит.
6. **Два файла `runs_v2/*.ps1` уже отслеживаются** — правила игнора на них не подействуют; если `runs_v2/` не нужен, потребуется `git rm --cached` (не выполнялось).
7. **`*.log` в `.gitignore`**: 12 логов `runs/*.log` уже отслеживаются; логи `runs_v3/logs/*.log` спасены только благодаря `!runs_v3/logs/*.log` в `.proposed`.

## «Вопросы автору»

1. Лицензия на собственный код — какая? (шаблон `thesis/` — MIT, © 2019 Toskin Nikolay; для него нужно сохранить уведомление). `LICENSE` в корне не создавался.
2. Репозиторий публичный или приватный? От этого зависит, допустимы ли ФИО в `titlepage.tex`/`main.pdf` и абсолютные пути `C:\Users\dima4`.
3. Оставлять ли `thesis/main.pdf` в репозитории (сейчас он игнорируется текущим `.gitignore`; в `.proposed` — нет)?
4. Нужен ли Git LFS? (файлов > 50 МБ нет — по инвентаризации не нужен.)
5. Оставлять ли в репозитории `docs/Iben_2021_...pdf`, `thesis/main_example.pdf`, `audit_tmp2/`, `BLOCK6_REPORT.md`?
6. Применять ли `.gitignore.proposed` вместо текущего `.gitignore` (да/нет) и убирать ли из индекса `runs_v2/*.ps1`?

## Готовые команды для автора (НЕ выполнялись)

```bash
# 1. Применить .gitignore.proposed (по желанию, решает автор):
#    скопировать его содержимое в .gitignore
#    (cp .gitignore.proposed .gitignore) и затем удалить сам .proposed:
#    git rm --cached .gitignore.proposed  (или просто не добавлять его)

# 2. Добавить подготовленные файлы и посмотреть, что изменится:
git add .gitignore .gitattributes README.md requirements.txt
git status

# 3. Добавить всё остальное (с учётом .gitignore):
git add -A
git status

# 4. Закоммитить:
git commit -m "Подготовка репозитория к публикации: .gitignore, .gitattributes, README, requirements"

# 5. Подключить удалённый репозиторий и отправить ветку:
git remote add origin <URL>
git push -u origin fix/consistency
```
