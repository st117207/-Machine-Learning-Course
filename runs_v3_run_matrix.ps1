# ============================================================================
# run_matrix.ps1  (BLOCK 12b, T12d)  --  runs_v3 driver
#
# Resumable driver for the {lambda} x {seed} matrix, writing to runs_v3.
# DO NOT RUN without -DryRun / -Smoke in this block.
#
# Fixes over the BLOCK-11 version:
#   * param() is the FIRST executable statement (before any $Env: or code),
#     so PowerShell 5.1 parses it as a param block (no "param() must be first"
#     error).  File is saved UTF-8 with BOM.
#   * -DryRun prints every seed-major command line and exits (touches nothing).
#   * -Smoke and -RunSN are recognised; -Smoke runs a tiny 2-epoch cell into a
#     throwaway dir and exits; -RunSN runs the SN block after training.
#   * Root output is runs_v3 (parameterised via -Root, default runs_v3 under the
#     project root); test_2048_fc.npz is copied from runs_v2 into runs_v3.
#   * After each cell's training, the finite history / stop_reason is checked:
#     a WARN is written and NO DONE marker is produced if the run was non-finite.
#   * per_point uses work/out/t10b_subset_idx.txt (128 points) and each cell's
#     OWN network with --only-pinn; baseline is lambda0-seed<seed> only.
#   * aggregate writes into runs_v3, paired pinn_nn, and never silently averages
#     non-finite values (counts them).
#   * seed-major order, and aggregate runs AFTER any cell.
# ============================================================================

param(
    [switch]$DryRun,
    [switch]$Smoke,
    [switch]$Mini,
    [switch]$RunSN,
    [switch]$WithSN,
    [string]$Root = ""
)

$ErrorActionPreference = "Stop"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
if ([string]::IsNullOrEmpty($Root)) {
    # T12i: this copy lives in the PROJECT ROOT (not runs_v2), so the project
    # root IS $ScriptRoot.  Output still goes to runs_v3.
    $Root = $ScriptRoot
}
$RunsV3   = Join-Path $Root "runs_v3"
$ModelsV3 = Join-Path $RunsV3 "models"
$LogsDir  = Join-Path $RunsV3 "logs"
$Python   = "python"
$TestFc   = Join-Path $RunsV3 "test_2048_fc.npz"
$SubsetIdx = Join-Path $Root "work\out\t10b_subset_idx.txt"

# TEST-ONLY stage-failure hook (never set in production).
if (-not (Test-Path variable:script:T11B_FORCE_FAIL)) { $script:T11B_FORCE_FAIL = "" }
function Get-ForceFail { return [string]$script:T11B_FORCE_FAIL }

$BenchSN = [bool]$WithSN

# Load the shared matrix definition (common args, lambdas, seeds).  This file
# defines $Common, $Lambdas, $Seeds and the paths; we OVERRIDE the output root
# to runs_v3 below so nothing is written into runs_v2.
. (Join-Path $ScriptRoot "runs_v2\matrix_config.ps1")

# Override every output path to runs_v3 (matrix_config points them at runs_v2).
$RunsV3   = Join-Path $Root "runs_v3"
$ModelsV3 = Join-Path $RunsV3 "models"
$LogsDir  = Join-Path $RunsV3 "logs"
$TestFc   = Join-Path $RunsV3 "test_2048_fc.npz"
$MatrixCsv = Join-Path $RunsV3 "run_matrix.csv"

# Build the seed-major cell table (s0-lam0, s0-lam1e-3, s1-lam0, ...).
$cells = @()
foreach ($sd in $Seeds) {
    foreach ($lam in $Lambdas) {
        $tag  = "lam$lam-seed$sd"
        $runDir = Join-Path $RunsV3 $tag
        $cells += [pscustomobject]@{
            tag     = $tag
            lambda  = $lam
            seed    = $sd
            runDir  = $runDir
            done    = (Join-Path $runDir "DONE")
            log     = (Join-Path $LogsDir "$tag.log")
        }
    }
}

function Get-CellTrainArgs($c) {
    return $Common + @(
        "--lambda-pinn", $c.lambda,
        "--seed", $c.seed,
        "--models-dir", (Join-Path $ModelsV3 $c.tag),
        "--runs-dir", $c.runDir
    )
}

function Get-CellBenchArgs($c) {
    $pinnCkpt = Join-Path (Join-Path $ModelsV3 $c.tag) "best.pt"
    $baseCkpt = Join-Path (Join-Path $ModelsV3 "lam0-seed$($c.seed)") "best.pt"
    $extra = @("--skip-grid")
    if (-not $BenchSN) { $extra += "--nn-only" }
    return @(
        "--test-data", $TestFc,
        "--pinn", $pinnCkpt,
        "--baseline", $baseCkpt,
        "--root-solver", "bracketed",
        "--plots-dir", (Join-Path $c.runDir "plots"),
        "--thesis-dir", (Join-Path $c.runDir "plots")
    ) + $extra + @("--out", (Join-Path $c.runDir "benchmark_results.json"))
}

function Get-CellPerPointArgs($c) {
    $pinnCkpt = Join-Path (Join-Path $ModelsV3 $c.tag) "best.pt"
    $baseCkpt = Join-Path (Join-Path $ModelsV3 "lam0-seed$($c.seed)") "best.pt"
    $args = @(
        "--test", $TestFc,
        "--pinn", $pinnCkpt,
        "--baseline", $baseCkpt,
        "--skip-sn",
        "--only-pinn"
    )
    if (Test-Path $SubsetIdx) { $args += @("--subset-idx", $SubsetIdx) }
    $args += @("--out", (Join-Path $c.runDir "per_point.csv"))
    return $args
}

# ---------------------------------------------------------------------------
# DryRun: print every seed-major command and exit.  Touches NOTHING.
# ---------------------------------------------------------------------------
if ($DryRun) {
    Write-Host "== DRY RUN (no execution; runs_v3 not created) ==" -ForegroundColor Cyan
    Write-Host "Root = $Root ; RunsV3 = $RunsV3"
    Write-Host "Subset idx = $SubsetIdx (exists: $(Test-Path $SubsetIdx))"
    Write-Host ""
    Write-Host "Make-test: python scripts\make_test_fc.py --out $TestFc --labeling flash_consistent"
    Write-Host ""
    foreach ($c in $cells) {
        $tr = Get-CellTrainArgs $c
        Write-Host "[TRAIN $($c.tag)] python src\train.py $($tr -join ' ')" -ForegroundColor Green
        if ([string]$c.lambda -eq "0") {
            Write-Host "  [bench $($c.tag)] skipped in dry-run preview (baseline==cell)"
        }
        $bk = Get-CellBenchArgs $c
        Write-Host "[BENCH $($c.tag)] python src\benchmark.py $($bk -join ' ')" -ForegroundColor Cyan
        $pp = Get-CellPerPointArgs $c
        Write-Host "[PERPOINT $($c.tag)] python scripts\per_point_log.py $($pp -join ' ')" -ForegroundColor Yellow
        Write-Host "[DONE $($c.tag)] -> $($c.done)"
        Write-Host ""
    }
    $agg = @("--runs-root", $RunsV3)
    Write-Host "[AGGREGATE] python work\scripts\aggregate_matrix.py $($agg -join ' ')" -ForegroundColor Magenta
    if ($RunSN) { Write-Host "[SN] -RunSN set (runs after training)" -ForegroundColor DarkYellow }
    Write-Host "== END DRY RUN ==" -ForegroundColor Cyan
    exit 0
}

# ---------------------------------------------------------------------------
# Mini (T12i): the FULL chain (train -> benchmark -> per_point -> DONE) for 2
# cells (lam0, lam0.001 x seed 0), 2 epochs, n_train=2048 n_val=512, into
# work/out/mini_v3.  All commands go through Python (NOT PS wrappers) and every
# cell/step is invoked exactly as the real matrix does.  Resumable: a cell with
# a DONE marker is skipped on a second invocation.
# ---------------------------------------------------------------------------
if ($Mini) {
    $MiniRoot = Join-Path $Root "work\out\mini_v3"
    $MiniModels = Join-Path $MiniRoot "models"
    $MiniLogs = Join-Path $MiniRoot "logs"
    $MiniTest = Join-Path $MiniRoot "test_2048_fc.npz"
    $MiniWarn = Join-Path $MiniLogs "matrix_warnings.log"
    New-Item -ItemType Directory -Force -Path $MiniRoot, $MiniModels, $MiniLogs | Out-Null
    Write-Host "[mini] root = $MiniRoot (2 epochs, n_train=2048, n_val=512)" -ForegroundColor Cyan
    Write-Host "[mini] cells: lam0-seed0, lam0.001-seed0"

    # Copy the flash-consistent test set from runs_v2 (no regeneration).
    $srcTest = Join-Path $Root "runs_v2\test_2048_fc.npz"
    if (-not (Test-Path $MiniTest)) {
        if (Test-Path $srcTest) {
            Copy-Item -Path $srcTest -Destination $MiniTest -Force
            Write-Host "[mini] copied test_2048_fc.npz -> $MiniTest"
        } else {
            Write-Host "[mini] ERROR: runs_v2\test_2048_fc.npz missing" -ForegroundColor Red
            exit 2
        }
    }

    $MiniCommon = @(
        "--n-train", "2048",
        "--n-val", "512",
        "--epochs", "2",
        "--batch-size", "128",
        "--regen-every", "10",
        "--physics-warmup", "5",
        "--lambda-cls", "0.01",
        "--hidden-dims", "64", "128", "128", "64",
        "--gen-workers", "8",
        "--num-workers", "0",
        "--device", "cpu",
        "--labeling", "flash_consistent",
        "--root-solver", "bracketed",
        "--two-phase-fraction", "0.5"
    )
    $MiniCells = @(
        [pscustomobject]@{ tag = "lam0-seed0";       lambda = "0";     seed = 0 },
        [pscustomobject]@{ tag = "lam0.001-seed0";   lambda = "0.001"; seed = 0 }
    )

    function Write-MiniWarn($tag, $stage, $msg) {
        $line = "{0}  WARN  {1}  {2}  {3}" -f (Get-Date -Format o), $tag, $stage, $msg
        Write-Host $line -ForegroundColor Yellow
        Add-Content -Path $MiniWarn -Value $line -Encoding UTF8
    }
    function Test-MiniTrainFinite($histPath) {
        if (-not (Test-Path $histPath)) { return @{ ok = $false; reason = "no history.json" } }
        try { $h = Get-Content $histPath -Raw | ConvertFrom-Json } catch { return @{ ok = $false; reason = "history unparseable" } }
        $meta = $h._meta
        if ($null -eq $meta) { return @{ ok = $false; reason = "no _meta" } }
        $sr = [string]$meta.stop_reason
        $skip = [int]$meta.n_skipped_total
        if ($sr -like "abort_*") { return @{ ok = $false; reason = "stop_reason=$sr" } }
        if ($skip -gt 0) { return @{ ok = $false; reason = "skipped=$skip" } }
        $lastLoss = $h.val_loss[-1]
        if ($null -eq $lastLoss -or [double]::IsNaN([double]$lastLoss)) { return @{ ok = $false; reason = "non-finite val_loss" } }
        return @{ ok = $true; reason = $sr }
    }

    foreach ($c in $MiniCells) {
        $runDir = Join-Path $MiniRoot $c.tag
        $done = Join-Path $runDir "DONE"
        $modelsDir = Join-Path $MiniModels $c.tag
        if (Test-Path $done) {
            Write-Host "[mini-skip] $($c.tag) already complete (DONE present)" -ForegroundColor DarkGray
            continue
        }
        New-Item -ItemType Directory -Force -Path $runDir, $modelsDir | Out-Null

        # 1. train
        Write-Host "[mini-train] $($c.tag)" -ForegroundColor Green
        $trainArgs = $MiniCommon + @(
            "--lambda-pinn", $c.lambda,
            "--seed", $c.seed,
            "--models-dir", $modelsDir,
            "--runs-dir", $runDir
        )
        & $Python (Join-Path $Root "src\train.py") @trainArgs *>&1 | Tee-Object -FilePath (Join-Path $MiniLogs "$($c.tag).log")
        if ($LASTEXITCODE -ne 0) { Write-MiniWarn $c.tag "train" "exit $LASTEXITCODE; no DONE"; continue }
        $fin = Test-MiniTrainFinite (Join-Path $runDir "history.json")
        if (-not $fin.ok) { Write-MiniWarn $c.tag "train" "non-finite history: $($fin.reason); no DONE"; continue }

        # 2. benchmark (cell's own network vs lam0-seed<seed> baseline; == cell for lam0)
        Write-Host "[mini-benchmark] $($c.tag)" -ForegroundColor Cyan
        $pinnCkpt = Join-Path $modelsDir "best.pt"
        $baseCkpt = Join-Path (Join-Path $MiniModels "lam0-seed$($c.seed)") "best.pt"
        if (-not ((Test-Path $pinnCkpt) -and (Test-Path $baseCkpt))) {
            Write-MiniWarn $c.tag "bench" "missing checkpoint; no DONE"; continue
        }
        $benchArgs = @(
            "--test-data", $MiniTest,
            "--pinn", $pinnCkpt,
            "--baseline", $baseCkpt,
            "--root-solver", "bracketed",
            "--plots-dir", (Join-Path $runDir "plots"),
            "--thesis-dir", (Join-Path $runDir "plots"),
            "--skip-grid",
            "--nn-only",
            "--out", (Join-Path $runDir "benchmark_results.json")
        )
        & $Python (Join-Path $Root "src\benchmark.py") @benchArgs *>&1 | Tee-Object -FilePath (Join-Path $MiniLogs "benchmark-$($c.tag).log")
        if ($LASTEXITCODE -ne 0) { Write-MiniWarn $c.tag "benchmark" "exit $LASTEXITCODE; no DONE"; continue }

        # 3. per_point (own network, --only-pinn, 128-point subset idx)
        Write-Host "[mini-per_point] $($c.tag)" -ForegroundColor Yellow
        $ppArgs = @(
            "--test", $MiniTest,
            "--pinn", $pinnCkpt,
            "--baseline", $baseCkpt,
            "--skip-sn",
            "--only-pinn"
        )
        if (Test-Path $SubsetIdx) { $ppArgs += @("--subset-idx", $SubsetIdx) }
        $ppArgs += @("--out", (Join-Path $runDir "per_point.csv"))
        & $Python (Join-Path $Root "scripts\per_point_log.py") @ppArgs *>&1 | Tee-Object -FilePath (Join-Path $MiniLogs "per_point-$($c.tag).log")
        if ($LASTEXITCODE -ne 0) { Write-MiniWarn $c.tag "per_point" "exit $LASTEXITCODE; no DONE"; continue }

        # 4. DONE only after all three succeeded
        Set-Content -Path $done -Value "done $(Get-Date -Format o) (train+benchmark+per_point)"
        Write-Host "[mini-done] $($c.tag)" -ForegroundColor Green
    }

    # Aggregate AFTER the cells (same script/flags as the real matrix).
    Write-Host "== mini aggregate ==" -ForegroundColor Magenta
    & $Python (Join-Path $Root "work\scripts\aggregate_matrix.py") --runs-root $MiniRoot *>&1 | Tee-Object -FilePath (Join-Path $MiniLogs "aggregate.log")
    if ($LASTEXITCODE -ne 0) { Write-MiniWarn "ALL" "aggregate" "exit $LASTEXITCODE" }
    Write-Host "== END MINI ==" -ForegroundColor Cyan
    exit 0
}

# ---------------------------------------------------------------------------
# Smoke: tiny 2-epoch lambda=1e-3 run into a throwaway dir.  Touches nothing.
# ---------------------------------------------------------------------------
if ($Smoke) {
    $smokeRoot = Join-Path $Root "work\out\tmp_smoke_v3"
    New-Item -ItemType Directory -Force -Path $smokeRoot | Out-Null
    $smokeArgs = $Common + @(
        "--epochs", "2",
        "--lambda-pinn", "0.001",
        "--seed", "0",
        "--root-solver", "bracketed",
        "--models-dir", (Join-Path $smokeRoot "models"),
        "--runs-dir", $smokeRoot
    )
    Write-Host "[smoke] 2-epoch lambda=1e-3 -> $smokeRoot" -ForegroundColor Cyan
    & $Python (Join-Path $Root "src\train.py") @smokeArgs *>&1 | Tee-Object -FilePath (Join-Path $smokeRoot "stdout_raw.txt")
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[smoke] FAILED (exit $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "[smoke] done" -ForegroundColor Green
    exit 0
}

# ---------------------------------------------------------------------------
# Real run (seed-major; after EACH cell: train -> finite check -> bench -> pp).
# ---------------------------------------------------------------------------
New-Item -ItemType Directory -Force -Path $RunsV3, $ModelsV3, $LogsDir | Out-Null
$WarnLog = Join-Path $LogsDir "matrix_warnings.log"
function Write-Warn($tag, $stage, $msg) {
    $line = "{0}  WARN  {1}  {2}  {3}" -f (Get-Date -Format o), $tag, $stage, $msg
    Write-Host $line -ForegroundColor Yellow
    Add-Content -Path $WarnLog -Value $line -Encoding UTF8
}

# Copy the flash-consistent test set from runs_v2 into runs_v3 (no regeneration).
$srcTest = Join-Path $Root "runs_v2\test_2048_fc.npz"
if (-not (Test-Path $TestFc)) {
    if (Test-Path $srcTest) {
        Copy-Item -Path $srcTest -Destination $TestFc -Force
        Write-Host "[bench] copied test_2048_fc.npz from runs_v2 -> runs_v3"
    } else {
        & $Python (Join-Path $Root "scripts\make_test_fc.py") --out $TestFc --labeling flash_consistent
        if ($LASTEXITCODE -ne 0) { Write-Warn "ALL" "make_test_fc" "exit $LASTEXITCODE" }
    }
}

$cells | Select-Object tag, lambda, seed | Export-Csv -NoTypeInformation -Path $MatrixCsv
Write-Host "Matrix written to $MatrixCsv (seed-major order)"

function Test-TrainFinite($histPath) {
    # A trained cell is acceptable only if history has finite metrics and a
    # stop_reason that is NOT an abort and NO skipped batches.
    if (-not (Test-Path $histPath)) { return @{ ok = $false; reason = "no history.json" } }
    try {
        $h = Get-Content $histPath -Raw | ConvertFrom-Json
    } catch {
        return @{ ok = $false; reason = "history.json unparseable" }
    }
    $meta = $h._meta
    if ($null -eq $meta) { return @{ ok = $false; reason = "no _meta" } }
    $sr = [string]$meta.stop_reason
    $skip = [int]$meta.n_skipped_total
    if ($sr -like "abort_*") { return @{ ok = $false; reason = "stop_reason=$sr" } }
    if ($skip -gt 0) { return @{ ok = $false; reason = "skipped=$skip" } }
    # check last finite metrics
    $lastLoss = $h.val_loss[-1]
    if ($null -eq $lastLoss -or [double]::IsNaN([double]$lastLoss)) {
        return @{ ok = $false; reason = "non-finite val_loss" }
    }
    return @{ ok = $true; reason = $sr }
}

$deferred = @()
foreach ($c in $cells) {
    if ((Test-Path $c.done) -and -not (Test-TrainFinite (Join-Path $c.runDir "history.json")).ok) {
        Remove-Item -Path $c.done -Force -ErrorAction SilentlyContinue
    }
    if (Test-Path $c.done) {
        Write-Host "[skip] $($c.tag) already complete" -ForegroundColor DarkGray
        continue
    }
    $baseCkptCheck = Join-Path (Join-Path $ModelsV3 "lam0-seed$($c.seed)") "best.pt"
    $isLam0 = ([string]$c.lambda -eq "0")
    if (-not (Test-Path $baseCkptCheck) -and -not $isLam0) {
        Write-Warn $c.tag "defer" "baseline lam0-seed$($c.seed) missing; deferred"
        $deferred += $c
        continue
    }
    New-Item -ItemType Directory -Force -Path $c.runDir | Out-Null

    # 1. train
    Write-Host "[train] $($c.tag) -> $($c.runDir)" -ForegroundColor Green
    $runArgs = Get-CellTrainArgs $c
    & $Python (Join-Path $Root "src\train.py") @runArgs *>&1 | Tee-Object -FilePath $c.log
    if ((Get-ForceFail) -eq "train") {
        Write-Warn $c.tag "train" "FORCE_FAIL=train; no DONE"; continue
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Warn $c.tag "train" "exit $LASTEXITCODE; see $($c.log); no DONE"; continue
    }
    # finite history / stop_reason check -> WARN and no DONE if bad
    $fin = Test-TrainFinite (Join-Path $c.runDir "history.json")
    if (-not $fin.ok) {
        Write-Warn $c.tag "train" "non-finite history: $($fin.reason); no DONE"; continue
    }

    # 2. benchmark (cell's own network vs lambda0 baseline of same seed)
    $pinnCkpt = Join-Path (Join-Path $ModelsV3 $c.tag) "best.pt"
    $baseCkpt = Join-Path (Join-Path $ModelsV3 "lam0-seed$($c.seed)") "best.pt"
    if (-not ((Test-Path $pinnCkpt) -and (Test-Path $baseCkpt))) {
        Write-Warn $c.tag "bench" "missing checkpoint; no DONE"; continue
    }
    $benchLog = Join-Path $LogsDir "benchmark-$($c.tag).log"
    $bk = Get-CellBenchArgs $c
    & $Python (Join-Path $Root "src\benchmark.py") @bk *>&1 | Tee-Object -FilePath $benchLog
    if ((Get-ForceFail) -eq "benchmark") { Write-Warn $c.tag "benchmark" "FORCE_FAIL"; continue }
    if ($LASTEXITCODE -ne 0) { Write-Warn $c.tag "benchmark" "exit $LASTEXITCODE; no DONE"; continue }

    # 3. per_point (own network, --only-pinn, subset idx)
    $ppLog = Join-Path $LogsDir "per_point-$($c.tag).log"
    $pp = Get-CellPerPointArgs $c
    & $Python (Join-Path $Root "scripts\per_point_log.py") @pp *>&1 | Tee-Object -FilePath $ppLog
    if ((Get-ForceFail) -eq "per_point") { Write-Warn $c.tag "per_point" "FORCE_FAIL"; continue }
    if ($LASTEXITCODE -ne 0) { Write-Warn $c.tag "per_point" "exit $LASTEXITCODE; no DONE"; continue }

    # 4. DONE only after all three succeeded
    Set-Content -Path $c.done -Value "done $(Get-Date -Format o) (train+benchmark+per_point)"
    Write-Host "[done] $($c.tag)" -ForegroundColor Green
}

# deferred pass (baselines now present)
if ($deferred.Count -gt 0) {
    Write-Host "== deferred pass: $($deferred.Count) cell(s) ==" -ForegroundColor Yellow
    foreach ($c in $deferred) {
        if (Test-Path $c.done) { continue }
        $baseCkptCheck = Join-Path (Join-Path $ModelsV3 "lam0-seed$($c.seed)") "best.pt"
        if (-not (Test-Path $baseCkptCheck)) { Write-Warn $c.tag "defer" "baseline still missing"; continue }
        # re-run train/bench/pp identically (train resumes from checkpoint if present)
        $runArgs = Get-CellTrainArgs $c
        & $Python (Join-Path $Root "src\train.py") @runArgs *>&1 | Tee-Object -FilePath $c.log
        if ($LASTEXITCODE -ne 0) { Write-Warn $c.tag "train" "exit $LASTEXITCODE (deferred)"; continue }
        $fin = Test-TrainFinite (Join-Path $c.runDir "history.json")
        if (-not $fin.ok) { Write-Warn $c.tag "train" "non-finite (deferred): $($fin.reason)"; continue }
        $bk = Get-CellBenchArgs $c
        & $Python (Join-Path $Root "src\benchmark.py") @bk *>&1 | Tee-Object -FilePath (Join-Path $LogsDir "benchmark-$($c.tag).log")
        if ($LASTEXITCODE -ne 0) { Write-Warn $c.tag "benchmark" "exit $LASTEXITCODE (deferred)"; continue }
        $pp = Get-CellPerPointArgs $c
        & $Python (Join-Path $Root "scripts\per_point_log.py") @pp *>&1 | Tee-Object -FilePath (Join-Path $LogsDir "per_point-$($c.tag).log")
        if ($LASTEXITCODE -ne 0) { Write-Warn $c.tag "per_point" "exit $LASTEXITCODE (deferred)"; continue }
        Set-Content -Path $c.done -Value "done $(Get-Date -Format o) (train+benchmark+per_point)"
        Write-Host "[done] $($c.tag) (deferred)" -ForegroundColor Green
    }
}

# Aggregate AFTER any cell (paired pinn_nn, non-finite counted not averaged).
Write-Host "== aggregate ==" -ForegroundColor Magenta
& $Python (Join-Path $Root "work\scripts\aggregate_matrix.py") --runs-root $RunsV3
if ($LASTEXITCODE -ne 0) { Write-Warn "ALL" "aggregate" "exit $LASTEXITCODE" }

# SN block (separate, after training).
if ($RunSN) {
    Write-Host "== SN block ==" -ForegroundColor Yellow
    $snDir = Join-Path $RunsV3 "sn"
    New-Item -ItemType Directory -Force -Path $snDir | Out-Null
    $snPinn = Join-Path (Join-Path $ModelsV3 "lam0.001-seed0") "best.pt"
    $snBase = Join-Path (Join-Path $ModelsV3 "lam0-seed0") "best.pt"
    & $Python (Join-Path $Root "scripts\per_point_log.py") `
        --test $TestFc --pinn $snPinn --baseline $snBase `
        --out (Join-Path $snDir "per_point_sn.csv") *>&1 | Tee-Object -FilePath (Join-Path $LogsDir "sn.log")
    if ($LASTEXITCODE -ne 0) { Write-Warn "sn" "SN" "exit $LASTEXITCODE" }
}
