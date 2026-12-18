<#
.SYNOPSIS
    End-to-end local Offline RL training, export, parity check & evaluation pipeline
    for Hachimitsu Hangzhou Mahjong on Windows (Schema v3, zero-CGO ONNX Runtime).

.EXAMPLE
    # Build all Go binaries (hachimitsu, mathbench, rldata, rlenv, gpueval)
    .\scripts\train-rl.ps1 -Phase build

    # Run individual phases (set $env:PYTHON_EXE or pass -PythonExe if not using PATH python)
    .\scripts\train-rl.ps1 -Phase generate -Stage1Matches 15000
    .\scripts\train-rl.ps1 -Phase stage1 -Stage1Epochs 12
    .\scripts\train-rl.ps1 -Phase stage2 -League v5 -PPOIterations 400
    .\scripts\train-rl.ps1 -Phase eval -ModelPath .\models\rl_champion.onnx -EvalRounds 32000
#>
param(
    [ValidateSet("all", "build", "generate", "stage1", "stage2", "eval")]
    [string]$Phase = "all",
    [string]$PythonExe = $(if ($env:PYTHON_EXE) { $env:PYTHON_EXE } else { "python" }),
    [int]$Stage1Matches = 15000,
    [int]$Stage1Epochs = 12,
    [int]$Stage1Batch = 512,
    [int]$PPOEnvs = 512,
    [int]$PPOIterations = 400,
    [string]$League = "v5",
    [int]$EvalRounds = 32000,
    [string]$ModelPath = ".\models\rl_champion.onnx",
    [string]$LiveReplayDir = ""
)

$ErrorActionPreference = "Stop"

function Resolve-Python {
    param([string]$Exe)
    $cmd = Get-Command $Exe -ErrorAction SilentlyContinue
    if (-not $cmd) {
        throw "Python executable '$Exe' not found. Pass -PythonExe <path> or set `$env:PYTHON_EXE."
    }
    return $cmd.Source
}

function Build-Binaries {
    Write-Host "=== Building Go RL & Production Binaries ===" -ForegroundColor Cyan
    $targets = @(
        @{ Out = "bin\rldata.exe";     Pkg = "./cmd/rldata" },
        @{ Out = "bin\rlenv.exe";      Pkg = "./cmd/rlenv" },
        @{ Out = "bin\gpueval.exe";    Pkg = "./cmd/gpueval" },
        @{ Out = "bin\mathbench.exe";  Pkg = "./cmd/mathbench" },
        @{ Out = "bin\hachimitsu.exe"; Pkg = "./cmd/hachimitsu" }
    )
    foreach ($t in $targets) {
        go build -trimpath -o $t.Out $t.Pkg
        if ($LASTEXITCODE -ne 0) { throw "build $($t.Out) failed" }
    }
}

if ($Phase -eq "build" -or $Phase -eq "all") {
    Build-Binaries
}

if ($Phase -eq "generate" -or $Phase -eq "all") {
    Write-Host "=== Stage 1A: Generating V8 Soft-EV + Oracle Dataset ($Stage1Matches matches) ===" -ForegroundColor Cyan
    .\bin\rldata.exe -mode generate -out .\data\v8_distill -matches $Stage1Matches -seed 1000001 -val-ratio 0.05
    if ($LASTEXITCODE -ne 0) { throw "rldata generate failed" }

    if ($LiveReplayDir -ne "") {
        Write-Host "=== Analyzing Live Replays ($LiveReplayDir) ===" -ForegroundColor Cyan
        .\bin\rldata.exe -mode analyze-replays -replay-dir $LiveReplayDir
    }
}

if ($Phase -eq "stage1" -or $Phase -eq "all") {
    $py = Resolve-Python $PythonExe
    Write-Host "=== Stage 1B: Training V8 Distillation + Oracle Critic (Schema v3) ===" -ForegroundColor Cyan
    & $py rl\train_distill.py `
        --data-dir .\data\v8_distill `
        --rldata-bin .\bin\rldata.exe `
        --out-dir .\checkpoints\stage1 `
        --log-dir .\runs\stage1 `
        --epochs $Stage1Epochs `
        --batch-size $Stage1Batch `
        --workers 8
    if ($LASTEXITCODE -ne 0) { throw "Stage 1 training failed" }

    Write-Host "=== Exporting Stage-1 ONNX & Verifying Parity + Strength vs Frozen V8 ===" -ForegroundColor Cyan
    & $py rl\export_onnx.py `
        --ckpt .\checkpoints\stage1\stage1_best.pt `
        --out .\models\stage1_best.onnx `
        --parity-out .\models\stage1_best_parity.bin `
        --model-id stage1_v8_distill
    if ($LASTEXITCODE -ne 0) { throw "Stage 1 ONNX export failed" }

    $env:HACHIMITSU_TEST_ONNX = (Resolve-Path .\models\stage1_best.onnx).Path
    $env:HACHIMITSU_TEST_PARITY = (Resolve-Path .\models\stage1_best_parity.bin).Path
    try {
        go test -v ./internal/rlinfer -run TestGoORTParityWithPyTorch
        if ($LASTEXITCODE -ne 0) { throw "Stage 1 Go-vs-PyTorch ORT parity failed" }
    } finally {
        Remove-Item Env:HACHIMITSU_TEST_ONNX -ErrorAction SilentlyContinue
        Remove-Item Env:HACHIMITSU_TEST_PARITY -ErrorAction SilentlyContinue
    }

    .\bin\mathbench.exe -mode 2v2 -candidate-onnx .\models\stage1_best.onnx -baseline v8 -rounds 16000 -seed 20268801
}

if ($Phase -eq "stage2" -or $Phase -eq "all") {
    $py = Resolve-Python $PythonExe
    Write-Host "=== Stage 2: Complete-Match League Asymmetric Oracle PPO (league=$League, $PPOIterations iters) ===" -ForegroundColor Cyan
    & $py rl\train_ppo.py `
        --init-ckpt .\checkpoints\stage1\stage1_best.pt `
        --rlenv-bin .\bin\rlenv.exe `
        --mathbench-bin .\bin\mathbench.exe `
        --out-dir .\checkpoints\ppo `
        --log-dir .\runs\ppo `
        --envs $PPOEnvs `
        --workers 12 `
        --league $League `
        --complete-match `
        --use-cuda-graph `
        --iterations $PPOIterations `
        --eval-every 25 `
        --eval-rounds 3200 `
        --eval-seed 20269901
    if ($LASTEXITCODE -ne 0) { throw "Stage 2 PPO failed" }
}

if ($Phase -eq "eval" -or $Phase -eq "all") {
    Write-Host "=== Independent Blind Gate ($ModelPath) ===" -ForegroundColor Cyan
    Write-Host "--- Track 1: 2v2 Duplicate vs Frozen V8 ($EvalRounds rounds, seed 20261299) ---" -ForegroundColor Yellow
    .\bin\mathbench.exe -mode 2v2 -candidate-onnx $ModelPath -baseline v8 -rounds $EvalRounds -seed 20261299
    if ($LASTEXITCODE -ne 0) { throw "2v2 blind gate failed" }

    $rounds1v3 = [math]::Max(320, [int]($EvalRounds * 0.8))
    Write-Host "--- Track 2: 1v3 Shuffled-Seat Mixed Field ($rounds1v3 rounds, seed 20261301) ---" -ForegroundColor Yellow
    .\bin\mathbench.exe -mode 1v3 -shuffle-seats -candidate-onnx $ModelPath -opps opp_shiye,opp_youmiya,opp_aaa -rounds $rounds1v3 -seed 20261301
    if ($LASTEXITCODE -ne 0) { throw "1v3 blind gate failed" }
}
