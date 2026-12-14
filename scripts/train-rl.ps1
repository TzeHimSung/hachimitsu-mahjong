<#
.SYNOPSIS
    End-to-end local Offline RL training & evaluation pipeline for Hachimitsu Hangzhou Mahjong
    on Windows (Ryzen 7 9800X3D + RTX 5080 16GB, reusing conda env `gemma-explore`).

.EXAMPLE
    # Full pipeline (Stage-1 V8 Distillation -> Stage-2 Asymmetric Oracle PPO -> Blind Gate vs V8)
    .\scripts\train-rl.ps1 -Phase all

    # Run individual phases
    .\scripts\train-rl.ps1 -Phase generate -Stage1Matches 20000
    .\scripts\train-rl.ps1 -Phase stage1 -Stage1Epochs 12
    .\scripts\train-rl.ps1 -Phase stage2 -PPOIterations 1000
    .\scripts\train-rl.ps1 -Phase eval -ModelPath .\checkpoints\ppo\best_vs_v8.onnx -EvalRounds 200000
#>
param(
    [ValidateSet("all", "build", "generate", "stage1", "stage2", "eval")]
    [string]$Phase = "all",
    [string]$PythonExe = "C:\Users\jhseng\miniconda3\envs\gemma-explore\python.exe",
    [int]$Stage1Matches = 20000,
    [int]$Stage1Epochs = 12,
    [int]$Stage1Batch = 512,
    [int]$PPOEnvs = 512,
    [int]$PPORolloutSteps = 128,
    [int]$PPOIterations = 1000,
    [int]$EvalRounds = 200000,
    [string]$ModelPath = ".\checkpoints\ppo\best_vs_v8.onnx",
    [string]$LiveReplayDir = ""
)

$ErrorActionPreference = "Stop"

function Build-Binaries {
    Write-Host "=== Building Go RL & Production Binaries ===" -ForegroundColor Cyan
    go build -trimpath -o bin\rldata.exe ./cmd/rldata
    if ($LASTEXITCODE -ne 0) { throw "build rldata failed" }
    go build -trimpath -o bin\rlenv.exe ./cmd/rlenv
    if ($LASTEXITCODE -ne 0) { throw "build rlenv failed" }
    go build -trimpath -o bin\mathbench.exe ./cmd/mathbench
    if ($LASTEXITCODE -ne 0) { throw "build mathbench failed" }
    go build -trimpath -o bin\hachimitsu.exe ./cmd/hachimitsu
    if ($LASTEXITCODE -ne 0) { throw "build hachimitsu failed" }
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
    Write-Host "=== Stage 1B: Training V8 Distillation + Oracle Critic (RTX 5080 BF16) ===" -ForegroundColor Cyan
    & $PythonExe rl\train_distill.py `
        --data-dir .\data\v8_distill `
        --rldata-bin .\bin\rldata.exe `
        --out-dir .\checkpoints\stage1 `
        --log-dir .\runs\stage1 `
        --epochs $Stage1Epochs `
        --batch-size $Stage1Batch `
        --workers 8
    if ($LASTEXITCODE -ne 0) { throw "Stage 1 training failed" }

    Write-Host "=== Exporting Stage-1 ONNX & Verifying vs Frozen V8 (16k validation rounds) ===" -ForegroundColor Cyan
    & $PythonExe rl\export_onnx.py `
        --ckpt .\checkpoints\stage1\stage1_best.pt `
        --out .\models\stage1_best.onnx `
        --model-id stage1_v8_distill
    if ($LASTEXITCODE -ne 0) { throw "Stage 1 ONNX export failed" }

    .\bin\mathbench.exe -mode 2v2 -candidate-onnx .\models\stage1_best.onnx -baseline v8 -rounds 16000 -seed 20268801
}

if ($Phase -eq "stage2" -or $Phase -eq "all") {
    Write-Host "=== Stage 2: Self-Play + PFSP League Asymmetric Oracle PPO ($PPOIterations iters) ===" -ForegroundColor Cyan
    & $PythonExe rl\train_ppo.py `
        --init-ckpt .\checkpoints\stage1\stage1_best.pt `
        --rlenv-bin .\bin\rlenv.exe `
        --mathbench-bin .\bin\mathbench.exe `
        --out-dir .\checkpoints\ppo `
        --log-dir .\runs\ppo `
        --envs $PPOEnvs `
        --workers 12 `
        --rollout-steps $PPORolloutSteps `
        --iterations $PPOIterations `
        --eval-every 25 `
        --eval-rounds 3200 `
        --eval-seed 20269901
    if ($LASTEXITCODE -ne 0) { throw "Stage 2 PPO failed" }
}

if ($Phase -eq "eval" -or $Phase -eq "all") {
    Write-Host "=== Final Independent Blind Release Gate ($ModelPath) ===" -ForegroundColor Cyan
    Write-Host "--- Track 1: 2v2 Duplicate vs Frozen V8 ($EvalRounds rounds, unseen seed 20261299) ---" -ForegroundColor Yellow
    .\bin\mathbench.exe -mode 2v2 -candidate-onnx $ModelPath -baseline v8 -rounds $EvalRounds -seed 20261299
    if ($LASTEXITCODE -ne 0) { throw "2v2 blind gate failed" }

    $rounds1v3 = [math]::Max(320, [int]($EvalRounds * 0.8))
    Write-Host "--- Track 2: 1v3 Mixed Field vs [opp_shiye,opp_youmiya,opp_aaa] ($rounds1v3 rounds, unseen seed 20261301) ---" -ForegroundColor Yellow
    .\bin\mathbench.exe -mode 1v3 -candidate-onnx $ModelPath -opps opp_shiye,opp_youmiya,opp_aaa -rounds $rounds1v3 -seed 20261301
    if ($LASTEXITCODE -ne 0) { throw "1v3 blind gate failed" }
}
