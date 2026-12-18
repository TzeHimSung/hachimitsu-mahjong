#!/usr/bin/env bash
# End-to-end Linux + Intel GPU (XPU / OpenVINO / SYCL) build, training,
# parity verification, and evaluation pipeline for Hachimitsu Hangzhou Mahjong.
#
# Usage:
#   ./scripts/train-rl.sh build
#   ./scripts/train-rl.sh sycl
#   ./scripts/train-rl.sh parity [models/rl_champion.onnx] [checkpoints/champion/rl_champion_v51_parity.bin]
#   ./scripts/train-rl.sh generate [matches]
#   ./scripts/train-rl.sh stage1 [epochs]
#   ./scripts/train-rl.sh stage2 [league] [iterations]
#   ./scripts/train-rl.sh eval [model_path] [rounds]

set -eo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PHASE="${1:-build}"
PYTHON_EXE="${PYTHON_EXE:-}"
if [[ -z "$PYTHON_EXE" ]]; then
    if [[ -x "$ROOT_DIR/.conda/bin/python" ]]; then
        PYTHON_EXE="$ROOT_DIR/.conda/bin/python"
    else
        PYTHON_EXE="$(command -v python3 || command -v python)"
    fi
fi

build_go() {
    echo "=== Building Linux Go Binaries ==="
    mkdir -p bin
    go build -trimpath -o bin/rldata     ./cmd/rldata
    go build -trimpath -o bin/rlenv      ./cmd/rlenv
    go build -trimpath -o bin/gpueval    ./cmd/gpueval
    go build -trimpath -o bin/mathbench  ./cmd/mathbench
    go build -trimpath -o bin/hachimitsu ./cmd/hachimitsu
    echo "Built: $(ls -1 bin/hachimitsu bin/mathbench bin/rldata bin/rlenv bin/gpueval)"
}

build_sycl() {
    echo "=== Building Intel GPU SYCL V8 Kernel Library (bin/libhachimitsu_sycl.so) ==="
    local icpx_bin="${HACHIMITSU_ICPX:-}"
    if [[ -z "$icpx_bin" ]]; then
        if [[ -x "$ROOT_DIR/.conda/bin/icpx" ]]; then
            icpx_bin="$ROOT_DIR/.conda/bin/icpx"
        elif command -v icpx >/dev/null 2>&1; then
            icpx_bin="$(command -v icpx)"
        fi
    fi
    if [[ -z "$icpx_bin" ]]; then
        echo "ERROR: icpx not found. Activate $ROOT_DIR/.conda or install dpcpp_linux-64." >&2
        exit 1
    fi
    local conda_root
    conda_root="$(dirname "$(dirname "$icpx_bin")")"
    mkdir -p bin
    "$icpx_bin" -O3 -ffp-model=precise -fno-fast-math -fsycl -std=c++20 \
        -Xs "-ze-opt-disable -ze-opt-large-register-file" \
        -shared -fPIC \
        -Wl,-rpath,"${conda_root}/lib:${conda_root}/compiler/lib" \
        -I internal/mathai/gpubench \
        -x c++ internal/mathai/gpubench/sycl_bridge.sycl \
        -o bin/libhachimitsu_sycl.so
    echo "Built: bin/libhachimitsu_sycl.so"
}

case "$PHASE" in
    build)
        build_go
        ;;
    sycl)
        build_sycl
        ;;
    build-all)
        build_go
        build_sycl
        ;;
    parity)
        MODEL="${2:-models/rl_champion.onnx}"
        PARITY="${3:-checkpoints/champion/rl_champion_v51_parity.bin}"
        PROVIDER="${HACHIMITSU_ORT_PROVIDER:-cpu}"
        echo "=== Verifying Go ORT vs PyTorch Parity (provider=$PROVIDER) ==="
        HACHIMITSU_TEST_ONNX="$(realpath "$MODEL")" \
        HACHIMITSU_TEST_PARITY="$(realpath "$PARITY")" \
        HACHIMITSU_ORT_PROVIDER="$PROVIDER" \
            go test -v ./internal/rlinfer -run TestGoORTParityWithPyTorch
        ;;
    generate)
        MATCHES="${2:-15000}"
        echo "=== Stage 1A: Generating V8 Soft-EV + Oracle Dataset ($MATCHES matches) ==="
        ./bin/rldata -mode generate -out ./data/v8_distill -matches "$MATCHES" -seed 1000001 -val-ratio 0.05
        ;;
    stage1)
        EPOCHS="${2:-12}"
        echo "=== Stage 1B: Training V8 Distillation + Oracle Critic ==="
        "$PYTHON_EXE" rl/train_distill.py \
            --device auto \
            --data-dir ./data/v8_distill \
            --rldata-bin ./bin/rldata \
            --out-dir ./checkpoints/stage1 \
            --log-dir ./runs/stage1 \
            --epochs "$EPOCHS" \
            --batch-size 512 \
            --workers 8
        ;;
    stage2)
        LEAGUE="${2:-v5}"
        ITERS="${3:-400}"
        echo "=== Stage 2: Complete-Match League Asymmetric Oracle PPO (league=$LEAGUE, $ITERS iters) ==="
        "$PYTHON_EXE" rl/train_ppo.py \
            --device auto \
            --init-ckpt ./checkpoints/stage1/stage1_best.pt \
            --rlenv-bin ./bin/rlenv \
            --mathbench-bin ./bin/mathbench \
            --out-dir ./checkpoints/ppo \
            --log-dir ./runs/ppo \
            --envs 512 \
            --workers 10 \
            --league "$LEAGUE" \
            --complete-match \
            --use-gpu-graph \
            --iterations "$ITERS" \
            --eval-every 25 \
            --eval-rounds 3200 \
            --eval-seed 20269901
        ;;
    eval)
        MODEL="${2:-models/rl_champion.onnx}"
        ROUNDS="${3:-32000}"
        echo "=== Independent Blind Gate ($MODEL, $ROUNDS rounds) ==="
        ./bin/mathbench -mode 2v2 -candidate-onnx "$MODEL" -baseline v8 -rounds "$ROUNDS" -seed 20261299
        ;;
    *)
        echo "Usage: $0 {build|sycl|build-all|parity|generate|stage1|stage2|eval}" >&2
        exit 2
        ;;
esac
