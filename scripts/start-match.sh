#!/usr/bin/env bash
# Start Hachimitsu public matchmaking (match-once) in a detached background
# process on Linux without occupying the foreground terminal.
#
# Examples:
#   # Default RL champion model, unlimited rooms until settled ELO >= 1750
#   ./scripts/start-match.sh --target-elo 1750
#
#   # Play at most 10 rooms with target ELO 1800
#   ./scripts/start-match.sh --rooms 10 --target-elo 1800
#
#   # Play unlimited rooms until paused via ./scripts/pause-match.sh
#   ./scripts/start-match.sh --rooms 0
#
#   # Override strategy to pure math V8 for 5 rooms
#   ./scripts/start-match.sh --strategy math --rooms 5

set -euo pipefail
set +m

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="$ROOT_DIR/logs/match/state"
STATE_FILE="$STATE_DIR/current.state"

ROOMS=""
TARGET_ELO="0"
STRATEGY="rl"
MODEL=""
ORT_PROVIDER=""
ROUTE="env"
TRACE_DIR="logs/trace"
REPLAY_DIR="logs/replays"
LOG_FILE=""
BINARY=""
FORCE_BUILD=0

usage() {
    cat <<'EOF'
Usage: ./scripts/start-match.sh [options]

Options:
  -r, --rooms N           Max sequential public match rooms to play (alias: --games).
                          0 = unlimited. Omit while setting --target-elo > 0 for unlimited
                          rooms until target ELO is reached; omit both for 1 room.
  -e, --target-elo N      Stop matchmaking once settled ELO >= N (0 disables; default: 0).
  -s, --strategy NAME     Decision strategy: rl (default), math, or tsumogiri.
  -m, --model FILE        ONNX Actor model path (default for rl: models/rl_champion.onnx).
      --ort-provider P    ONNX Runtime provider: cpu, auto, openvino, openvino-gpu, openvino-cpu, cuda.
      --route env|direct  HTTP transport route (default: env).
      --trace-dir DIR     Local timing trace directory (default: logs/trace; "" disables).
      --replay-dir DIR    Post-room replay archive directory (default: logs/replays; "" disables).
      --log-file FILE     Combined stdout/stderr log file (default: logs/match/match-YYYYMMDD-HHMMSS.log).
      --binary FILE       Custom hachimitsu binary path (default: bin/hachimitsu).
      --build             Force rebuild of bin/hachimitsu before starting.
  -h, --help              Show this help message.

Environment:
  MAJIANG_TOKEN           Required global token (falls back to .env in repo root if unset).
EOF
}

require_value() {
    if [[ $# -lt 2 ]]; then
        echo "ERROR: option '$1' requires a value." >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -r|--rooms|--games)
            require_value "$@"
            ROOMS="$2"
            shift 2
            ;;
        --rooms=*|--games=*)
            ROOMS="${1#*=}"
            shift
            ;;
        -e|--target-elo|--elo)
            require_value "$@"
            TARGET_ELO="$2"
            shift 2
            ;;
        --target-elo=*|--elo=*)
            TARGET_ELO="${1#*=}"
            shift
            ;;
        -s|--strategy)
            require_value "$@"
            STRATEGY="$2"
            shift 2
            ;;
        --strategy=*)
            STRATEGY="${1#*=}"
            shift
            ;;
        -m|--model)
            require_value "$@"
            MODEL="$2"
            shift 2
            ;;
        --model=*)
            MODEL="${1#*=}"
            shift
            ;;
        --ort-provider)
            require_value "$@"
            ORT_PROVIDER="$2"
            shift 2
            ;;
        --ort-provider=*)
            ORT_PROVIDER="${1#*=}"
            shift
            ;;
        --route)
            require_value "$@"
            ROUTE="$2"
            shift 2
            ;;
        --route=*)
            ROUTE="${1#*=}"
            shift
            ;;
        --trace-dir)
            require_value "$@"
            TRACE_DIR="$2"
            shift 2
            ;;
        --trace-dir=*)
            TRACE_DIR="${1#*=}"
            shift
            ;;
        --replay-dir)
            require_value "$@"
            REPLAY_DIR="$2"
            shift 2
            ;;
        --replay-dir=*)
            REPLAY_DIR="${1#*=}"
            shift
            ;;
        --log-file)
            require_value "$@"
            LOG_FILE="$2"
            shift 2
            ;;
        --log-file=*)
            LOG_FILE="${1#*=}"
            shift
            ;;
        --binary)
            require_value "$@"
            BINARY="$2"
            shift 2
            ;;
        --binary=*)
            BINARY="${1#*=}"
            shift
            ;;
        --build)
            FORCE_BUILD=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown option '$1'. Run with --help for usage." >&2
            exit 2
            ;;
    esac
done

# Validate arguments
if [[ -n "$ROOMS" && ! "$ROOMS" =~ ^[0-9]+$ ]]; then
    echo "ERROR: --rooms must be a non-negative integer (got '$ROOMS')." >&2
    exit 2
fi
if [[ ! "$TARGET_ELO" =~ ^[0-9]+$ ]]; then
    echo "ERROR: --target-elo must be a non-negative integer (got '$TARGET_ELO')." >&2
    exit 2
fi
case "$STRATEGY" in
    rl|math|tsumogiri) ;;
    *)
        echo "ERROR: --strategy must be one of: rl, math, tsumogiri (got '$STRATEGY')." >&2
        exit 2
        ;;
esac
case "$ROUTE" in
    env|direct) ;;
    *)
        echo "ERROR: --route must be 'env' or 'direct' (got '$ROUTE')." >&2
        exit 2
        ;;
esac
if [[ -n "$ORT_PROVIDER" ]]; then
    case "$ORT_PROVIDER" in
        cpu|auto|openvino|openvino-gpu|openvino-cpu|cuda) ;;
        *)
            echo "ERROR: --ort-provider must be one of: cpu, auto, openvino, openvino-gpu, openvino-cpu, cuda (got '$ORT_PROVIDER')." >&2
            exit 2
            ;;
    esac
fi

resolve_repo_path() {
    local p="$1"
    if [[ "$p" = /* ]]; then
        printf '%s\n' "$p"
    else
        printf '%s/%s\n' "$ROOT_DIR" "$p"
    fi
}

state_get() {
    local file="$1" key="$2" line k
    [[ -f "$file" ]] || return 0
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%$'\r'}"
        [[ -z "$line" || "$line" == \#* ]] && continue
        k="${line%%=*}"
        if [[ "$k" == "$key" && "$line" == *=* ]]; then
            printf '%s' "${line#*=}"
            return 0
        fi
    done < "$file"
}

get_proc_comm() {
    local pid="$1"
    if [[ -r "/proc/$pid/comm" ]]; then
        tr -d '\r\n' < "/proc/$pid/comm" 2>/dev/null || true
    else
        ps -p "$pid" -o comm= 2>/dev/null | awk '{$1=$1; print}' || true
    fi
}

get_proc_starttime() {
    local pid="$1" stat rest
    if [[ -r "/proc/$pid/stat" ]]; then
        stat="$(cat "/proc/$pid/stat" 2>/dev/null || true)"
        if [[ -n "$stat" && "$stat" == *')'* ]]; then
            rest="${stat##*) }"
            awk '{print $20}' <<< "$rest" 2>/dev/null || true
        fi
    fi
}

is_tracked_process_running() {
    local pid="$1" expected_comm="$2" expected_start="$3"
    [[ -n "$pid" && "$pid" =~ ^[0-9]+$ ]] || return 1
    kill -0 "$pid" 2>/dev/null || return 1
    if [[ -r "/proc/$pid/stat" ]]; then
        local stat rest pstate
        stat="$(cat "/proc/$pid/stat" 2>/dev/null || true)"
        if [[ -n "$stat" && "$stat" == *')'* ]]; then
            rest="${stat##*) }"
            pstate="${rest%% *}"
            [[ "$pstate" == "Z" ]] && return 1
        fi
    fi
    if [[ -n "$expected_comm" ]]; then
        local actual_comm
        actual_comm="$(get_proc_comm "$pid")"
        if [[ -n "$actual_comm" && "$actual_comm" != "$expected_comm" ]]; then
            return 1
        fi
    fi
    if [[ -n "$expected_start" ]]; then
        local actual_start
        actual_start="$(get_proc_starttime "$pid")"
        if [[ -n "$actual_start" && "$actual_start" != "$expected_start" ]]; then
            return 1
        fi
    fi
    return 0
}

read_token_from_dotenv() {
    local env_file="$1" line val first last
    [[ -f "$env_file" ]] || return 0
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%$'\r'}"
        line="${line#"${line%%[![:space:]]*}"}"
        [[ -z "$line" || "$line" == \#* ]] && continue
        if [[ "$line" =~ ^(export[[:space:]]+)?MAJIANG_TOKEN[[:space:]]*=(.*)$ ]]; then
            val="${BASH_REMATCH[2]}"
            val="${val#"${val%%[![:space:]]*}"}"
            val="${val%"${val##*[![:space:]]}"}"
            if [[ ${#val} -ge 2 ]]; then
                first="${val:0:1}"
                last="${val:${#val}-1:1}"
                if [[ ( "$first" == '"' && "$last" == '"' ) || ( "$first" == "'" && "$last" == "'" ) ]]; then
                    val="${val:1:${#val}-2}"
                fi
            fi
            printf '%s' "$val"
            return 0
        fi
    done < "$env_file"
}

# 1. Single-instance guard
if [[ -f "$STATE_FILE" ]]; then
    OLD_PID="$(state_get "$STATE_FILE" "PID")"
    OLD_COMM="$(state_get "$STATE_FILE" "PROCESS_NAME")"
    OLD_START="$(state_get "$STATE_FILE" "PROC_STARTTIME")"
    OLD_DRAIN="$(state_get "$STATE_FILE" "DRAIN_FILE")"
    if is_tracked_process_running "$OLD_PID" "$OLD_COMM" "$OLD_START"; then
        echo "A background match process is already running:" >&2
        echo "  PID:        $OLD_PID" >&2
        echo "  Strategy:   $(state_get "$STATE_FILE" "STRATEGY")" >&2
        echo "  Rooms:      $(state_get "$STATE_FILE" "ROOMS")" >&2
        echo "  Target ELO: $(state_get "$STATE_FILE" "TARGET_ELO")" >&2
        echo "  Log file:   $(state_get "$STATE_FILE" "LOG_FILE")" >&2
        echo "Run './scripts/pause-match.sh' to drain and stop it before starting a new session." >&2
        exit 1
    fi
    if [[ -n "$OLD_DRAIN" && -f "$OLD_DRAIN" ]]; then
        rm -f "$OLD_DRAIN"
    fi
    rm -f "$STATE_FILE"
fi

# 2. Validate strategy and model
RESOLVED_MODEL=""
if [[ "$STRATEGY" == "rl" ]]; then
    if [[ -z "$MODEL" ]]; then
        MODEL="models/rl_champion.onnx"
    fi
    RESOLVED_MODEL="$(resolve_repo_path "$MODEL")"
    if [[ ! -f "$RESOLVED_MODEL" ]]; then
        echo "ERROR: RL model file not found: $RESOLVED_MODEL" >&2
        echo "Provide an ONNX model via --model <path>, place the champion weights at models/rl_champion.onnx, or use --strategy math." >&2
        exit 1
    fi
elif [[ -n "$MODEL" ]]; then
    echo "ERROR: --model can only be specified when --strategy is 'rl'." >&2
    exit 2
fi

# 3. Resolve MAJIANG_TOKEN (env first, then .env fallback; never logged or passed via CLI args)
TOKEN="${MAJIANG_TOKEN:-}"
TOKEN="${TOKEN#"${TOKEN%%[![:space:]]*}"}"
TOKEN="${TOKEN%"${TOKEN##*[![:space:]]}"}"
if [[ -z "$TOKEN" ]]; then
    TOKEN="$(read_token_from_dotenv "$ROOT_DIR/.env")"
fi
if [[ -z "$TOKEN" ]]; then
    echo 'ERROR: MAJIANG_TOKEN is not set. Run: export MAJIANG_TOKEN="<your-global-token>" or define MAJIANG_TOKEN in .env.' >&2
    exit 1
fi
export MAJIANG_TOKEN="$TOKEN"

# 4. Resolve and build binary if needed
IS_DEFAULT_BIN=1
if [[ -n "$BINARY" ]]; then
    IS_DEFAULT_BIN=0
    BIN_PATH="$(resolve_repo_path "$BINARY")"
else
    BIN_PATH="$ROOT_DIR/bin/hachimitsu"
fi

if [[ "$IS_DEFAULT_BIN" -eq 1 ]]; then
    NEED_BUILD="$FORCE_BUILD"
    if [[ ! -x "$BIN_PATH" ]]; then
        NEED_BUILD=1
    elif [[ "$NEED_BUILD" -eq 0 ]]; then
        if ! "$BIN_PATH" --help 2>&1 | grep -q -- '--drain-file'; then
            echo "Existing bin/hachimitsu is outdated (missing --drain-file); rebuilding..."
            NEED_BUILD=1
        fi
    fi
    if [[ "$NEED_BUILD" -eq 1 ]]; then
        mkdir -p "$(dirname "$BIN_PATH")"
        echo "Building bin/hachimitsu..."
        (cd "$ROOT_DIR" && go build -trimpath -o "$BIN_PATH" ./cmd/hachimitsu)
    fi
else
    if [[ ! -x "$BIN_PATH" ]]; then
        echo "ERROR: specified binary not found or not executable: $BIN_PATH" >&2
        exit 1
    fi
    if ! "$BIN_PATH" --help 2>&1 | grep -q -- '--drain-file'; then
        echo "ERROR: specified binary does not support --drain-file: $BIN_PATH" >&2
        exit 1
    fi
fi

# 5. Prepare directories, log file, and unique drain file path
STAMP="$(date +%Y%m%d-%H%M%S)"
STARTED_AT="$(date +%Y-%m-%dT%H:%M:%S%z)"
RUN_ID="${STAMP}-$$-${RANDOM}"

if [[ -z "$LOG_FILE" ]]; then
    RESOLVED_LOG="$ROOT_DIR/logs/match/match-${STAMP}.log"
else
    RESOLVED_LOG="$(resolve_repo_path "$LOG_FILE")"
fi
DRAIN_FILE="$STATE_DIR/run-${RUN_ID}.drain"

RESOLVED_TRACE=""
if [[ -n "$TRACE_DIR" ]]; then
    RESOLVED_TRACE="$(resolve_repo_path "$TRACE_DIR")"
fi
RESOLVED_REPLAY=""
if [[ -n "$REPLAY_DIR" ]]; then
    RESOLVED_REPLAY="$(resolve_repo_path "$REPLAY_DIR")"
fi

mkdir -p "$STATE_DIR" "$(dirname "$RESOLVED_LOG")"
[[ -n "$RESOLVED_TRACE" ]] && mkdir -p "$RESOLVED_TRACE"
[[ -n "$RESOLVED_REPLAY" ]] && mkdir -p "$RESOLVED_REPLAY"

# 6. Assemble hachimitsu arguments (preserving resolveMatchRooms semantics)
CMD=("$BIN_PATH" "match-once" "--strategy" "$STRATEGY")
if [[ "$STRATEGY" == "rl" ]]; then
    CMD+=("--model" "$RESOLVED_MODEL")
fi
if [[ -n "$ORT_PROVIDER" ]]; then
    CMD+=("--ort-provider" "$ORT_PROVIDER")
fi
if [[ -n "$ROOMS" ]]; then
    CMD+=("--rooms" "$ROOMS")
fi
if [[ "$TARGET_ELO" != "0" ]]; then
    CMD+=("--target-elo" "$TARGET_ELO")
fi
CMD+=("--route" "$ROUTE")
if [[ -n "$RESOLVED_TRACE" ]]; then
    CMD+=("--trace-dir" "$RESOLVED_TRACE")
fi
if [[ -n "$RESOLVED_REPLAY" ]]; then
    CMD+=("--replay-dir" "$RESOLVED_REPLAY")
fi
CMD+=("--drain-file" "$DRAIN_FILE")

if [[ -n "$ROOMS" ]]; then
    if [[ "$ROOMS" == "0" ]]; then
        EFFECTIVE_ROOMS="unlimited"
    else
        EFFECTIVE_ROOMS="$ROOMS"
    fi
elif [[ "$TARGET_ELO" != "0" ]]; then
    EFFECTIVE_ROOMS="unlimited (auto via target-elo)"
else
    EFFECTIVE_ROOMS="1 (default)"
fi

# 7. Launch detached background process
if command -v setsid >/dev/null 2>&1; then
    (
        cd "$ROOT_DIR"
        exec nohup setsid "${CMD[@]}" </dev/null >>"$RESOLVED_LOG" 2>&1
    ) &
else
    (
        cd "$ROOT_DIR"
        exec nohup "${CMD[@]}" </dev/null >>"$RESOLVED_LOG" 2>&1
    ) &
fi
CHILD_PID=$!
disown "$CHILD_PID" 2>/dev/null || true

# Wait briefly for exec to complete so /proc/$CHILD_PID/comm reflects the target binary
EXPECTED_COMM="$(basename "$BIN_PATH")"
EXPECTED_COMM="${EXPECTED_COMM:0:15}"
for _ in 1 2 3 4 5 6 7 8 9 10; do
    if ! kill -0 "$CHILD_PID" 2>/dev/null; then
        break
    fi
    CUR_COMM="$(get_proc_comm "$CHILD_PID")"
    if [[ "$CUR_COMM" == "$EXPECTED_COMM" ]]; then
        break
    fi
    sleep 0.05
done

PROC_COMM="$(get_proc_comm "$CHILD_PID")"
[[ -z "$PROC_COMM" ]] && PROC_COMM="$EXPECTED_COMM"
PROC_STARTTIME="$(get_proc_starttime "$CHILD_PID")"

# Write state atomically
TMP_STATE="${STATE_FILE}.tmp.$$"
cat >"$TMP_STATE" <<EOF
PID=$CHILD_PID
PROCESS_NAME=$PROC_COMM
PROC_STARTTIME=$PROC_STARTTIME
RUN_ID=$RUN_ID
DRAIN_FILE=$DRAIN_FILE
LOG_FILE=$RESOLVED_LOG
TRACE_DIR=$RESOLVED_TRACE
REPLAY_DIR=$RESOLVED_REPLAY
STRATEGY=$STRATEGY
MODEL=$RESOLVED_MODEL
ROOMS=$EFFECTIVE_ROOMS
TARGET_ELO=$TARGET_ELO
ROUTE=$ROUTE
ORT_PROVIDER=$ORT_PROVIDER
STARTED_AT=$STARTED_AT
EOF
mv -f "$TMP_STATE" "$STATE_FILE"

# 8. Startup health check (~1.5s)
EXITED_EARLY=0
for _ in 1 2 3 4 5 6 7 8; do
    if ! is_tracked_process_running "$CHILD_PID" "$PROC_COMM" "$PROC_STARTTIME"; then
        EXITED_EARLY=1
        break
    fi
    sleep 0.2
done

if [[ "$EXITED_EARLY" -eq 1 ]]; then
    sleep 0.15
    rm -f "$DRAIN_FILE" "$STATE_FILE"
    if [[ -f "$RESOLVED_LOG" ]] && grep -qE "target elo already reached|match batch completed" "$RESOLVED_LOG" && ! grep -qF 'msg="bot stopped"' "$RESOLVED_LOG"; then
        echo "Background match process exited cleanly during startup."
        echo "--- Log output ($RESOLVED_LOG) ---"
        tail -n 30 "$RESOLVED_LOG"
        exit 0
    fi
    echo "ERROR: Background match process exited early during startup." >&2
    if [[ -f "$RESOLVED_LOG" ]]; then
        echo "--- Log output ($RESOLVED_LOG) ---" >&2
        tail -n 30 "$RESOLVED_LOG" >&2
    fi
    exit 1
fi

echo "Started Hachimitsu matchmaking in background."
echo "  PID:        $CHILD_PID"
echo "  Strategy:   $STRATEGY"
if [[ "$STRATEGY" == "rl" ]]; then
    echo "  Model:      $RESOLVED_MODEL"
fi
echo "  Rooms:      $EFFECTIVE_ROOMS"
if [[ "$TARGET_ELO" != "0" ]]; then
    echo "  Target ELO: $TARGET_ELO"
else
    echo "  Target ELO: off"
fi
echo "  Route:      $ROUTE"
[[ -n "$RESOLVED_TRACE" ]] && echo "  Trace dir:  $RESOLVED_TRACE"
[[ -n "$RESOLVED_REPLAY" ]] && echo "  Replay dir: $RESOLVED_REPLAY"
echo "  Log file:   $RESOLVED_LOG"
echo ""
echo "Follow logs:   tail -f \"$RESOLVED_LOG\""
echo "Graceful stop: ./scripts/pause-match.sh"
exit 0
