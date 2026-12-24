#!/usr/bin/env bash
# Gracefully drain and stop the running background Hachimitsu match process on Linux.
#
# Signals the background hachimitsu match-once process via its idempotent drain
# control file so it stops admitting new rooms, finishes the current room
# (including ELO settlement and replay archiving), and exits cleanly. By default,
# waits in the foreground streaming new log output until the process exits.
#
# Examples:
#   # Request graceful drain and wait until the current room finishes
#   ./scripts/pause-match.sh
#
#   # Request graceful drain and return immediately
#   ./scripts/pause-match.sh --no-wait
#
#   # Wait at most 10 minutes (does NOT kill the background bot on timeout)
#   ./scripts/pause-match.sh --timeout 600
#
#   # Force-terminate immediately (abandons in-progress room)
#   ./scripts/pause-match.sh --force

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="$ROOT_DIR/logs/match/state"
STATE_FILE="$STATE_DIR/current.state"

NO_WAIT=0
TIMEOUT_SEC=0
POLL_SEC=2
FORCE=0

usage() {
    cat <<'EOF'
Usage: ./scripts/pause-match.sh [options]

Options:
      --no-wait        Write the drain control file and return immediately without waiting.
      --timeout N      Max seconds to wait before returning (0 = unlimited; default: 0).
                       On timeout, returns exit code 124 without killing the background bot.
      --poll-sec N     Log/status polling interval in seconds (default: 2, min: 1).
      --force          Force-stop the background process immediately (abandons current room).
  -h, --help           Show this help message.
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
        --no-wait)
            NO_WAIT=1
            shift
            ;;
        --timeout)
            require_value "$@"
            TIMEOUT_SEC="$2"
            shift 2
            ;;
        --timeout=*)
            TIMEOUT_SEC="${1#*=}"
            shift
            ;;
        --poll-sec)
            require_value "$@"
            POLL_SEC="$2"
            shift 2
            ;;
        --poll-sec=*)
            POLL_SEC="${1#*=}"
            shift
            ;;
        --force)
            FORCE=1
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

if [[ ! "$TIMEOUT_SEC" =~ ^[0-9]+$ ]]; then
    echo "ERROR: --timeout must be a non-negative integer (got '$TIMEOUT_SEC')." >&2
    exit 2
fi
if [[ ! "$POLL_SEC" =~ ^[0-9]+$ || "$POLL_SEC" -lt 1 ]]; then
    echo "ERROR: --poll-sec must be an integer >= 1 (got '$POLL_SEC')." >&2
    exit 2
fi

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

get_file_size() {
    local f="$1"
    if [[ -z "$f" || ! -f "$f" ]]; then
        echo 0
        return
    fi
    wc -c < "$f" | awk '{print $1}'
}

LOG_OFFSET=0
print_new_log_bytes() {
    local f="$1" cur_size
    if [[ -z "$f" || ! -f "$f" ]]; then
        return 1
    fi
    cur_size="$(get_file_size "$f")"
    if (( cur_size < LOG_OFFSET )); then
        LOG_OFFSET=0
    fi
    if (( cur_size > LOG_OFFSET )); then
        tail -c "+$((LOG_OFFSET + 1))" "$f" 2>/dev/null || true
        LOG_OFFSET="$cur_size"
        return 0
    fi
    return 1
}

if [[ ! -f "$STATE_FILE" ]]; then
    echo "No running background match session found."
    exit 0
fi

TRACKED_PID="$(state_get "$STATE_FILE" "PID")"
PROC_COMM="$(state_get "$STATE_FILE" "PROCESS_NAME")"
PROC_STARTTIME="$(state_get "$STATE_FILE" "PROC_STARTTIME")"
DRAIN_FILE="$(state_get "$STATE_FILE" "DRAIN_FILE")"
LOG_FILE="$(state_get "$STATE_FILE" "LOG_FILE")"

if ! is_tracked_process_running "$TRACKED_PID" "$PROC_COMM" "$PROC_STARTTIME"; then
    echo "Background match process (PID ${TRACKED_PID:-unknown}) is already stopped."
    if [[ -n "$LOG_FILE" && -f "$LOG_FILE" ]]; then
        echo "Log file: $LOG_FILE"
        echo "--- Recent log lines ---"
        tail -n 10 "$LOG_FILE"
    fi
    [[ -n "$DRAIN_FILE" ]] && rm -f "$DRAIN_FILE"
    rm -f "$STATE_FILE"
    exit 0
fi

if [[ "$FORCE" -eq 1 ]]; then
    echo "Force-stopping background match process (PID $TRACKED_PID)..."
    # Send two SIGINTs (triggers hachimitsu's 2nd-interrupt immediate cancel and trace flush),
    # then fall back to SIGKILL if it does not exit within 5 seconds.
    kill -INT "$TRACKED_PID" 2>/dev/null || true
    sleep 0.3
    if is_tracked_process_running "$TRACKED_PID" "$PROC_COMM" "$PROC_STARTTIME"; then
        kill -INT "$TRACKED_PID" 2>/dev/null || true
    fi
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        if ! is_tracked_process_running "$TRACKED_PID" "$PROC_COMM" "$PROC_STARTTIME"; then
            break
        fi
        sleep 0.5
    done
    if is_tracked_process_running "$TRACKED_PID" "$PROC_COMM" "$PROC_STARTTIME"; then
        kill -KILL "$TRACKED_PID" 2>/dev/null || true
        sleep 0.2
    fi
    [[ -n "$DRAIN_FILE" ]] && rm -f "$DRAIN_FILE"
    rm -f "$STATE_FILE"
    echo "Background match process (PID $TRACKED_PID) terminated."
    [[ -n "$LOG_FILE" ]] && echo "Log file: $LOG_FILE"
    exit 0
fi

if [[ -z "$DRAIN_FILE" ]]; then
    echo "ERROR: state file $STATE_FILE does not contain DRAIN_FILE; cannot request graceful drain." >&2
    exit 1
fi

# Capture log byte offset right before creating the drain file so the drain log line is displayed
LOG_OFFSET="$(get_file_size "$LOG_FILE")"
mkdir -p "$(dirname "$DRAIN_FILE")"
if [[ ! -f "$DRAIN_FILE" ]]; then
    printf 'requested_at=%s\n' "$(date +%Y-%m-%dT%H:%M:%S%z)" > "$DRAIN_FILE"
    echo "Drain requested for background match process (PID $TRACKED_PID)."
else
    echo "Drain was already requested for background match process (PID $TRACKED_PID)."
fi

if [[ "$NO_WAIT" -eq 1 ]]; then
    echo "The bot will finish the current room (and replay archive) and exit cleanly."
    [[ -n "$LOG_FILE" ]] && echo "Log file: $LOG_FILE"
    exit 0
fi

echo "Waiting for the current room and replay archive to finish..."
echo "Tip: Press Ctrl+C to stop waiting; the background bot will continue draining safely."

on_wait_interrupt() {
    echo ""
    echo "Stopped waiting. Background process (PID $TRACKED_PID) is still draining and will exit after the current room finishes."
    [[ -n "$LOG_FILE" ]] && echo "Log file: $LOG_FILE"
    exit 130
}
trap on_wait_interrupt INT TERM

START_WAIT="$(date +%s)"
LAST_ACTIVITY="$START_WAIT"

while true; do
    if print_new_log_bytes "$LOG_FILE"; then
        LAST_ACTIVITY="$(date +%s)"
    fi
    if ! is_tracked_process_running "$TRACKED_PID" "$PROC_COMM" "$PROC_STARTTIME"; then
        break
    fi

    NOW_EPOCH="$(date +%s)"
    ELAPSED=$(( NOW_EPOCH - START_WAIT ))
    if (( TIMEOUT_SEC > 0 && ELAPSED >= TIMEOUT_SEC )); then
        echo "Timed out after ${TIMEOUT_SEC}s while waiting for PID $TRACKED_PID." >&2
        echo "The background process was NOT killed and is still draining. Log: $LOG_FILE" >&2
        exit 124
    fi
    if (( NOW_EPOCH - LAST_ACTIVITY >= 20 )); then
        echo "[$(date +%H:%M:%S)] Still waiting for PID $TRACKED_PID to finish current room (elapsed ${ELAPSED}s)..."
        LAST_ACTIVITY="$NOW_EPOCH"
    fi

    # Sleep in 1s chunks for responsive exit detection
    SLEPT=0
    while (( SLEPT < POLL_SEC )); do
        sleep 1
        SLEPT=$(( SLEPT + 1 ))
        if ! is_tracked_process_running "$TRACKED_PID" "$PROC_COMM" "$PROC_STARTTIME"; then
            break
        fi
    done
done

# Flush any remaining buffered log bytes
sleep 0.2
print_new_log_bytes "$LOG_FILE" || true

rm -f "$DRAIN_FILE" "$STATE_FILE"

if [[ -n "$LOG_FILE" && -f "$LOG_FILE" ]] && tail -n 20 "$LOG_FILE" | grep -qF 'msg="bot stopped"'; then
    echo "Background match process (PID $TRACKED_PID) exited with errors in log."
    echo "Log file: $LOG_FILE"
    exit 1
fi

echo "Background match process (PID $TRACKED_PID) paused and exited cleanly."
[[ -n "$LOG_FILE" ]] && echo "Log file: $LOG_FILE"
exit 0
