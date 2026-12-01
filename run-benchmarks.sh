#!/usr/bin/env bash
# run-benchmarks.sh - One-command 7-benchmark launcher for Basalt
#
# Examples:
#   ./run-benchmarks.sh --preset pilot
#   ./run-benchmarks.sh --preset standard --bg
#   ./run-benchmarks.sh --tasks gsm8k,humaneval,niah --gsm8k-n 100 --humaneval-n 50 --niah-lengths 32000,128000
#   ./run-benchmarks.sh --env-file .env.inkling-2-mini --preset pilot

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

VENV_DIR="${VENV_DIR:-$HOME/venv}"
ENV_FILE=".env"
BG=0
PASS_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-file) ENV_FILE="$2"; shift 2 ;;
        --bg) BG=1; shift ;;
        *) PASS_ARGS+=("$1"); shift ;;
    esac
done

# Auto-load API_KEY, MODEL_ALIAS, PARALLEL from .env if present
if [[ -f "$ENV_FILE" ]]; then
    read_env() { grep -E "^$1=" "$ENV_FILE" | head -n1 | cut -d= -f2- | sed 's/#.*//' | tr -d '[:space:]'; }
    ENV_KEY="$(read_env API_KEY || true)"
    ENV_MODEL="$(read_env MODEL_ALIAS || true)"
    ENV_PAR="$(read_env PARALLEL || true)"
    [[ -n "$ENV_KEY" && -z "${OPENAI_API_KEY:-}" ]] && export OPENAI_API_KEY="$ENV_KEY"
    [[ -n "$ENV_MODEL" ]] && MODEL_DEFAULT="$ENV_MODEL"
    [[ -n "$ENV_PAR" ]] && PAR_DEFAULT="$ENV_PAR"
fi

# Auto-create venv & install deps if missing
if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
    echo "[setup] Creating venv at $VENV_DIR and installing dependencies..."
    python3 -m venv "$VENV_DIR"
    # shellcheck disable=SC1090
    source "$VENV_DIR/bin/activate"
    pip install -q --upgrade pip
    pip install -q "lm-eval[api]" datasets langdetect immutabledict nltk sympy
    python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"
else
    # shellcheck disable=SC1090
    source "$VENV_DIR/bin/activate"
fi

EXTRA=()
if [[ -n "${MODEL_DEFAULT:-}" ]] && [[ ! " ${PASS_ARGS[*]} " =~ " --model " ]]; then
    EXTRA+=(--model "$MODEL_DEFAULT")
fi
if [[ -n "${PAR_DEFAULT:-}" ]] && [[ ! " ${PASS_ARGS[*]} " =~ " --concurrency " ]]; then
    EXTRA+=(--concurrency "$PAR_DEFAULT")
fi

mkdir -p eval_results
TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="eval_results/run_${TS}.log"

if [[ "$BG" -eq 1 ]]; then
    nohup python -u tools/run_benchmarks.py "${EXTRA[@]}" "${PASS_ARGS[@]}" > "$LOG_FILE" 2>&1 < /dev/null &
    PID=$!
    echo "Started benchmark suite in background (PID=$PID)"
    echo "Monitor with: tail -f $REPO_DIR/$LOG_FILE"
else
    python -u tools/run_benchmarks.py "${EXTRA[@]}" "${PASS_ARGS[@]}"
fi
