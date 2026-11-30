#!/usr/bin/env bash
# setup-3060x2.sh - One-shot setup & launch script for Basalt on 2x RTX 3060 12GB (sm_86)
#
# Usage:
#   ./setup-3060x2.sh [profile]
#     profile: qwen3.8-flash-next (default) | inkling-2-mini | qwen3.8-27b
#
# Optional environment variables:
#   MODELS_DIR=/mnt2/adamant/models   Directory containing .basalt model files
#   API_KEY=<your-key>                API key written to newly created .env.* files
#   SKIP_BUILD=1                      Skip `docker compose build` if basalt:sm86 already exists
#   SKIP_KO_PATCH=1                   Skip Korean draft_vocab n_base patch

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

PROFILE="${1:-qwen3.8-flash-next}"
MODELS_DIR="${MODELS_DIR:-/mnt2/adamant/models}"

echo "============================================================"
echo " Basalt 2x RTX 3060 (sm_86) One-Shot Setup"
echo " Repo:       $REPO_DIR"
echo " Profile:    $PROFILE"
echo " Models Dir: $MODELS_DIR"
echo "============================================================"

# 1. Pre-flight checks
for cmd in nvidia-smi docker python3; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "[ERROR] Required command not found: $cmd" >&2
        exit 1
    fi
done

echo "[1/5] Checking GPUs & CPU..."
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "  vCPUs: $(nproc) (recommended: >= 12 physical cores for Qwen3.8-FN)"

# 2. Generate .env profile templates if missing
echo "[2/5] Preparing .env profile files..."
if [ -z "${API_KEY:-}" ]; then
    if [ -f ".env.qwen3.8-flash-next" ]; then
        API_KEY="$(grep -E '^API_KEY=' .env.qwen3.8-flash-next | head -n1 | cut -d= -f2- | tr -d '[:space:]')"
    else
        API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
        echo "  Generated new API_KEY: $API_KEY"
    fi
fi

create_env_if_missing() {
    local file="$1"
    local content="$2"
    if [ ! -f "$file" ]; then
        printf '%s\n' "$content" > "$file"
        chmod 600 "$file"
        echo "  Created $file"
    else
        echo "  Keeping existing $file"
    fi
}

create_env_if_missing ".env.qwen3.8-flash-next" "API_KEY=${API_KEY}
MODELS_DIR=${MODELS_DIR}
MODEL=Qwen3.8-FN-NVFP4-DQ8
MODEL_ALIAS=qwen3.8-flash-next
GPU_MODE=peer
GPU_SHARE=
MAX_LEN=266144
PARALLEL=2
KV_RESIDENT=32768
KV_CACHE=int8
SPEC=MTP
DRAFT_TOKENS=7
VISION=ON"

create_env_if_missing ".env.inkling-2-mini" "API_KEY=${API_KEY}
MODELS_DIR=${MODELS_DIR}
MODEL=Inkling-2-Mini-NVFP4-MX8
MODEL_ALIAS=inkling-2-mini
GPU_MODE=peer
GPU_SHARE=
MAX_LEN=131072
PARALLEL=2
KV_RESIDENT=0
KV_CACHE=fp8
SPEC=DSpark
DRAFT_TOKENS=7
VISION=ON"

create_env_if_missing ".env.qwen3.8-27b" "API_KEY=${API_KEY}
MODELS_DIR=${MODELS_DIR}
MODEL=Qwen3.8-27B-QUASAR-NVFP4
MODEL_ALIAS=qwen3.8-27b
GPU_MODE=split
GPU_SHARE=48,52
MAX_LEN=131072
PARALLEL=1
KV_RESIDENT=4096
KV_CACHE=int8
SPEC=DFlash
DRAFT_TOKENS=7
VISION=ON"

ENV_FILE=".env.${PROFILE}"
if [ ! -f "$ENV_FILE" ]; then
    echo "[ERROR] Unknown profile '$PROFILE' ($ENV_FILE not found)" >&2
    exit 1
fi

# 3. Apply Korean draft_vocab patch to Qwen3.8-FN (idempotent)
echo "[3/5] Checking Korean draft_vocab patch..."
QFN_MODEL="${MODELS_DIR}/Qwen3.8-FN-NVFP4-DQ8.basalt"
if [ "${SKIP_KO_PATCH:-0}" != "1" ] && [ -f "$QFN_MODEL" ]; then
    if python3 tools/patch_ko_draft_vocab.py "$QFN_MODEL" --check | grep -q "UNPATCHED"; then
        echo "  Applying Korean Hangul n_base patch (backup -> ${MODELS_DIR}/draft_vocab_backup)..."
        if [ -w "$QFN_MODEL" ]; then
            python3 tools/patch_ko_draft_vocab.py "$QFN_MODEL" --apply
        else
            sudo python3 tools/patch_ko_draft_vocab.py "$QFN_MODEL" --apply
        fi
    else
        echo "  Korean draft_vocab already patched."
    fi
else
    echo "  Skipped (model not found or SKIP_KO_PATCH=1)."
fi

# 4. Build Docker image (CUDA 13.0.3 + sm_86 + FFmpeg 6 runtime)
echo "[4/5] Building Docker image (basalt:sm86)..."
if [ "${SKIP_BUILD:-0}" = "1" ] && docker image inspect basalt:sm86 >/dev/null 2>&1; then
    echo "  Skipping build (SKIP_BUILD=1 and basalt:sm86 exists)."
else
    docker compose build
fi

# 5. Launch container
echo "[5/5] Starting Basalt container with $ENV_FILE..."
mkdir -p cache
cp "$ENV_FILE" .env
chmod 600 .env
docker compose --env-file "$ENV_FILE" up -d --force-recreate

echo ""
echo "Done! Follow startup logs with:"
echo "  docker logs -f basalt"
