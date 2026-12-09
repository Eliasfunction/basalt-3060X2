#!/usr/bin/env bash
# ==============================================================================
# Basalt 2x RTX 3060 (sm_86) All-in-One Setup & Model Patcher
#
# Usage:
#   ./setup.sh                                   # 전체 적용 (all)
#   ./setup.sh all                               # 전체 적용
#   ./setup.sh mtp                               # Qwen4 공식 신규 MTP-v2만 적용
#   ./setup.sh draft_vocab                       # 한글 draft_vocab n_base 승격만 적용
#   ./setup.sh mlfix                             # MLfix v3.1 (lm_head 병합)만 적용
#   ./setup.sh refusal                           # Control Vector(REFUSAL) 확인/다운로드 및 .env 안내
#   ./setup.sh mtp draft_vocab mlfix             # 원하는 항목만 조합 실행 가능
#   ./setup.sh --check                           # 수정 없이 현재 패치 상태만 점검
#
# Options:
#   --model PATH             특정 .basalt 파일만 대상 (여러 번 지정 가능)
#   --models-dir DIR         모델 디렉토리 (기본값: $MODELS_DIR 또는 /mnt2/basalt/models)
#   --nvfp4-format old|new   자동 다운로드할 Qwen4 NVFP4 포맷 (기본값: old = 43GiB ~90-100 t/s)
#                            new = v0.7.1 --one-copy 32GiB (~78-85 t/s)
#   --cache-dir DIR          임시 다운로드/빌드 캐시 경로 (기본값: /tmp/basalt_setup_cache)
#   --hf-token TOKEN         HuggingFace 토큰 (기본값: $HF_TOKEN)
#   --python PATH            numpy가 설치된 Python 3 경로 (미지정 시 자동 탐색/venv 생성)
#   --no-cleanup             임시 캐시 디렉토리 유지
#   --check                  읽기 전용 상태 점검
#   -h, --help               도움말 출력
# ==============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${MODELS_DIR:-/mnt2/basalt/models}"
NVFP4_FORMAT="old"
CACHE_DIR="/tmp/basalt_setup_cache"
HF_TOKEN="${HF_TOKEN:-}"
PYTHON_BIN=""
CHECK_ONLY=0
NO_CLEANUP=0
EXPLICIT_MODELS=()
ACTIONS=()

# Official HuggingFace URLs
URL_NVFP4_OLD="https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/resolve/03fa7457eda12655d96f8aa13cfe3b5852ff6f0c/Qwen4-35B-A3B-NVFP4.basalt"
URL_NVFP4_NEW="https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/resolve/main/Qwen4-35B-A3B-NVFP4.basalt"
URL_CVEC_QWEN4="https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/resolve/main/Qwen4-35B-A3B-refusal-projection.unit.gguf"

usage() {
    sed -n '2,27p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        all|mtp|draft_vocab|mlfix|refusal|download|build)
            ACTIONS+=("$1"); shift ;;
        --model)
            EXPLICIT_MODELS+=("$2"); shift 2 ;;
        --models-dir)
            MODELS_DIR="$2"; shift 2 ;;
        --nvfp4-format)
            NVFP4_FORMAT="$2"; shift 2 ;;
        --cache-dir)
            CACHE_DIR="$2"; shift 2 ;;
        --hf-token)
            HF_TOKEN="$2"; shift 2 ;;
        --python)
            PYTHON_BIN="$2"; shift 2 ;;
        --no-cleanup)
            NO_CLEANUP=1; shift ;;
        --check)
            CHECK_ONLY=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "[error] 알 수 없는 인자: $1" >&2
            usage; exit 2 ;;
    esac
done

# 인자가 없으면 전체 적용 (all)
if [[ ${#ACTIONS[@]} -eq 0 ]]; then
    ACTIONS=("all")
fi

DO_BUILD=0
DO_DOWNLOAD=0
DO_MTP=0
DO_DRAFT_VOCAB=0
DO_MLFIX=0
DO_REFUSAL=0
IS_ALL=0

for act in "${ACTIONS[@]}"; do
    case "$act" in
        all)
            IS_ALL=1
            DO_BUILD=1; DO_DOWNLOAD=1; DO_MTP=1; DO_DRAFT_VOCAB=1; DO_MLFIX=1; DO_REFUSAL=1 ;;
        build)       DO_BUILD=1 ;;
        download)    DO_DOWNLOAD=1 ;;
        mtp)         DO_MTP=1 ;;
        draft_vocab) DO_DRAFT_VOCAB=1 ;;
        mlfix)       DO_MLFIX=1 ;;
        refusal)     DO_REFUSAL=1 ;;
    esac
done

SUDO=""
if [[ ${EUID:-$(id -u)} -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
fi

log() { printf '\n\033[1;36m[setup]\033[0m %s\n' "$*"; }

# Ensure Python 3 with numpy
ensure_python() {
    if [[ -n "$PYTHON_BIN" ]]; then
        if "$PYTHON_BIN" -c "import numpy" 2>/dev/null; then
            return 0
        fi
        echo "[error] 지정한 Python($PYTHON_BIN)에 numpy가 없습니다." >&2
        exit 1
    fi
    for cand in "$REPO_DIR/.venv/bin/python3" "$HOME/venv/bin/python3" "$HOME/.venv/bin/python3" "$(command -v python3 || true)"; do
        if [[ -n "$cand" && -x "$cand" ]] && "$cand" -c "import numpy" 2>/dev/null; then
            PYTHON_BIN="$cand"
            return 0
        fi
    done
    if [[ $CHECK_ONLY -eq 1 ]]; then
        PYTHON_BIN="$(command -v python3)"
        return 0
    fi
    log "numpy가 설치된 Python 환경이 없어 $REPO_DIR/.venv 를 생성합니다..."
    python3 -m venv "$REPO_DIR/.venv"
    "$REPO_DIR/.venv/bin/pip" install --quiet --upgrade pip numpy
    PYTHON_BIN="$REPO_DIR/.venv/bin/python3"
}

# Stop running basalt container before in-place model patching
CONTAINER_STOPPED=0
stop_container_if_running() {
    if [[ $CHECK_ONLY -eq 1 || $CONTAINER_STOPPED -eq 1 ]]; then
        return 0
    fi
    if command -v docker >/dev/null 2>&1; then
        if $SUDO docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "basalt"; then
            log "인플레이스 모델 패치를 위해 실행 중인 basalt 컨테이너를 잠시 중지합니다..."
            $SUDO docker stop basalt >/dev/null
            CONTAINER_STOPPED=1
        fi
    fi
}

download_file() {
    local url="$1"
    local dst="$2"
    mkdir -p "$(dirname "$dst")"
    local auth_args=()
    if [[ -n "$HF_TOKEN" ]]; then
        auth_args=(-H "Authorization: Bearer $HF_TOKEN")
    fi
    log "다운로드 시작: $dst"
    echo "  URL: $url"
    if command -v curl >/dev/null 2>&1; then
        $SUDO curl -L -C - --fail --progress-bar "${auth_args[@]}" -o "${dst}.part" "$url"
        $SUDO mv -f "${dst}.part" "$dst"
    elif command -v wget >/dev/null 2>&1; then
        if [[ -n "$HF_TOKEN" ]]; then
            $SUDO wget -c --header="Authorization: Bearer $HF_TOKEN" -O "${dst}.part" "$url"
        else
            $SUDO wget -c -O "${dst}.part" "$url"
        fi
        $SUDO mv -f "${dst}.part" "$dst"
    else
        echo "[error] curl 또는 wget이 필요합니다." >&2
        exit 1
    fi
}

# Resolve target model files
resolve_qwen4_models() {
    if [[ ${#EXPLICIT_MODELS[@]} -gt 0 ]]; then
        printf '%s\n' "${EXPLICIT_MODELS[@]}"
        return 0
    fi
    shopt -s nullglob
    local found=("$MODELS_DIR"/Qwen4*.basalt "$MODELS_DIR"/qwen4*.basalt)
    shopt -u nullglob
    if [[ ${#found[@]} -gt 0 ]]; then
        printf '%s\n' "${found[@]}"
    fi
}

resolve_draft_vocab_models() {
    if [[ ${#EXPLICIT_MODELS[@]} -gt 0 ]]; then
        printf '%s\n' "${EXPLICIT_MODELS[@]}"
        return 0
    fi
    shopt -s nullglob
    local found=("$MODELS_DIR"/*.basalt)
    shopt -u nullglob
    if [[ ${#found[@]} -gt 0 ]]; then
        printf '%s\n' "${found[@]}"
    fi
}

# ==============================================================================
# Step 1: Docker image build (basalt:sm86)
# ==============================================================================
if [[ $DO_BUILD -eq 1 ]]; then
    if [[ $CHECK_ONLY -eq 1 ]]; then
        log "[check] Docker 이미지 확인:"
        $SUDO docker images basalt:sm86 || true
    else
        log "basalt:sm86 Docker 이미지를 빌드합니다..."
        mkdir -p "$REPO_DIR/cache" "$MODELS_DIR"
        (cd "$REPO_DIR" && $SUDO docker compose build)
    fi
fi

# ==============================================================================
# Step 2: Auto-download Qwen4-35B-A3B-NVFP4.basalt if missing
# ==============================================================================
if [[ $DO_DOWNLOAD -eq 1 ]]; then
    $SUDO mkdir -p "$MODELS_DIR"
    mapfile -t existing_q4 < <(resolve_qwen4_models)
    if [[ ${#existing_q4[@]} -eq 0 ]]; then
        if [[ "$NVFP4_FORMAT" == "new" ]]; then
            target_url="$URL_NVFP4_NEW"
            target_file="$MODELS_DIR/Qwen4-35B-A3B-NVFP4.basalt"
        else
            target_url="$URL_NVFP4_OLD"
            target_file="$MODELS_DIR/Qwen4-35B-A3B-NVFP4-V1.basalt"
        fi
        if [[ $CHECK_ONLY -eq 1 ]]; then
            log "[check] 모델 없음 — 다운로드 예정: $target_file ($NVFP4_FORMAT)"
        else
            download_file "$target_url" "$target_file"
        fi
    else
        log "기존 Qwen4 모델 감지됨 (다운로드 생략): ${existing_q4[*]}"
    fi
fi

# ==============================================================================
# Step 3: MTP-v2 patch
# ==============================================================================
if [[ $DO_MTP -eq 1 ]]; then
    ensure_python
    mapfile -t q4_models < <(resolve_qwen4_models)
    if [[ ${#q4_models[@]} -eq 0 ]]; then
        log "[mtp] 대상 Qwen4 .basalt 모델이 없습니다. (--model 또는 download 실행 필요)"
    else
        stop_container_if_running
        check_flag=()
        [[ $CHECK_ONLY -eq 1 ]] && check_flag=(--check)
        token_flag=()
        [[ -n "$HF_TOKEN" ]] && token_flag=(--hf-token "$HF_TOKEN")
        for m in "${q4_models[@]}"; do
            log "[mtp] 대상: $m"
            $SUDO "$PYTHON_BIN" "$REPO_DIR/tools/patch_basalt_model.py" mtp "$m" \
                --cache-dir "$CACHE_DIR" "${token_flag[@]}" "${check_flag[@]}"
        done
    fi
fi

# ==============================================================================
# Step 4: Korean draft_vocab n_base promotion
# ==============================================================================
if [[ $DO_DRAFT_VOCAB -eq 1 ]]; then
    ensure_python
    mapfile -t dv_models < <(resolve_draft_vocab_models)
    if [[ ${#dv_models[@]} -eq 0 ]]; then
        log "[draft_vocab] 대상 .basalt 모델이 없습니다."
    else
        stop_container_if_running
        for m in "${dv_models[@]}"; do
            # Check if model has mtp/draft_vocab section first
            if ! "$PYTHON_BIN" -c "import sys; sys.path.insert(0, '$REPO_DIR/tools'); import model_file; sys.exit(0 if 'mtp/draft_vocab' in model_file.ModelFile('$m').sections else 1)" 2>/dev/null; then
                echo "[draft_vocab] SKIP (mtp/draft_vocab 섹션 없음): $(basename "$m")"
                continue
            fi
            log "[draft_vocab] 대상: $m"
            if [[ $CHECK_ONLY -eq 1 ]]; then
                "$PYTHON_BIN" "$REPO_DIR/tools/patch_ko_draft_vocab.py" "$m" --check
            else
                bak_dir="$(dirname "$m")/draft_vocab_backup_$(basename "$m" .basalt)"
                $SUDO "$PYTHON_BIN" "$REPO_DIR/tools/patch_ko_draft_vocab.py" "$m" --apply --backup-dir "$bak_dir"
            fi
        done
    fi
fi

# ==============================================================================
# Step 5: MLfix v3.1 (lm_head LoRA merge & patch)
# ==============================================================================
if [[ $DO_MLFIX -eq 1 ]]; then
    ensure_python
    mapfile -t q4_models < <(resolve_qwen4_models)
    if [[ ${#q4_models[@]} -eq 0 ]]; then
        log "[mlfix] 대상 Qwen4 .basalt 모델이 없습니다."
    else
        stop_container_if_running
        check_flag=()
        [[ $CHECK_ONLY -eq 1 ]] && check_flag=(--check)
        token_flag=()
        [[ -n "$HF_TOKEN" ]] && token_flag=(--hf-token "$HF_TOKEN")
        for m in "${q4_models[@]}"; do
            log "[mlfix] 대상: $m"
            $SUDO "$PYTHON_BIN" "$REPO_DIR/tools/patch_basalt_model.py" mlfix "$m" \
                --cache-dir "$CACHE_DIR" "${token_flag[@]}" "${check_flag[@]}"
        done
    fi
fi

# ==============================================================================
# Step 6: Refusal Control Vectors & .env setup
# ==============================================================================
if [[ $DO_REFUSAL -eq 1 ]]; then
    cvec_dir="$REPO_DIR/data/control-vectors"
    mkdir -p "$cvec_dir"
    q4_vec="$cvec_dir/Qwen4-35B-A3B-refusal-projection.unit.gguf"
    q38_vec="$cvec_dir/Qwen3.8-Flash-Next-experimental-speed-projection.gguf"

    log "[refusal] Control Vector 점검 ($cvec_dir)"
    if [[ -f "$q4_vec" ]]; then
        echo "  OK: $(basename "$q4_vec") ($(du -h "$q4_vec" | awk '{print $1}'))"
    elif [[ $CHECK_ONLY -eq 1 ]]; then
        echo "  MISSING: $(basename "$q4_vec")"
    else
        download_file "$URL_CVEC_QWEN4" "$q4_vec"
    fi
    if [[ -f "$q38_vec" ]]; then
        echo "  OK: $(basename "$q38_vec") ($(du -h "$q38_vec" | awk '{print $1}'))"
    else
        echo "  INFO: $(basename "$q38_vec") 없음 (Qwen3.8-FN 사용 시 필요)"
    fi

    # Create default .env.qwen4-35b-a3b-nvfp4-p1 if missing
    env_file="$REPO_DIR/.env.qwen4-35b-a3b-nvfp4-p1"
    if [[ ! -f "$env_file" && $CHECK_ONLY -eq 0 ]]; then
        default_model="Qwen4-35B-A3B-NVFP4-V1"
        if [[ ! -f "$MODELS_DIR/${default_model}.basalt" && -f "$MODELS_DIR/Qwen4-35B-A3B-NVFP4.basalt" ]]; then
            default_model="Qwen4-35B-A3B-NVFP4"
        fi
        ref_val="OFF"
        [[ $IS_ALL -eq 0 ]] && ref_val="ON"
        cat <<ENVEOF | $SUDO tee "$env_file" >/dev/null
MODELS_DIR=$MODELS_DIR
BASALT_PORT=8080
API_KEY=change-me-to-your-api-key
MODEL=$default_model
MODEL_ALIAS=qwen4-35b-a3b
GPU_MODE=peer
PARALLEL=1
MAX_LEN=524288
KV_CACHE=int8
KV_RESIDENT=32768
SPEC=MTP
DRAFT_TOKENS=7
# DRAFTER=dflash2
PLE_IO=ram
VISION=ON
HANJA_FILTER=OFF
REFUSAL=$ref_val
REFUSAL_SCALE=1.0
FIT_MAX_TOKENS=ON
THINKING_LOOP_TOKENS=64
FORCE_CALL_ON_REOPEN=ON
CACHE_EVICTION=value
ENVEOF
        $SUDO chmod 600 "$env_file"
        log "기본 프로파일 생성 완료: $env_file (REFUSAL=$ref_val)"
    elif [[ -f "$env_file" && $IS_ALL -eq 0 && $CHECK_ONLY -eq 0 ]]; then
        # Explicit `./setup.sh refusal` toggles REFUSAL=ON in the active Qwen4 .env
        $SUDO python3 - "$env_file" <<'PY'
import sys
p = sys.argv[1]
lines = open(p, "r", encoding="utf-8").readlines()
out, found = [], False
for ln in lines:
    if ln.startswith("REFUSAL="):
        out.append("REFUSAL=ON\n"); found = True
    else:
        out.append(ln)
if not found:
    out.append("REFUSAL=ON\n")
open(p, "w", encoding="utf-8").writelines(out)
PY
        log "$env_file 에 REFUSAL=ON 적용 완료 (끄려면 REFUSAL=OFF 또는 API 요청에 experimental_speed_projection: false)"
    else
        echo "  INFO: .env 파일에서 REFUSAL=ON (및 REFUSAL_SCALE=0.6~1.0)으로 제어 가능합니다."
    fi
fi

# Cleanup temp cache unless --no-cleanup
if [[ $NO_CLEANUP -eq 0 && $CHECK_ONLY -eq 0 && -d "$CACHE_DIR" ]]; then
    log "임시 캐시 정리: $CACHE_DIR"
    $SUDO rm -rf "$CACHE_DIR"
fi

if [[ $CONTAINER_STOPPED -eq 1 ]]; then
    log "패치 완료! 아래 명령어로 컨테이너를 다시 기동하세요:"
    echo "  sudo docker compose --env-file .env.qwen4-35b-a3b-nvfp4-p1 up -d"
else
    log "작업이 모두 완료되었습니다!"
fi
