#!/bin/bash
set -e
file_id=$2

# 인자가 비어있는지 먼저 확인
if [ -z "$file_id" ]; then
    echo "사용법: $0 <file_id>"
    exit 1
fi

# 조건에 따라 env_file_name 설정
if [ "$file_id" = "qweb3.8-flash-next" ]; then
    env_file_name=".env.qwen3.8-flash-next"
elif [ "$file_id" = "qweb3.8-27b" ]; then
    env_file_name=".env.qweb3.8-27b"
elif [ "$file_id" = "inkling" ]; then
    env_file_name=".env.inkling-2-mini"
elif [ "$file_id" = "qwen4-35b-a3b" ] || [ "$file_id" = "qwen4" ]; then
    env_file_name=".env.qwen4-35b-a3b"
elif [ "$file_id" = "qwen4-35b-a3b-q8" ] || [ "$file_id" = "qwen4-q8" ]; then
    env_file_name=".env.qwen4-35b-a3b-q8"
else
    # 지정된 목록에 없으면 기본 규칙 적용
    env_file_name=".env.qwen3.8-flash-next"
fi

echo "선택된 환경 파일: $env_file_name"

# 공통 함수 정의
do_down() {
    echo "docker down"
    docker compose --env-file "$env_file_name" down
    echo "cache clear"
    sync
    echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
}

do_up() {
    echo "docker up"
    docker compose --env-file "$env_file_name" up -d
}

do_log() {
    docker compose --env-file "$env_file_name" logs -f
}

# 소문자로 변환 (대소문자 무시)
ACTION="${1,,}"

case "$ACTION" in
    down)
        do_down
        ;;
    up)
        do_up
        ;;
    restart)
        do_down
        do_up
        ;;
    log|logs)
        do_log
        ;;
    *)
        echo "Usage: $0 {down|up|restart|log}"
        exit 1
        ;;
esac

