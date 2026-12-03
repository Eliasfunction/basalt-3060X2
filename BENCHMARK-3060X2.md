# Basalt 7대 품질·성능 벤치마크 가이드 (`BENCHMARK-3060X2.md`)

이 문서는 `basalt-3060X2` (및 모든 OpenAI 호환 로컬 LLM 서버)의 **코딩·수학·영어·한국어·지시이행·고난도추론·긴컨텍스트** 7개 핵심 영역을 단일 스크립트로 평가하는 방법과 각 데이터셋·채점 방식을 설명합니다.

---

## 1. 7가지 벤치마크 및 데이터셋 상세 설명

| # | 태스크 키 | 공식 데이터셋 (HuggingFace) | 전체 문제 수 | 측정 역량 | 채점 방식 |
| :-: | :--- | :--- | :---: | :--- | :--- |
| **1** | `humaneval` | [`openai/openai_humaneval`](https://huggingface.co/datasets/openai/openai_humaneval) | **164** | 파이썬 알고리즘·코드 생성 | 생성 코드에서 ` ```python``` ` 블록 추출 후 공식 단위 테스트(`check(entry_point)`)를 격리 서브프로세스(5초 타임아웃)로 실행 → **`pass@1`** |
| **2** | `gsm8k` | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) (`main/test`) | **1,319** | 초·중등 서술형 수학 다단계 추론 | `\boxed{...}` / `####` / 마지막 숫자 정규화 비교 → **`exact_match`** |
| **3** | `mmlu_pro` | [`TIGER-Lab/MMLU-Pro`](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (`test`) | **12,032** (14개 과목) | 고난도 영어 종합 추론 (10지선다 A~J) | 14개 카테고리 균등 층화 샘플링, `\boxed{X}` / 최종 선택지 추출 → **`accuracy`** |
| **4** | `kmmlu` | [`HAERAE-HUB/KMMLU`](https://huggingface.co/datasets/HAERAE-HUB/KMMLU) (`test`) | **35,000+** (45개 과목) | 한국어 전문·교양 지식 (4지선다 A~D) | 45개 과목 균등 층화 샘플링, 한국어 프롬프트 + `\boxed{X}` 추출 → **`accuracy`** |
| **5** | `ifeval` | [`google/IFEval`](https://huggingface.co/datasets/google/IFEval) (`train`) | **541** | 지시·포맷 제약 준수율 (JSON, 단어/문단 수, 키워드 포함·금지 등) | EleutherAI `lm_eval` 공식 IFEval 검증기 호출 → **`prompt_level_strict_acc`**, **`inst_level_strict_acc`**, **`loose_acc`** |
| **6-a** | `gpqa` | [`fingertap/GPQA-Diamond`](https://huggingface.co/datasets/fingertap/GPQA-Diamond) (`test`) | **198** | 대학원 박사급 물리·화학·생물학 추론 (4지선다) | `max_tokens=4096` 추론 후 `\boxed{A-D}` 추출 → **`accuracy`** |
| **6-b** | `math500` | [`HuggingFaceH4/MATH-500`](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) (`test`) | **500** | 경시대회급 수학 (대수·기하·정수론·미적분) | `\boxed{...}` 추출 후 LaTeX 정규화 + **SymPy 수식 동치 검증** → **`accuracy`** |
| **7** | `niah` | 자체 생성 장문 아카이브 (Needle-in-a-Haystack) | **12** (4길이×3깊이) | **32K~200K+ 긴 컨텍스트** 정보 검색 및 `int8` KV / `kv-resident` 스트리밍 무결성 | 32K/64K/128K/200K 문서의 10%·50%·90% 지점에 고유 패스코드 삽입 후 정확 일치 판정 → **`pass rate`** |

---

## 2. 샘플 수(`--limit`) 선택 가이드 (오차 vs 소요 시간)

이항 분포 기준 95% 신뢰구간 오차($\approx \pm 2\sqrt{p(1-p)/N}$):

| 프리셋 (`--preset`) | 문제 수 구성 | 예상 오차 | 예상 시간 (`PARALLEL=2`) | 용도 |
| :--- | :--- | :---: | :---: | :--- |
| **`pilot`** | 각 10~14문제 + NIAH(32K, 64K) | ±15~22% | **~5~10분** | 새 모델/설정 기동 직후 파싱·정상 동작 빠른 점검 |
| **`standard`** *(기본 권장)* | HumanEval 164(전체), GSM8K 500, MMLU-Pro 504, KMMLU 495, IFEval 541(전체), GPQA 198(전체), MATH-500 500(전체), NIAH 12(32K~200K) | **±3~4%** | **~9~10시간** *(4대 기본만 약 5.5시간)* | 모델·양자화 간 정밀 비교 |
| **`full`** | 전 태스크 100% 전체 문제 + NIAH 250K 포함 | ±1~2% | 수십 시간 | 공식 리더보드급 전체 측정 |

---

## 3. 간편 실행 방법 (`run-benchmarks.sh` / `tools/run_benchmarks.py`)

`run-benchmarks.sh`는 `.env`에서 `API_KEY`, `MODEL_ALIAS`, `PARALLEL`을 자동으로 읽어오며, `~/venv`가 없으면 자동으로 생성하고 필요한 패키지(`lm-eval[api]`, `datasets`, `langdetect`, `immutabledict`, `nltk`, `sympy`)를 설치합니다.

### 3.1 프리셋으로 한 번에 실행
```bash
# 1) 5~10분 빠른 점검 (7개 전체 파일럿)
./run-benchmarks.sh --preset pilot

# 2) N=500 정밀 비교 전체를 백그라운드(--bg)로 실행
./run-benchmarks.sh --preset standard --bg

# 3) 다른 모델(.env 프로파일) 평가
./run-benchmarks.sh --env-file .env.inkling-2-mini --preset pilot
```

### 3.2 원하는 항목과 문제 수 직접 지정
모든 태스크는 `--<태스크>-n <문제수>`로 원하는 개수만큼 지정할 수 있습니다 (`0` 입력 시 전체 문제 실행).

```bash
# 예 1: 기본 4종만 지정 문제 수로 실행
./run-benchmarks.sh \
  --tasks humaneval,gsm8k,mmlu_pro,kmmlu \
  --humaneval-n 164 \
  --gsm8k-n 500 \
  --mmlu-pro-n 504 \
  --kmmlu-n 495 \
  --bg

# 예 2: 추가 3종 (IFEval + GPQA-Diamond + MATH-500 + NIAH)만 지정 문제 수로 실행
./run-benchmarks.sh \
  --tasks ifeval,gpqa,math500,niah \
  --ifeval-n 200 \
  --gpqa-n 198 \
  --math500-n 200 \
  --niah-lengths 32000,64000,128000,200000 \
  --niah-depths 0.1,0.5,0.9 \
  --bg

# 예 3: 외부 서버(예: HyperQwen vLLM 18020 포트)에 직접 실행
python tools/run_benchmarks.py \
  --base-url http://127.0.0.1:18020/v1/chat/completions \
  --api-key YOUR_KEY \
  --model qwen3.8-27b \
  --concurrency 4 \
  --tasks humaneval,gsm8k,kmmlu \
  --humaneval-n 50 --gsm8k-n 100 --kmmlu-n 90
```

### 3.3 결과 저장 및 모니터링
- 각 태스크가 끝날 때마다 `eval_results/bench_<모델>_<프리셋>_<타임스탬프>.json`에 중간 결과가 자동 저장됩니다.
- `--bg` 실행 시 출력되는 로그 파일(`eval_results/run_*.log`)을 `tail -f`로 실시간 확인할 수 있습니다.

---

## 4. 실측 기준 결과 (`Qwen3.8-FN-NVFP4-DQ8`, 2× RTX 3060 12GB + 12 vCPU)

| 벤치마크 | 샘플 수 | 정답 / 전체 | **점수** | 소요 시간 |
| :--- | :---: | :---: | :---: | :---: |
| **HumanEval** (`pass@1`) | 전체 | 156 / 164 | **95.12%** | 36.7분 |
| **GSM8K** | 500 | 486 / 500 | **97.20%** | 57.1분 |
| **MMLU-Pro** (14과목 균등) | 504 | 424 / 504 | **84.13%** | 113.8분 |
| **KMMLU** (44과목 균등) | 484 | 398 / 484 | **82.23%** | 125.0분 |
| **NIAH** (`32K / 64K / 128K / 219K` × `10/50/90%`) | 12 | 12 / 12 | **100.00%** | 21.8분 |
| **IFEval** (공식 `lm_eval`, Prompt/Inst Strict & Loose) | 전체 (541) | 541 prompts | **88.35% / 91.49%** (Loose: **90.94% / 93.41%**) | ~152분 |
| **GPQA-Diamond** (박사급 과학 추론) | 전체 | 171 / 198 | **86.36%** | 122.7분 |
| **MATH-500** (경시대회급 수학) | 전체 | 441 / 500 | **88.20%** | 160.7분 |
| **IFBench** | 전체 | 230 / 300 | **79.7%** | 320.7분 |
| **LiveCodeBench v6** | 전체 | 65 / 175 | **86.7%** | 100.7분(진행중) |
