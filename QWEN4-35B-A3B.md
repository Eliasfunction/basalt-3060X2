# Qwen4-35B-A3B (UD-Q4_K_XL / UD-Q8_K_XL) on Basalt RTX 3060×2 (`sm_86`)

이 문서는 **NVIDIA RTX 3060 12GB × 2 (`sm_86`)** 환경에서 `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`, `UD-Q8_K_XL`) 모델을 **Vision (`mmproj-BF16.gguf`)** 및 **MTP Speculative Decoding (`SPEC=MTP`)**까지 모두 활성화해 `basalt`로 구동한 작업 내역과 실측 벤치마크 결과를 정리한 가이드입니다.

---

## 1. 테스트 환경

| 항목 | 사양 |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3060 12GB × 2 (`sm_86`, 총 24 GB VRAM, `GPU_MODE=peer`, PCIe H→D `12.3 GB/s`) |
| **CPU / RAM** | x86-64 (AVX-2, AVX-512 미지원) / 125 GiB RAM |
| **CUDA / Basalt** | CUDA 13.0 (`sm_86`) / `basalt v0.6.2` (`sm86-rtx3060` 브랜치 + upstream PR #1242, #1258 병합) |
| **컨텍스트 / KV** | `MAX_LEN=1048576` (1M), `KV_CACHE=int8`, `KV_RESIDENT=32768`, `PARALLEL=1` |
| **Draft / Vision** | `SPEC=MTP` (`DRAFT_TOKENS=3`, `win=4`), `VISION=ON` (`vision=dynamic`, `gpu0`) |

---

## 2. 적용된 코드 및 설정 변경 사항

### 2.1 Upstream 및 PR #1258 병합
- `jesdga95/basalt` `main` (PR #1242: Qwen4-MoE 엔진·컨버터·토크나이저·채팅 템플릿 지원) 및 **PR #1258** (`qwen4exp: run llama.cpp's Qwen4-35B-A3B GGUFs`)을 `sm86-rtx3060` 브랜치에 병합했습니다.
  - `blk_count=41` 중 `nextn_predict_layers=1` 분리 처리 (`meta.hpp`, `tools/convert/arch/qwen4exp.py`)
  - `Q5_K` (`ggml type 13`) expert down 커널 추가 (`src/kernels/cuda/iq_kernels.cu`)
  - 512-wide `Q6_K` expert 경로 허용 (`src/models/qwen4exp/load/qfn_run.cpp`)
  - `data/profiles/qwen4exp-41x256.prof` 초기 프로파일 포함
- 기존 `sm86-rtx3060` 전용 패치(`Dockerfile` Ninja 빌드, Cascade Lake AVX-512 VNNI 분기, `hy4flash` sm_86 가드, `inkling2` peer stride)와의 4개 충돌을 병합 해결했습니다.

### 2.2 Qwen4-35B-A3B MTP (Draft) 활성화 패치
- PR #1258 시점에서는 `llama.cpp` GGUF의 `next-n` 블록을 직접 드래프터로 읽는 기능이 미구현이라 `--no-draft`로 제외되어 있었습니다.
- 대신 공식 HuggingFace 체크포인트(`Qwen/Qwen4-35B-A3B`)의 `mtp.*` 31개 텐서(1.72 GB)만 HTTP Range 요청으로 추출하고, **`tools/convert/model_sections.py`**의 `class Mtp`가 기존 Flash-Next 고정값(`512×640×2560`) 대신 매니페스트에서 **`(ne, h, ff) = (256, 2048, 512)`**를 동적으로 읽도록 수정해 공식 MTP 드래프터를 패킹·구동했습니다.

### 2.3 `UD-Q8_K_XL` 지원을 위한 `--gguf --dense-q8-0` 및 안전 가드
- `UD-Q8_K_XL` GGUF는 어텐션/GDN/shared-expert 프로젝션(`attn_qkv`, `attn_gate`, `ssm_out`, `attn_q/k/v/o`, `ffn_*_shexp`)이 BF16으로 저장되어 있어, `basalt` verify 엔진이 `blk.0.attn_qkv.weight is not served natively` 오류로 기동을 거부합니다.
- 이를 해결하기 위해 아래를 추가했습니다:
  - **`tools/convert/convert.py` & `tools/convert/model_sections.py`**: `--gguf` 변환 시 `--dense-q8-0` 옵션을 지원하도록 확장. 해당 BF16 프로젝션을 `Q8_0`으로 자동 양자화해 `gguf` 섹션에 배치하고 `dense.index`에는 `kind=0` 자리 표시자(`force_native`)를 기록합니다. (결과적으로 `dense` 섹션이 `3.37 GiB → 0.75 GiB`로 줄어 GPU0 VRAM도 약 1.4 GiB 절약됨)
  - **`src/models/qwen4exp/decode/native_dense.cpp` & `src/models/qwen4exp/decode/verify/gdn_split.cpp`**: BF16 dense 프로젝션 환경에서 `native_data` 널 체크 누락 및 빈 native 목록 예외를 방지하는 가드를 추가했습니다.

### 2.4 Docker / 실행 스크립트 개선
- **`docker-compose.yml`**: `MODEL`에 `qwen4`가 포함된 경우 `qwen4exp` 엔진 옵션(`resident-experts`, `prefill`, `peer-reserve-mib`, `expert-cache`, `kv-resident`)을 유지하고, 모델별 전용 프로파일(`/data/.cache/basalt/learned-<MODEL_ALIAS>.prof`)을 사용하도록 수정했습니다.
- **`start.sh`**: `qwen4-35b-a3b` / `qwen4` (`.env.qwen4-35b-a3b`) 및 `qwen4-35b-a3b-q8` / `qwen4-q8` (`.env.qwen4-35b-a3b-q8`) 인자를 추가했습니다.

---

## 3. 모델 변환 및 실행 방법

### 3.1 공식 MTP 텐서 추출 (1.72 GB, HTTP Range)
`Qwen/Qwen4-35B-A3B`의 `model-00031~00033-of-00033.safetensors`에서 `mtp.*` 31개 텐서만 `/mnt2/models/Qwen4-35B-A3B-MTP`에 추출해 `mtp-manifest.json`을 생성합니다.

### 3.2 `.basalt` 팩 변환 명령어

#### Q4 (`UD-Q4_K_XL` → `35.49 GiB`, 17 sections)
```bash
sudo docker run --rm \
  -v /mnt2/basalt/tools:/opt/basalt/tools:ro \
  -v /mnt2/models:/mnt2/models:ro \
  -v /mnt2/adamant/models:/mnt2/adamant/models \
  --entrypoint /opt/basalt/.venv/bin/python3 basalt:sm86 \
  /opt/basalt/tools/convert/convert.py \
  --gguf /mnt2/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --mmproj /mnt2/models/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf \
  --no-draft \
  --mtp-source /mnt2/models/Qwen4-35B-A3B-MTP \
  --compat-bf16 \
  --out /mnt2/adamant/models/Qwen4-35B-A3B-UD-Q4_K_XL.basalt --force
```

#### Q8 (`UD-Q8_K_XL` → `57.45 GiB`, 17 sections)
```bash
sudo docker run --rm \
  -v /mnt2/basalt/tools:/opt/basalt/tools:ro \
  -v /mnt2/models:/mnt2/models:ro \
  -v /mnt2/adamant/models:/mnt2/adamant/models \
  --entrypoint /opt/basalt/.venv/bin/python3 basalt:sm86 \
  /opt/basalt/tools/convert/convert.py \
  --gguf /mnt2/models/Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  --mmproj /mnt2/models/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf \
  --no-draft \
  --mtp-source /mnt2/models/Qwen4-35B-A3B-MTP \
  --compat-bf16 --dense-q8-0 \
  --out /mnt2/adamant/models/Qwen4-35B-A3B-UD-Q8_K_XL.basalt --force
```

### 3.3 `.env` 예시 및 기동 명령어
```env
API_KEY=<YOUR_API_KEY>
MODEL=Qwen4-35B-A3B-UD-Q4_K_XL      # Q8은 Qwen4-35B-A3B-UD-Q8_K_XL
MODEL_ALIAS=qwen4-35b-a3b           # Q8은 qwen4-35b-a3b-q8 (또는 qwen4-35b-a3b)
GPU_MODE=peer
GPU_SHARE=
MAX_LEN=1048576
PARALLEL=1
KV_RESIDENT=32768
KV_CACHE=int8
SPEC=MTP
DRAFT_TOKENS=3
VISION=ON
```

```bash
cd /mnt2/basalt
sudo ./start.sh up qwen4-35b-a3b      # Q4 기동
sudo ./start.sh restart qwen4-q8      # Q8 전환 기동
sudo ./start.sh log qwen4-35b-a3b     # 로그 확인
sudo ./start.sh down qwen4-35b-a3b    # 중지
```

---

## 4. Q4 vs Q8 실측 벤치마크 결과 (RTX 3060 12GB × 2)

모든 프리필 구간은 매 요청마다 고유 프리픽스를 붙여 **콜드 프리필(`cache=0`)**로 측정했고, 프리필 직후 최대 128토큰(단문은 256토큰) 디코드를 함께 측정했습니다.

### 4.1 단문 디코드 (256토큰) 및 Vision 검증

| 모델 / 설정 | 파일 크기 | 초기 로딩 | 디코드 속도 (TG) | MTP 수락률 | VRAM (GPU0 / GPU1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **UD-Q4_K_XL** (`SPEC=OFF`, `VISION=OFF`) | 34.35 GiB | ~15 s | 59.3 tok/s | - | 10,873 / 10,785 MiB |
| **UD-Q4_K_XL** (`SPEC=MTP`, `VISION=ON`) | 35.49 GiB | ~20 s | **73.1 tok/s** (+23.3%) | 68.4% (52/76) | 11,025 / 10,779 MiB |
| **UD-Q8_K_XL** (`SPEC=MTP`, `VISION=ON`) | 57.45 GiB | ~118 s | **51.8 tok/s** | **80.3%** (49/61) | 11,073 / 10,535 MiB |

- **Vision 검증 (`VISION=ON`)**: `/v1/models`에 `input_modalities: ["text", "image", "video"]` 노출 확인, 128×128 빨간색 PNG 이미지 입력 테스트에서 `"Red."` 정확 응답 (1.38s, `67.9 tok/s`).

### 4.2 8K → 256K 콜드 프리필 & 디코드 비교

| 구간 | Q4 프리필 (PP) | Q4 디코드 (`SPEC=OFF`) | Q8 프리필 (PP) | Q8 디코드 (`SPEC=MTP`) | Q8 MTP 수락률 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **8K** (~8,155 tok) | 2,433.9 tok/s (3.35s) | 59.6 tok/s | 2,332.0 tok/s (3.50s) | **56.8 tok/s** | 88.6% |
| **16K** (~16,273 tok) | 2,603.6 tok/s (6.25s) | 60.4 tok/s | 2,825.4 tok/s (5.76s) | **57.9 tok/s** | 64.5% |
| **32K** (~32,512 tok) | 3,395.4 tok/s (9.58s) | 59.6 tok/s | 3,445.1 tok/s (9.44s) | **62.7 tok/s** | 71.4% |
| **64K** (~65,000 tok) | 3,988.0 tok/s (16.30s) | 58.2 tok/s | 3,960.5 tok/s (16.41s) | **59.7 tok/s** | 64.5% |
| **128K** (~130,000 tok) | **4,320.8 tok/s** (30.10s) | 56.0 tok/s | **4,169.1 tok/s** (31.17s) | **65.9 tok/s** | 60.0% |
| **256K** (~260,000 tok) | **4,214.2 tok/s** (61.71s) | 53.0 tok/s | **4,065.9 tok/s** (63.92s) | **62.6 tok/s** | 77.5% |

### 4.3 핵심 분석
1. **프리필 성능은 Q4와 Q8이 거의 동일합니다** (128K~256K 기준 `4,066~4,321 tok/s`, 차이 3~4% 이내). `sm_86`에서 MMQ `Q8_0` 프리필 커널 효율이 매우 높기 때문입니다.
2. **Q8 + MTP 조합의 효율이 매우 뛰어납니다**: Q8은 BF16 기반 MTP 드래프터와 분포 일치도가 높아 수락률이 **60~88%**까지 올라가고, `Q8_0`은 AVX-2 CPU에서 비트 언패킹 오버헤드가 없어 256K 컨텍스트에서도 **62.6 tok/s**를 유지합니다.
3. **VRAM 안정성**: `KV_CACHE=int8` + `KV_RESIDENT=32768` 스트리밍 덕분에 Q4·Q8 모두 8K부터 256K까지 VRAM이 각 GPU당 **10.5~11.1 GiB**로 일정하게 유지됩니다.
4. **권장 선택**:
   - **최고 응답 속도 + 빠른 재기동(~20초)**: `UD-Q4_K_XL` (`SPEC=MTP`, ~73 tok/s)
   - **최고 품질 + 장문에서도 60 tok/s대 유지**: `UD-Q8_K_XL` (`SPEC=MTP`, 52~66 tok/s, 초기 로딩 ~2분)
---

## 5. 추가 튜닝 및 버그 수정 (`PLE_IO=ram`, `512K`, `DRAFT_TOKENS=7`)

### 5.1 Qwen4-35B-A3B CPU Expert 버퍼 오버플로우 수정 (`expert_dispatch.cpp`)
- **원인**: `src/models/qwen4exp/decode/expert_dispatch.cpp`의 `expert_pool_dispatch_multi()`가 CPU expert 출력 버퍼(`h_ymiss_`)와 입력(`x_f`)을 모델의 실제 hidden 크기(`n_embd = 2048`) 대신 `Qwen3.8-Flash-Next`용 전역 상수 `H = 2560`으로 인덱싱하고 있었습니다.
- **영향**: `DRAFT_TOKENS=5`/`7`에서 CPU expert 미스가 발생하면 `h_ymiss_`(512 KiB) 끝을 넘어 인접한 `h_qseg_`를 덮어써 `native_qsa_indexer_commit_seg`에서 `illegal memory access`가 발생했습니다. (`n_embd = 2560`인 `Qwen3.8-Flash-Next`나 다른 아키텍처 모델에는 영향 없음)
- **수정**:
  - `expert_dispatch.cpp`: `const int64_t H = native ? lay.fmt[(size_t) d.layers].n_embd : basalt::kernels::cpu::H;`로 모델 실제 `n_embd` stride 사용 (크래시 해결 + CPU expert 미스 정확도 정상화)
  - `qfn_session.cpp`: `decode_window()`에서 `r.pos > 0`일 때도 항상 `commit_settle()`을 호출하도록 방어 보강
  - `docker-compose.yml`: `PLE_IO=ram|direct` 환경변수 지원 추가

### 5.2 Q8 튜닝 전/후 실측 비교 (`MAX_LEN=524288`, `PLE_IO=ram`)

| 구간 | 변경 전 (`1M`, `ple-io=direct`, `DRAFT=3`) | 변경 후 (`512K`, `ple-io=ram`, `DRAFT=3`) | `512K`, `ple-io=ram`, `DRAFT=7` |
| :--- | :--- | :--- | :--- |
| **초기 로딩** | 118 s | **56 s** (PLE 20.3 GiB RAM 적재 10.5s 포함) | **56 s** (warm ~26 s) |
| **단문 (256tok)** | TG 51.8 tok/s | TG **71.9 tok/s** (+38.8%) | **65.0 ~ 69.2 tok/s** (코드 MTP 86.7%) |
| **8K** | PP 2,332 / TG 56.8 tok/s | PP **2,371** / TG **64.6 tok/s** | - |
| **16K** | PP 2,825 / TG 57.9 tok/s | PP 2,559 / TG **69.5 tok/s** | - |
| **32K** | PP 3,445 / TG 62.7 tok/s | PP 3,285 / TG **67.8 tok/s** | - |
| **64K** | PP 3,961 / TG 59.7 tok/s | PP 3,900 / TG **65.6 tok/s** | - |
| **128K** | PP 4,169 / TG 65.9 tok/s | PP **4,202** / TG **65.6 tok/s** | - |
| **256K** | PP 4,066 / TG 62.6 tok/s | PP **4,108** / TG **64.1 tok/s** (MTP 86.7%) | - |

- `PLE_IO=ram`으로 20.3 GiB PLE 테이블 전체를 시스템 RAM에 상주시켜도 125 GiB 서버 기준 **55 GiB RAM 여유**가 남습니다.