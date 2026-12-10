# Basalt for one RTX 4090 (sm_89) — Qwen4-35B-A3B only

A trimmed fork of [Basalt](https://github.com/jesdga95/basalt) 0.6.2 (via the `sm86-rtx3060` branch of
`giocom/basalt-3060X2`) that keeps only what one RTX 4090 needs to serve Qwen4-35B-A3B:

- **Model**: `qwen4exp` only (the UD-IQ4_XS GGUF converted to a `.basalt` pack with the official MTP layer and the
  RadixArk DFlash2 block drafter attached).
- **Card and host**: CUDA 13, sm_89 SASS only, Linux x86-64 (AVX2 / AVX-512 CPU kernels).
- **Serving**: the OpenAI / Anthropic compatible API (`serve/`), continuous batching with the shared KV pool, long
  prompt reads, the RAM conversation cache. No web page.
- **Drafting**: DFlash2 (default) and MTP.

Removed from upstream: the other models (DeepSeek, Qwen3.5 dense, Gemma 4, GLM-5 Next, Hy4-flash, Inkling 2, ERNIE),
Blackwell / Hopper / Ampere-only code paths, Windows and Arm64, the conversation disk tier, control vectors, the EXL3
formats, prompt MMQ formats the pack does not use, the tests and the community tooling.

## Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=qwen4exp
cmake --build build -j
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Run

```sh
bin/basalt serve qwen4-iq4xs.basalt --python .venv/bin/python --max-context 65536 --kv int8 --max-running 2
```

`docs/running.md` and `docs/configuration/` describe the engine and server options.
