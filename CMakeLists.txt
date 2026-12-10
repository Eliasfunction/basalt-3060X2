# basalt: a local inference engine for one NVIDIA GPU.
cmake_minimum_required(VERSION 3.24)
# The compute capability defaults by target architecture (120 on x86-64, 121 on Arm64), which is known only after
# project(): cmake/target_arch.cmake sets it there when the caller named none.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(_basalt_cuda_arch_default ON)
endif()
project(basalt VERSION 0.6.2 LANGUAGES C CXX CUDA)
include(cmake/target_arch.cmake)
add_compile_definitions(BASALT_VERSION="${PROJECT_VERSION}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Covers the project's own C++ and CUDA sources only; off by default so a newer compiler's new warning cannot break a user build.
option(WERROR "Treat compiler warnings as errors" OFF)
option(BASALT_NVTX "NVTX ranges and marks in domain basalt (header-only, no cost without a tool attached)" ON)
# The define and the include stay global on purpose: trace.hpp's inline Scope/mark must compile the same in every
# translation unit. A CUDA toolkit installed without its nvtx3 headers builds with NVTX off.
if(BASALT_NVTX)
  find_path(BASALT_NVTX_INCLUDE_DIR nvtx3/nvToolsExt.h HINTS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} NO_DEFAULT_PATH)
  if(BASALT_NVTX_INCLUDE_DIR)
    add_compile_definitions(BASALT_NVTX=1)
    include_directories(SYSTEM ${BASALT_NVTX_INCLUDE_DIR})
    # The NVTX headers include <windows.h>, so trace.hpp carries it into engine code: the two defines of
    # platform/win.hpp keep its min and max macros from breaking std::min and std::max there.
    if(WIN32)
      add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
  else()
    message(STATUS "basalt: NVTX off, the CUDA toolkit has no nvtx3/nvToolsExt.h")
  endif()
endif()

# the CUDA language gives the .cu compile rules but not the imported targets, so `CUDA::cudart` is brought in
# explicitly for the host-side programs that call the runtime themselves
find_package(CUDAToolkit REQUIRED)
# Main kernels (NVFP4 tensor cores, TMA, Blackwell instructions) compile for sm_120 only.
# cmake/target_arch.cmake has checked CMAKE_CUDA_ARCHITECTURES: one capability, 12.0 or 12.1 (BASALT_CUDA_CC).
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
  message(FATAL_ERROR "CUDA ${CMAKE_CUDA_COMPILER_VERSION}: basalt needs CUDA 13.0 or newer")
endif()
message(STATUS "basalt: CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
set(_gpu_runtime_target CUDA::cudart)
set(_gpu_blas_target CUDA::cublas)
set(_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# MSVC reports __cplusplus as 199711L unless /Zc:__cplusplus is given. cuda.h applies alignas(TENSOR_MAP_ALIGN) to
# CUtensorMap only when __cplusplus says C++11 or later, so without the option the type keeps the 8-byte alignment
# of its single array member and the TMA descriptors inside a __grid_constant__ kernel-argument struct fault on a
# misaligned address. The option has to be global: the alignment is decided in the translation unit that reads the
# header, which is not necessarily one that links the target carrying a compile option.
if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
  add_compile_options($<$<COMPILE_LANGUAGE:C>:/Zc:__cplusplus>)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>)
  # nvcc takes host-compiler options through -Xcompiler, and this reaches every CUDA target.
  string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:__cplusplus")
endif()
# CCCL in CUDA 13.2 and later rejects cl.exe's traditional preprocessor (C1189); nvcc's default Windows host is cl.exe.
if(WIN32)
  file(TO_CMAKE_PATH "${CMAKE_CUDA_HOST_COMPILER}" _cuda_host)
  get_filename_component(_cuda_host "${_cuda_host}" NAME)
  string(TOLOWER "${_cuda_host}" _cuda_host)
  if(_cuda_host STREQUAL "" OR _cuda_host MATCHES "^cl(\\.exe)?$")
    string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:preprocessor")
  endif()
endif()

# The `warnings` and `platform` targets, one file shared with the standalone `tools/vision` configuration.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/platform.cmake)

# BASALT_MODELS: which models this build contains (required).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/models.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/engine_flags.cmake)

# The application manifest, for every program that names a file path in its command line. Windows decodes argv and
# the CRT's narrow opens in the machine's ANSI code page unless the image says otherwise, so the same pack path
# opens at one call site and fails at another. The manifest says the process code page is UTF-8 and that long paths
# are in use; `link.exe` merges the file into the RT_MANIFEST resource it already writes, so there is no mt.exe step
# and no external .manifest beside the exe. Nothing changes on Linux, where a path is bytes.
set(_basalt_manifest ${CMAKE_CURRENT_SOURCE_DIR}/src/platform/basalt.exe.manifest)
function(basalt_embed_manifest target)
  if(MSVC)
    target_link_options(${target} PRIVATE "/MANIFEST:EMBED" "/MANIFESTINPUT:${_basalt_manifest}")
    # a manifest edit has to relink the program, and the link command is the only thing that reads the file
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${_basalt_manifest})
  endif()
endfunction()

# The vector-extension flags per file, in each compiler's spelling. MSVC has no per-feature ISA switches: /arch:
# turns on the whole rung (and a TU built with it may use those instructions anywhere in itself, exactly as the
# GNU flags do), so the run-time probe still decides which of these objects runs.
#
# /arch:AVX512 predefines __AVX__, __AVX2__ and __AVX512F/BW/VL/DQ__ but leaves __F16C__, __AVX512VNNI__ and
# __AVX512VBMI__ undefined, while accepting the intrinsics of all three. The sources branch on those macros (the
# ggml dot products pick their VNNI form by __AVX512VNNI__), so they are defined to match what the GNU flags give:
# without it a file compiles down its no-VNNI path and runs slower than the same build on Linux. __BMI2__ is left
# alone because -mavx2 and -mavx512* do not enable BMI2 either, so that branch is out on both platforms.
if(MSVC)
  set(_isa_avx512_flags "/arch:AVX512;-D__F16C__=1;-D__AVX512VNNI__=1;-D__AVX512VBMI__=1")
  set(_isa_avx512_vnni_flags "/arch:AVX512;-D__F16C__=1;-D__AVX512VNNI__=1")
  set(_isa_avx2_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnni_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnniint8_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avx1_flags "/arch:AVX")
else()
  set(_isa_avx512_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set(_isa_avx512_vnni_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mf16c;-mfma")
  set(_isa_avx2_flags "-mavx2;-mfma;-mf16c")
  set(_isa_avxvnni_flags "-mavx2;-mfma;-mf16c;-mavxvnni;-mbmi2")
  # -mno-avx512f keeps the file below EVEX under a global -march=native: there vpdpbssd lands on ymm16+, which
  # only its AVX10.2 form encodes, so the assembler refuses it or emits an instruction AVX-512 CPUs do not run.
  set(_isa_avxvnniint8_flags "-mavx2;-mfma;-mf16c;-mavxvnniint8;-mno-avx512f")
  set(_isa_avx1_flags "-mavx")
endif()

# ---- artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(artifact INTERFACE)
target_include_directories(artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(artifact INTERFACE platform warnings)

# ---- model adapters ---------------------------------------------------
# `model` is the registry and the adapter interface (shared code may use it). Each model is its own library under
# src/models/<arch>/; `models` is the composition root that registers them. tools/check_model_layering.sh keeps
# shared code from including src/models and models from including each other.
add_library(model STATIC src/model/registry.cpp src/model/rope_flags.cpp src/model/route_flags.cpp src/model/start.cpp src/model/batch_check.cpp src/model/gpu_check.cpp src/model/multi_gpu.cpp src/model/stage_tuner.cpp src/model/peer_hooks.cpp src/model/split_hooks.cpp)
target_compile_definitions(model PRIVATE BASALT_KNOWN_MODELS="${_basalt_known}" BASALT_BUILT_MODELS="${_basalt_built}")
target_include_directories(model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model PUBLIC artifact warnings)

if(BASALT_MODEL_QWEN4EXP)
add_library(model_qwen4exp STATIC src/models/qwen4exp/adapter.cpp src/models/qwen4exp/flags.cpp
  src/models/qwen4exp/load/engine_local.cpp
  src/models/qwen4exp/load/peers.cpp
  src/models/qwen4exp/load/split.cpp
  src/models/qwen4exp/serve/probe_peer.cpp
  src/models/qwen4exp/load/helpers.cpp
  src/models/qwen4exp/load/model.cpp
  src/models/qwen4exp/load/layer_plan.cpp
  src/models/qwen4exp/load/weights.cpp
  src/models/qwen4exp/load/vision.cpp
  src/models/qwen4exp/load/sessions.cpp
  src/models/qwen4exp/load/sources.cpp
  src/models/qwen4exp/load/cache_size.cpp
  src/models/qwen4exp/load/cache_fill.cpp
  src/models/qwen4exp/load/token_path.cpp
  src/models/qwen4exp/load/resident_plan.cpp
  src/models/qwen4exp/load/resident_load.cpp
  src/models/qwen4exp/load/prompt_split.cpp
  src/models/qwen4exp/load/dispatch.cpp
  src/models/qwen4exp/load/prefill.cpp
  src/models/qwen4exp/load/decode.cpp
  src/models/qwen4exp/serve/batch.cpp
  src/models/qwen4exp/serve/qfn_commands.cpp
  src/models/qwen4exp/serve/kv.cpp
  src/models/qwen4exp/serve/loans.cpp
  src/models/qwen4exp/serve/loan_moves.cpp
  src/models/qwen4exp/serve/memory.cpp
  src/models/qwen4exp/serve/prompt.cpp
  src/models/qwen4exp/serve/prompt_split.cpp
  src/models/qwen4exp/serve/qfn_session.cpp
  src/models/qwen4exp/serve/qfn_slots.cpp
  src/models/qwen4exp/serve/qfn_read.cpp
  src/models/qwen4exp/serve/qfn_serve.cpp
  src/models/qwen4exp/serve/qfn_solo.cpp
  src/models/qwen4exp/serve/qfn_vision.cpp
  src/models/qwen4exp/serve/tier_profile.cpp
  src/models/qwen4exp/serve/tiers.cpp
  src/models/qwen4exp/serve/verify.cpp
  src/models/qwen4exp/measure/gpu_modes.cpp
  src/models/qwen4exp/measure/dump_set.cpp
  src/models/qwen4exp/cli/options.cpp
  src/models/qwen4exp/cli/control_vectors.cpp
  src/models/qwen4exp/cli/report.cpp
  src/models/qwen4exp/load/qfn_run.cpp)
target_include_directories(model_qwen4exp PRIVATE ${_gpu_include_directories})
target_include_directories(model_qwen4exp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_qwen4exp PUBLIC model tokenizer serve_shared model_qwen4exp_engine engine_session grammar model_qwen4exp_prefill spec ${_gpu_runtime_target})
endif()

# The composition root links the built models and sees their ids (BASALT_MODEL_<ARCH>) and the registration list.
add_library(models STATIC src/models/builtin.cpp)
target_include_directories(models PRIVATE ${CMAKE_BINARY_DIR}/generated)
foreach(_m IN LISTS BASALT_MODELS)
  string(TOUPPER ${_m} _up)
  target_link_libraries(models PUBLIC model_${_m})
  target_compile_definitions(models PUBLIC BASALT_MODEL_${_up}=1)
endforeach()

add_executable(basalt-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(basalt-gguf PRIVATE artifact models)
basalt_embed_manifest(basalt-gguf)

add_executable(basalt-dequant src/artifact/dequant.cpp)
target_link_libraries(basalt-dequant PRIVATE artifact)
basalt_embed_manifest(basalt-dequant)
# this file is nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(basalt-dequant PRIVATE DEQUANT_SELFTEST)

# ---- plan ----------------------------------------------------------
# Also header-only: the planner holds no state, so its decision is arithmetic you can check by hand.
add_library(plan INTERFACE)
target_include_directories(plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(plan INTERFACE warnings)

if(BASALT_MODEL_QWEN4EXP)
add_executable(basalt-plan src/models/qwen4exp/plan/plan_main.cpp)
target_link_libraries(basalt-plan PRIVATE plan)
endif()

# ---- platform (host OS boundary) ------------------------------------
# Defined in cmake/platform.cmake, included above with `warnings`.

# ---- core (GPU runtime) ---------------------------------------------
add_library(core STATIC src/core/device.cu src/core/pinned.cu src/core/region_copy.cu src/core/ram_load.cpp src/core/vmm.cpp src/core/elastic_array.cpp src/core/pooled_kv.cpp src/core/file_reads.cpp src/core/graph.cpp src/core/weights.cpp src/core/loader.cpp
                             src/core/host_plan.cpp src/core/checkpoint_transfer.cpp src/core/staged_copy.cpp src/core/prompt_stage.cpp src/core/card_link.cpp)
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
# cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
# linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
target_link_libraries(core PUBLIC model_file artifact platform warnings ${_gpu_runtime_target})

add_executable(basalt-device src/models/qwen4exp/plan/device_main.cpp)
target_link_libraries(basalt-device PRIVATE core)

if(BASALT_MODEL_QWEN4EXP)
add_executable(basalt-load src/models/qwen4exp/plan/load_main.cpp)
target_link_libraries(basalt-load PRIVATE core kernels)
basalt_embed_manifest(basalt-load)
endif()

# ---- kernels ----
# Naive first, each with a parity test against a reference that was itself validated against ggml.  The
# kernels link `artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
# reference is the whole point - a kernel checked against another copy of itself proves nothing.
add_library(kernels STATIC src/kernels/cuda/quantize_act.cu
                        src/kernels/cuda/expert_plan.cu
                        src/kernels/cuda/sampler.cu
                        src/kernels/cuda/logprobs.cu
                        src/kernels/cuda/elementwise.cu
                        src/kernels/cuda/bf16_gemv.cu
                        src/kernels/cuda/native_mmvq.cu
                        src/kernels/cuda/q80_screen.cu
                        src/kernels/cuda/native_bf16.cu
                        src/kernels/cuda/dequant_bf16.cu
                        src/kernels/cuda/wait_abort.cu
                        src/kernels/cuda/iq_kernels.cu
                        src/kernels/cuda/gdn_window.cu
                        src/kernels/cuda/gdn_commit.cu
                        src/kernels/cuda/gdn_prompt.cu
                        src/kernels/cuda/dense_ops.cu
                        src/kernels/cuda/moe_ffn.cu
                        src/kernels/cuda/gqa_attn.cu
                        src/kernels/cuda/nvfp4_planes.cu
                        src/kernels/cuda/mhc.cu
                        src/kernels/cuda/mhc_plain.cu
                        src/kernels/cuda/router.cu
                        src/kernels/cuda/route_tail_skip.cu
                        src/kernels/cuda/row_norm.cu
                        src/kernels/cuda/exl3_kernels.cu
                        src/ngram/ple_reader.cpp)
# the dense stack's decode-window experts on tensor cores (the E2M1 codes convert with sm_120a instructions)
add_library(kernels_tile STATIC src/kernels/cuda/moe_tile.cu)
set_target_properties(kernels_tile PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(kernels_tile PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(kernels_tile PUBLIC core ${_gpu_runtime_target})
target_link_libraries(kernels PUBLIC core artifact kernels_tile)
# Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
set_source_files_properties(src/kernels/cuda/native_mmvq.cu src/kernels/cuda/native_bf16.cu
    src/kernels/cuda/q80_screen.cu
    src/models/qwen4exp/kernels/native_gr_norm.cu
    src/models/qwen4exp/kernels/native_moe.cu
    src/models/qwen4exp/kernels/native_gdn.cu
    src/models/qwen4exp/kernels/native_gr_postops.cu
    src/models/qwen4exp/kernels/native_router.cu
    src/models/qwen4exp/kernels/native_gdn_preprocess.cu
    src/models/qwen4exp/kernels/native_qsa.cu
    src/models/qwen4exp/kernels/native_rope.cu
    src/models/qwen4exp/kernels/native_ple_postops.cu
    src/models/qwen4exp/kernels/native_qsa_indexer.cu
    src/models/qwen4exp/kernels/qsa_dec_fused.cu
    src/models/qwen4exp/kernels/q5k_head.cu
    src/models/qwen4exp/kernels/q6k_head.cu
    src/models/qwen4exp/kernels/q80_proxy.cu
    src/models/qwen4exp/kernels/q80_vhead.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math")

# ---- engine -----------------------------------------------------
# The COMPOSED layer lives here and not in `core`, because it calls kernels and `kernels`
# already links `core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
# library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
# about arithmetic, and this one knows the ORDER the arithmetic happens in.
# ---- tiers: the storage and transfer tier shared by the models (VRAM slots, RAM and file source, peer card) ----
add_library(tiers STATIC src/core/expert_source.cpp src/core/expert_cache.cpp src/core/peer_experts.cpp src/core/conversation_store.cpp src/core/conversation_memory.cpp)
target_include_directories(tiers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tiers PUBLIC core kernels kernels_cpu ${_gpu_runtime_target})
# the routed-expert tier: slots, per-layer LRU, RAM tier with CPU compute, file reads, second cards
add_library(expert_tier STATIC src/core/expert_tier.cpp)
target_include_directories(expert_tier PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(expert_tier PUBLIC model tiers peer_share mmq core kernels kernels_cpu platform ${_gpu_runtime_target})
if(BASALT_MODEL_QWEN4EXP)
include(src/models/qwen4exp/qwen4exp.cmake)
endif()

# `basalt` (generate.cpp): the engine program that composes the components into a token.  The prompt arrives as
# ids, so a tokenizer is never on one side of a logit comparison.
# The prompt path: batched prompt processing (tensor-core GEMMs through cuBLAS).

add_library(serve_shared STATIC src/program/serve/commands.cpp
            src/program/serve/batch_round.cpp
            src/program/probe_rates.cpp
            src/program/serve/protocol.cpp
            src/program/serve/runtime.cpp
            src/program/serve/request.cpp
            src/program/serve/request_finish.cpp
            src/program/serve/request_image.cpp
            src/program/serve/request_parse.cpp
            src/program/serve/request_prefill.cpp
            src/program/serve/request_restore.cpp
            src/program/serve/prompt_handles.cpp
            src/program/serve/session_engine.cpp
            src/program/cli/tokens.cpp
            src/program/cli/help.cpp)
target_include_directories(serve_shared PUBLIC include PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(serve_shared PUBLIC tiers model engine_session grammar tokenizer spec trace_recorder ${_gpu_runtime_target})

add_executable(basalt src/program/generate.cpp
                       src/program/generate/adapter.cpp
                       src/program/generate/configure.cpp
                       src/program/cli/arguments.cpp
                       src/program/cli/serve.cpp
                       src/program/cli/startup.cpp
                       src/program/cli/gpu.cpp)
basalt_ship_to_bin(basalt)
target_include_directories(basalt PRIVATE ${_gpu_include_directories} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(basalt PRIVATE models serve_shared engine_session ${_gpu_runtime_target})
basalt_embed_manifest(basalt)
# `basalt serve` runs the Python server from the directory above bin/; the engine reads its expert profiles from data/profiles

# The standard benchmark: a host-only program that drives the engine over its stdin/stdout protocol.
# The commit stamp is refreshed on every build (not only at configure time), by a target that rewrites the header
# only when the commit changed.
set(_git_stamp ${CMAKE_BINARY_DIR}/stamp/basalt_git.h)
add_custom_target(git_stamp
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake
  BYPRODUCTS ${_git_stamp}
  COMMENT "Refreshing the commit stamp")
execute_process(COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake)
# the engine driven as a child process and the report logic, shared by basalt-bench and basalt-probe
add_library(engine_session STATIC src/program/engine_session.cpp src/program/load_summary.cpp src/program/probe_report.cpp src/program/probe_derive.cpp src/program/auto_plan.cpp src/program/community_row.cpp src/program/host_rates.cpp
            src/program/gpu_select.cpp src/program/image_loan.cpp)
target_include_directories(engine_session PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(engine_session PUBLIC platform kernels_cpu Threads::Threads)   # the pool's sizing rule (auto_pool_workers)
# the flight recorder over the trace rings (trace_recorder.hpp): its thread and its JSON dumps (CPU only)
add_library(trace_recorder STATIC src/core/trace_recorder.cpp)
target_include_directories(trace_recorder PUBLIC include)
target_link_libraries(trace_recorder PRIVATE warnings platform Threads::Threads)
# the GBNF grammar engine and the JSON-schema and tool-call grammar builders (CPU only, no engine dependency)
add_library(grammar STATIC src/program/grammar/grammar.cpp src/program/grammar/schema.cpp src/program/grammar/json_schema.cpp
            src/program/grammar/schema_convert.cpp src/program/grammar/guard.cpp)
target_include_directories(grammar PUBLIC include)
target_link_libraries(grammar PRIVATE warnings)

# the C++ byte-level BPE tokenizer the engine runs on request text (CPU only)
add_library(tokenizer STATIC src/program/tokenizer/bpe.cpp
            src/program/tokenizer/unicode_flags.cpp src/program/tokenizer/pretok_qwen35.cpp)
target_include_directories(tokenizer PUBLIC include PRIVATE src/program/tokenizer)
target_link_libraries(tokenizer PRIVATE warnings)
add_executable(basalt-bench src/program/bench_main.cpp src/program/quality_suite.cpp)
basalt_ship_to_bin(basalt-bench)
# the image encoder sidecar, bin/basalt-vision (its own project, built with this one)
add_subdirectory(tools/vision)
if(BASALT_MODEL_QWEN4EXP)
target_link_libraries(model_qwen4exp PUBLIC vision_cuda)
endif()
target_link_libraries(serve_shared PUBLIC vision_core)
add_dependencies(basalt-bench basalt basalt-device git_stamp)
add_dependencies(serve_shared git_stamp)   # the engine's INFO commit=
target_include_directories(serve_shared PRIVATE ${CMAKE_BINARY_DIR}/stamp)
target_include_directories(basalt-bench PRIVATE ${CMAKE_BINARY_DIR}/stamp)
target_link_libraries(basalt-bench PRIVATE engine_session platform warnings ${CMAKE_DL_LIBS})
basalt_embed_manifest(basalt-bench)
target_compile_definitions(basalt-bench PRIVATE
  BASALT_BENCH_ENGINE="$<TARGET_FILE:basalt>"
  BASALT_BENCH_DEVICE="$<TARGET_FILE:basalt-device>"
  BASALT_BENCH_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/data/bench"
  BASALT_BENCH_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  BASALT_BENCH_BUILD_TYPE="$<CONFIG>"
  BASALT_BENCH_CUDA="${CMAKE_CUDA_COMPILER_VERSION}")

# basalt-probe: starts the engine, measures its rates and cold decode speed, prints a report
add_executable(basalt-probe src/program/probe_main.cpp)
basalt_ship_to_bin(basalt-probe)
add_dependencies(basalt-probe basalt)
target_link_libraries(basalt-probe PRIVATE engine_session platform warnings ${CMAKE_DL_LIBS})
basalt_embed_manifest(basalt-probe)
target_compile_definitions(basalt-probe PRIVATE
  BASALT_BENCH_ENGINE="$<TARGET_FILE:basalt>"
  BASALT_BENCH_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/data/bench")

# ---- kernels_cpu ----
#
# A SEPARATE LIBRARY from `kernels`, and the AVX-512 flags are set on the SOURCE rather than on the target
# so that they apply only to the TU that needs them.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI);
#   * a TU compiled WITH AVX-512 may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests.
# speculation components that need no GPU.
add_library(spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp)
target_include_directories(spec PUBLIC include)

add_library(kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
            src/kernels/cpu/cpu_quota.cpp src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp
            src/kernels/cpu/q2_avx2_vnni.cpp)
target_include_directories(kernels_cpu PUBLIC include)
# only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
# `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
set_source_files_properties(src/kernels/cpu/expert.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same Q2_0 rows with the AVX-VNNI instructions, called only behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/q2_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
find_package(Threads REQUIRED)
target_link_libraries(kernels_cpu PUBLIC Threads::Threads platform)

# ---- ggml, extracted ----
#
# The parts of ggml (MIT, llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d) the engine uses, in
# src/kernels/cpu/ggml and src/prefill/mmq: the reference quantizers and the format table, the CPU row dot
# products, and the prompt path's MMQ kernels.  Nothing is fetched at build time.
add_library(ggml_quants STATIC src/kernels/cpu/ggml/ggml_quants.c)
target_include_directories(ggml_quants PUBLIC include PRIVATE src/kernels/cpu/ggml)
set_target_properties(ggml_quants PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
# The CPU dot products are built for AVX2 and for AVX-512, each with its own name for the table lookup;
# ggml_cpu_dispatch.cpp picks one at run time (cpu_avx512_ok / cpu_avx2_ok).
set(_ggml_dots_avx2_flags ${_isa_avx2_flags})
set(_ggml_dots_avx512_flags ${_isa_avx512_flags})
foreach(_isa avx2 avx512)
  add_library(ggml_dots_${_isa} OBJECT src/kernels/cpu/ggml/ggml_cpu_dots.c)
  target_include_directories(ggml_dots_${_isa} PRIVATE include src/kernels/cpu/ggml)
  target_compile_options(ggml_dots_${_isa} PRIVATE ${_ggml_dots_${_isa}_flags})
  target_compile_definitions(ggml_dots_${_isa} PRIVATE ggml_get_type_traits_cpu=ggml_get_type_traits_cpu_${_isa}
                             ggml_vec_dot_mxfp8_q8_0_scalar=ggml_vec_dot_mxfp8_q8_0_scalar_${_isa}
                             ggml_mxfp8_q8_0_prep=ggml_mxfp8_q8_0_prep_${_isa}
                             ggml_mxfp8_q8_0_rows=ggml_mxfp8_q8_0_rows_${_isa})
  set_target_properties(ggml_dots_${_isa} PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
endforeach()
# part of kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
# one-pass static linking has no cycle to resolve)
target_sources(kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
                                         src/kernels/cpu/nvfp4_avx512.cpp
                                         src/kernels/cpu/nvfp4_avx2.cpp src/kernels/cpu/nvfp4_avx2_vnni.cpp
                                         src/kernels/cpu/nvfp4_avx2_dpbusd.cpp
                                         src/kernels/cpu/mxfp4_avx2.cpp src/kernels/cpu/mxfp4_avx2_vnni.cpp
                                         src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/iq_avx2_vnni.cpp
                                         src/kernels/cpu/iq1_avx2.cpp
                                         src/kernels/cpu/kq_avx2.cpp
                                         src/kernels/cpu/kq_avx1.cpp src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp
                                         src/kernels/cpu/exl3_cpu.cpp src/kernels/cpu/exl3_avx2.cpp
                                         src/kernels/cpu/exl3_avx512.cpp
                                         $<TARGET_OBJECTS:ggml_dots_avx2> $<TARGET_OBJECTS:ggml_dots_avx512>)
# the i-quant rows also use BMI2 (pdep/pext for the sign masks; cpu_avx512_ok requires it). MSVC compiles the
# intrinsics without a switch.
if(MSVC)
  set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
else()
  set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags};-mbmi2")
endif()
set_source_files_properties(src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                            "${_isa_avx512_vnni_flags}")
set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/iq1_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with the AVX-VNNI instructions and BMI2 (pdep for the grid indices), called only behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/iq_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with AVX-VNNI-INT8 (`vpdpbssd`), called only behind cpu_avxvnni_int8_ok()
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnniint8_flags}")
# the same rows with AVX-VNNI (`vpdpbusd`), for the AVX2 CPUs without AVX-VNNI-INT8, called behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_dpbusd.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the router lookahead's AVX1 dot (called behind cpu_avx1_ok)
set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx1_flags}")
# the EXL3 experts' AVX2 and AVX-512 rows (called behind cpu_avx2_ok / cpu_avx512_ok)
set_source_files_properties(src/kernels/cpu/exl3_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/exl3_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
target_link_libraries(kernels_cpu PUBLIC ggml_quants)
if(BASALT_ARM64)
  basalt_arm64_kernels_cpu()   # the NEON kernels in place of the x86 ones (cmake/arm64.cmake)
  # deferred to the end of this file, when every target and test exists: the x86 kernels' own tests are not built
  cmake_language(DEFER CALL basalt_arm64_disable avx_bench exl3_cpu_parity exl3_gpu_parity iq_avx2_test iq1_avx2_test iq_avx512_test nvfp4_cpu_rows_test kq_cpu_rows_test router_dot_parity)
endif()
# MMQ (ggml-cuda) for the prompt path's experts: the kernel, one instance per format the packs use, and the
# activation quantizer; mmq_host.cu holds its few host symbols
set(_mmq_types q2_0 iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs mxfp4 q8_0 q5_0 q5_1 q2_k q3_k q4_k q5_k q6_k nvfp4)
# the Q2_0 pack's prompt experts on the engine's own int8 kernels (moe_fused.cu)
set(_mmq_fast_srcs src/prefill/moe_mmq.cu
            src/prefill/mmq/mmq_host.cu src/prefill/mmq/quantize.cu)
# q8_0: the drafter's matrices
foreach(_t IN LISTS _mmq_types)
  list(APPEND _mmq_fast_srcs src/prefill/mmq/instances/mmq_${_t}.cu)
endforeach()
add_library(mmq STATIC ${_mmq_fast_srcs} src/prefill/mmq/quantize_swiglu.cu)
target_include_directories(mmq PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
set_source_files_properties(${_mmq_fast_srcs} PROPERTIES COMPILE_OPTIONS "--use_fast_math")
# MSVC's COFF object holds 65536 sections; the instantiated MMQ formats exceed that in one TU without /bigobj.
if(MSVC)
  target_compile_options(mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()
target_link_libraries(mmq PUBLIC ggml_quants core ${_gpu_runtime_target})
# multi-GPU: a second card's share of a prompt chunk's routed experts, on the MMQ products
add_library(peer_share STATIC src/prefill/peer_share.cpp)
target_include_directories(peer_share PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(peer_share PUBLIC mmq kernels ${_gpu_runtime_target})
if(BASALT_MODEL_QWEN4EXP)
target_link_libraries(model_qwen4exp_prefill PUBLIC mmq peer_share)
# the FP4 block-scaled tensor-core products (need the a-variant of the architecture)
# the fused prompt experts: on the MMQ device code, with its flags
add_library(model_qwen4exp_moe_fused STATIC src/models/qwen4exp/prefill/moe_fused.cu src/models/qwen4exp/prefill/moe_fused_iq.cu)
target_include_directories(model_qwen4exp_moe_fused PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(model_qwen4exp_moe_fused PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
target_link_libraries(model_qwen4exp_moe_fused PUBLIC mmq ${_gpu_runtime_target})
target_link_libraries(model_qwen4exp_prefill PUBLIC model_qwen4exp_moe_fused)
endif()
# a prompt chunk's products against FP8 E4M3 weights on the FP8 tensor cores (W8A8)
add_library(prefill_fp8 STATIC src/prefill/fp8_gemm.cu)
set_target_properties(prefill_fp8 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})   # the block-scaled mma
target_include_directories(prefill_fp8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_fp8 PUBLIC core ${_gpu_runtime_target})
# a decode window's products against FP8 and NVFP4 matrices (the NVFP4 codes convert with sm_120a instructions)
add_library(window_gemm STATIC src/kernels/cuda/window_gemm.cu src/kernels/cuda/window_gemm_f8.cu
                               src/kernels/cuda/window_gemm_nvfp4.cu)
set_target_properties(window_gemm PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(window_gemm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(window_gemm PUBLIC core ${_gpu_runtime_target})
add_library(prefill_fp4 STATIC src/prefill/moe_fp4.cu src/prefill/fp4_dense.cu)
set_target_properties(prefill_fp4 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_fp4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_fp4 PUBLIC mmq ${_gpu_runtime_target})
add_library(prefill_mxfp8 STATIC src/prefill/moe_mxfp8.cu)
set_target_properties(prefill_mxfp8 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_mxfp8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_mxfp8 PUBLIC core ${_gpu_runtime_target})
add_library(prefill_q8 STATIC src/prefill/q8_gemm.cu)
set_target_properties(prefill_q8 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_q8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_q8 PUBLIC core ${_gpu_runtime_target})
if(BASALT_MODEL_QWEN4EXP)
  target_link_libraries(model_qwen4exp_prefill PUBLIC prefill_fp4)
endif()

