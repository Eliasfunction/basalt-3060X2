# tools/vision - basalt-vision, the image encoder for the multimodal path, on Basalt's own kernels (no ggml or
# llama.cpp).  Built with the root project, or on its own:
#
#   cmake -S tools/vision -B build-vision -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-vision --target basalt-vision
cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(_basalt_cuda_arch_default ON)
  endif()
  project(basalt_vision CXX CUDA)
  include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/target_arch.cmake)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CUDA_STANDARD 20)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  option(BUILD_TESTING "Build the parity programs" OFF)
  # the root project's `warnings` and `platform` targets, read from the one file both configurations include
  include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/platform.cmake)
endif()
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(VISION_ROOT ${CMAKE_CURRENT_LIST_DIR}/../..)

# host side: preprocessing, FFmpeg loaded at run time, projector file, CPU encoder
add_library(vision_core STATIC
  ${VISION_ROOT}/src/vision/preprocess.cpp
  ${VISION_ROOT}/src/vision/ffmpeg_api.cpp
  ${VISION_ROOT}/src/vision/video.cpp
  ${VISION_ROOT}/src/vision/mrope_positions.cpp
  ${VISION_ROOT}/src/vision/mmproj.cpp
  ${VISION_ROOT}/src/vision/encoder_cpu.cpp
  ${VISION_ROOT}/src/vision/gemm_cpu.cpp
  ${VISION_ROOT}/src/vision/gemm_cpu_avx512.cpp)
target_include_directories(vision_core PUBLIC ${VISION_ROOT}/include PRIVATE ${VISION_ROOT}/src/vision)
set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
# the AVX-512 BF16 file is only called after a run-time CPU check
set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu_avx512.cpp
                            PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512bf16;-mfma")
target_link_libraries(vision_core PUBLIC model_file platform Threads::Threads)

# device side
add_library(vision_cuda STATIC
  ${VISION_ROOT}/src/vision/encoder_cuda.cu
  ${VISION_ROOT}/src/vision/encoder_region.cpp
  ${VISION_ROOT}/src/vision/vision_kernels.cu)
target_include_directories(vision_cuda PUBLIC ${VISION_ROOT}/include ${VISION_ROOT}/src/vision)
target_link_libraries(vision_cuda PUBLIC vision_core CUDA::cudart CUDA::cublas)

add_executable(basalt-vision vision.cpp)
target_compile_definitions(basalt-vision PRIVATE BASALT_VISION_CUDA)
target_link_libraries(basalt-vision PRIVATE vision_cuda)
basalt_ship_to_bin(basalt-vision)

