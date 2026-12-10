# cmake/target_arch.cmake - what a build is for: x86-64 (AVX2 / AVX-512 CPU kernels) and one RTX 4090 (sm_89).
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   BASALT_CUDA_CC  89, from CMAKE_CUDA_ARCHITECTURES (default 89).
if(_basalt_cuda_arch_default)
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures" FORCE)
endif()

set(BASALT_CUDA_CC "")
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "[-a].*$" "" _base "${_a}")     # 89-real is still 89
  if(NOT _base STREQUAL "89")
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': this fork builds for sm_89 (RTX 4090) only")
  endif()
  set(BASALT_CUDA_CC ${_base})
endforeach()
# the architecture of the targets that would use the block-scaled tensor-core instructions on newer cards
set(BASALT_CUDA_ARCH_A "${BASALT_CUDA_CC}-real")
add_compile_definitions(BASALT_CUDA_CC=${BASALT_CUDA_CC})
message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
# SASS for sm_89 only: no PTX copy for a JIT on another card (the cache entry may say 89; the targets take this one)
set(CMAKE_CUDA_ARCHITECTURES 89-real)
# every host function and datum in its own section, so the link drops what nothing reaches
add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-ffunction-sections> $<$<COMPILE_LANGUAGE:C,CXX>:-fdata-sections>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffunction-sections,-fdata-sections>)
add_link_options(-Wl,--gc-sections)
