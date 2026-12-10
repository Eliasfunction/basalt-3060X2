// src/models/qwen4exp/kernels/qsa_mid.cu - see include/basalt/models/qwen4exp/kernels/qsa_mid.hpp.
//
// Its own translation unit: dense_tc.cu's device code without its host side.  Built WITHOUT fast math, like it.
#define FZ_DEV_ONLY
#include "dense_tc.cu"
#include "basalt/models/qwen4exp/kernels/qsa_mid.hpp"
#include "smem_opt_in.cuh"

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {


template<int TYPE>
__global__ void __launch_bounds__(256) qproj_half_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x,
                                                         float* __restrict__ y, int n_in, int n_out, int ncols, int half) {
#if   defined(__CUDA_ARCH__)
    __trap();
#endif
}

int sb_of(int type) {
    switch (type) {
        case 8: return Fmt<8>::SB;
        case 12: return Fmt<12>::SB;
        case 13: return Fmt<13>::SB;
        case 14: return Fmt<14>::SB;
        case 23: return Fmt<23>::SB;
        case 11: return Fmt<11>::SB;
        case 42: return Fmt<42>::SB;
        default: return 0;
    }
}

int sms_now() {
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return sms > 0 ? sms : 1;
}

template<int TYPE>
void launch_half(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, int half, int blocks,
                 cudaStream_t s) {
    const int smem = 128 + 8 * 16 * kMaxCols * 4 + 2 * 16 * ((n_in / 256) * Fmt<TYPE>::SB);
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("qsa_qproj_half");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(qproj_half_kernel<TYPE>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024),
                     "qsa_qproj_half");
        attr[dev].store(true, std::memory_order_release);
    }
    const int ntiles = n_out / 32;
    // the gate half's share of the SMs leaves the attention's selection and chunk blocks the rest
    int grid = blocks > 0 ? blocks : half == 0 ? sms_now() : (3 * sms_now() + 4) / 8;
    if (grid > ntiles) grid = ntiles;
    launch_pdl(qproj_half_kernel<TYPE>, dim3((unsigned) grid), dim3(256), (size_t) smem, s, (const uint8_t*) w,
               (const uint8_t*) x, y, n_in, n_out, ncols, half);
}

}  // namespace

bool qsa_qproj_half_supported(int type, const void* w, int n_in, int n_out) {
    if (!(dense_tc_mask() & 8) || !dense_tc_supported(type, n_in, n_out, w) || !dense_tc_type_on(type)) return false;
    const int sb = sb_of(type);
    if (sb == 0 || n_in % 512 != 0 || n_out % 512 != 0 || ((uintptr_t) w & 15) != 0) return false;
    // dense_tc's whole-tile layout for this shape: more tiles than SMs (not the one-tile path), two tiles in 90 KB; and
    // SMs enough for the gate half's share beside the attention
    const int sms = sms_now();
    return sms >= 128 && (n_out + 15) / 16 > sms && 2 * 16 * (n_in / 256) * sb <= 90 * 1024;
}

void qsa_qproj_half(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, int half,
                    int blocks, void* stream) {
    if (!qsa_qproj_half_supported(type, w, n_in, n_out) || ncols < 1 || ncols > kMaxCols || (half != 0 && half != 1) ||
        ((uintptr_t) x & 3) != 0) {
        basalt::log::error("basalt", "qsa_qproj_half: type %d n_in %d n_out %d ncols %d not supported", type, n_in, n_out,
                           ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    switch (type) {
        case 8: launch_half<8>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        case 12: launch_half<12>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        case 13: launch_half<13>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        case 14: launch_half<14>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        case 23: launch_half<23>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        case 11: launch_half<11>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        default: launch_half<42>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_qproj_half: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
