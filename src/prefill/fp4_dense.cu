// src/prefill/fp4_dense.cu - see include/basalt/prefill/fp4_dense.hpp.
// The tile structure follows Infernix's nvfp4_a4_tma_kernel (src/ops/linear/nvfp4/nvfp4_a4_tma.cuh, nvfp4_schedule.cuh,
// src/ops/common/mbarrier.cuh, mma.cuh): TMA loads into a mbarrier full/empty pipeline, a producer warpgroup beside
// eight consumer warps (setmaxnreg), the block-scaled m16n8k64 MMA, 128 weight rows x 256 tokens x K 128 per stage,
// token tiles walking fastest so the CTAs that run together share a weight tile.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
//
// BF16 outputs (SwiGLU's H, the down product's residual add) leave through shared memory: once the K loop is over, the
// code stages' memory is the block's output tile, slabs of 64 rows x 256 tokens in the 128-byte swizzle (the eight
// tokens a warp instruction touches fall in different banks).  An Add's residual slabs come in by TMA (their lines
// asked for a few stages before the K loop ends), the consumers write their rounded values into the tile and TMA
// stores write it out, so no thread waits on a load or a store of its own; the tile's token scales are copied into
// shared memory at the block's start for the same reason.  FP32 outputs go straight from the accumulators.
#include "basalt/prefill/fp4_dense.hpp"

#include "basalt/kernels/silu.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "basalt/log.hpp"

namespace basalt::prefill::fp4_dense {
namespace {

constexpr int kBT = 256;                  // tokens per block
constexpr int kBR = 128;                  // weight rows per block (SwiGLU: 64 gate rows and the same 64 up rows)
constexpr int kStages = 3;
constexpr int kConsumerWarps = 8;         // 4 token quarters x 2 row halves
constexpr int kProducerThreads = 128;     // one warpgroup, so setmaxnreg can move registers to the consumers
constexpr int kThreads = kConsumerWarps * 32 + kProducerThreads;
constexpr int kWarpTokens = kBT / 4, kWarpRows = kBR / 2;
constexpr int kMmaTokens = kWarpTokens / 16, kMmaRows = kWarpRows / 8;
constexpr int kK64 = 2;                   // 64-value MMA steps per stage (stage K = 128)
constexpr int kScaleSlots = (kStages + 2) / 2;   // an activation scale tile (256 values) serves two stages
constexpr int kScaleTileBytes = kBT * 16;        // 256 tokens x 16 groups

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "fp4 dense: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ------------------------------------------------------------------------------------------------- device

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nwait_loop_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra wait_done_%=;\nbra wait_loop_%=;\nwait_done_%=:\n}\n"
                 :
                 : "r"(smem_addr(b)), "r"(phase), "r"(0x989680u)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(b)), "r"(bytes) : "memory");
}
// Each thread that read a stage with generic-proxy loads orders them before the async-proxy refill (the empty arrive
// alone orders them only against generic writes).
__device__ __forceinline__ void fence_reads_before_refill() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// Ampere (sm_86) / Ada (sm_89) NVFP4 dense GEMM + SwiGLU using exact E2M1*UE4M3 -> FP16 + m16n8k16 FP16 Tensor Cores.
constexpr int kSm86BT = 64, kSm86BR = 64, kSm86BK = 32, kSm86Ld = 40;

struct Params {
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const uint8_t* b_codes[2];
    const uint8_t* b_scales[2];
    const float* gs;
    const float* ws[2];
    float* dst;
    __nv_bfloat16* hdst;
    float* amax;
    int64_t ld;
    int rows, K, tokens, tok_tiles;
};

__device__ __forceinline__ uint8_t f32_to_e2m1_rn_d(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint8_t sign = (uint8_t) ((bits >> 28) & 8u);
    const float a = fabsf(v);
    uint8_t c;
    if (!(a > 0.25f)) c = 0u;
    else if (a < 0.75f) c = 1u;
    else if (a <= 1.25f) c = 2u;
    else if (a < 1.75f) c = 3u;
    else if (a <= 2.5f) c = 4u;
    else if (a < 3.5f) c = 5u;
    else if (a <= 5.0f) c = 6u;
    else c = 7u;
    return sign | c;
}

__device__ __forceinline__ void decode_nvfp4_16(const uint8_t* code8, uint8_t sc_byte, uint16_t* dst16) {
    constexpr uint16_t kMag[8] = {0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};
    const __half_raw hs = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc_byte & 0x7Fu), __NV_E4M3);
    const __half2 sc2 = __half2(hs, hs);
    const uint2 cw = *reinterpret_cast<const uint2*>(code8);
    uint32_t out[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned b0 = (cw.x >> (8 * i)) & 0xFFu;
        const unsigned lo0 = ((b0 & 8u) << 12) | kMag[b0 & 7u];
        const unsigned hi0 = (((b0 >> 4) & 8u) << 12) | kMag[(b0 >> 4) & 7u];
        const unsigned p0 = lo0 | (hi0 << 16);
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&p0), sc2);
        out[i] = *reinterpret_cast<const uint32_t*>(&h0);

        const unsigned b1 = (cw.y >> (8 * i)) & 0xFFu;
        const unsigned lo1 = ((b1 & 8u) << 12) | kMag[b1 & 7u];
        const unsigned hi1 = (((b1 >> 4) & 8u) << 12) | kMag[(b1 >> 4) & 7u];
        const unsigned p1 = lo1 | (hi1 << 16);
        const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&p1), sc2);
        out[4 + i] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    *reinterpret_cast<uint4*>(dst16) = make_uint4(out[0], out[1], out[2], out[3]);
    *reinterpret_cast<uint4*>(dst16 + 8) = make_uint4(out[4], out[5], out[6], out[7]);
}

__device__ __forceinline__ void mma_f16_d(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                          unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void atomic_max_pos_float(float* addr, float val) {
    if (val <= 0.0f) return;
    atomicMax(reinterpret_cast<unsigned*>(addr), __float_as_uint(val));
}

template <bool SWIGLU, bool ADD, bool BF = false>
__global__ void __launch_bounds__(128, 2) kernel_sm86(const Params p) {
    __shared__ __align__(16) uint16_t sa[kSm86BT][kSm86Ld];
    __shared__ __align__(16) uint16_t sb[kSm86BR][kSm86Ld];

    const int tile_idx = (int) blockIdx.x;
    const int tt = tile_idx % p.tok_tiles;
    const int rt = tile_idx / p.tok_tiles;
    const int t0 = tt * kSm86BT;
    const int r0 = rt * kSm86BR;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int group = lane >> 2, tig = lane & 3;

    float acc0[2][4][4] = {};
    float acc1[2][4][4] = {};

    const int n_k256 = p.K >> 8;
    const int n_k64 = p.K >> 6;

    for (int k0 = 0; k0 < p.K; k0 += kSm86BK) {
        // 128 threads load 64 rows x 2 groups of 16 values = 128 groups (1 group per thread!)
        const int row = tid >> 1;
        const int g_in = tid & 1;
        const int g = (k0 >> 4) + g_in;

        // Load activation group
        if (t0 + row < p.tokens) {
            const int t = t0 + row;
            const int64_t a_sc_idx = ((int64_t) (t >> 8) * n_k256 + (g >> 4)) * 4096 + (t & 255) * 16 + (g & 15);
            decode_nvfp4_16(p.a_codes + (size_t) t * (p.K >> 1) + g * 8, p.a_scales[a_sc_idx], &sa[row][g_in * 16]);
        } else {
            *reinterpret_cast<uint4*>(&sa[row][g_in * 16]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sa[row][g_in * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }

        // Load weight 0 group
        if (r0 + row < p.rows) {
            const int r = r0 + row;
            const int64_t w_sc_idx = ((int64_t) (r >> 7) * n_k64 + (g >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3);
            decode_nvfp4_16(p.b_codes[0] + (size_t) r * (p.K >> 1) + g * 8, p.b_scales[0][w_sc_idx], &sb[row][g_in * 16]);
        } else {
            *reinterpret_cast<uint4*>(&sb[row][g_in * 16]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sb[row][g_in * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 16;
            unsigned af[2][4], bf[4][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = wm * 32 + mt * 16 + group;
                af[mt][0] = *reinterpret_cast<const unsigned*>(&sa[m0][ko + 2 * tig]);
                af[mt][1] = *reinterpret_cast<const unsigned*>(&sa[m0 + 8][ko + 2 * tig]);
                af[mt][2] = *reinterpret_cast<const unsigned*>(&sa[m0][ko + 8 + 2 * tig]);
                af[mt][3] = *reinterpret_cast<const unsigned*>(&sa[m0 + 8][ko + 8 + 2 * tig]);
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n0 = wn * 32 + nt * 8 + group;
                bf[nt][0] = *reinterpret_cast<const unsigned*>(&sb[n0][ko + 2 * tig]);
                bf[nt][1] = *reinterpret_cast<const unsigned*>(&sb[n0][ko + 8 + 2 * tig]);
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    mma_f16_d(acc0[mt][nt], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[nt][0], bf[nt][1]);
        }
        __syncthreads();

        if constexpr (SWIGLU) {
            if (r0 + row < p.rows) {
                const int r = r0 + row;
                const int64_t w_sc_idx = ((int64_t) (r >> 7) * n_k64 + (g >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3);
                decode_nvfp4_16(p.b_codes[1] + (size_t) r * (p.K >> 1) + g * 8, p.b_scales[1][w_sc_idx], &sb[row][g_in * 16]);
            } else {
                *reinterpret_cast<uint4*>(&sb[row][g_in * 16]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sb[row][g_in * 16 + 8]) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = ks * 16;
                unsigned af[2][4], bf[4][2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int m0 = wm * 32 + mt * 16 + group;
                    af[mt][0] = *reinterpret_cast<const unsigned*>(&sa[m0][ko + 2 * tig]);
                    af[mt][1] = *reinterpret_cast<const unsigned*>(&sa[m0 + 8][ko + 2 * tig]);
                    af[mt][2] = *reinterpret_cast<const unsigned*>(&sa[m0][ko + 8 + 2 * tig]);
                    af[mt][3] = *reinterpret_cast<const unsigned*>(&sa[m0 + 8][ko + 8 + 2 * tig]);
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int n0 = wn * 32 + nt * 8 + group;
                    bf[nt][0] = *reinterpret_cast<const unsigned*>(&sb[n0][ko + 2 * tig]);
                    bf[nt][1] = *reinterpret_cast<const unsigned*>(&sb[n0][ko + 8 + 2 * tig]);
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
                        mma_f16_d(acc1[mt][nt], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[nt][0], bf[nt][1]);
            }
            __syncthreads();
        }
    }

    const float ws0 = *p.ws[0];
    const float ws1 = SWIGLU ? *p.ws[1] : 0.0f;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tm0 = t0 + wm * 32 + mt * 16 + group;
        const int tm1 = tm0 + 8;
        const float gs0 = tm0 < p.tokens ? p.gs[tm0] : 0.0f;
        const float gs1 = tm1 < p.tokens ? p.gs[tm1] : 0.0f;
        float row_max0 = 0.0f, row_max1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int rn = r0 + wn * 32 + nt * 8 + 2 * tig;
            if (rn >= p.rows) continue;
            if constexpr (SWIGLU) {
                if (tm0 < p.tokens) {
                    const float g0 = acc0[mt][nt][0] * (gs0 * ws0), u0 = acc1[mt][nt][0] * (gs0 * ws1);
                    const float g1 = acc0[mt][nt][1] * (gs0 * ws0), u1 = acc1[mt][nt][1] * (gs0 * ws1);
                    const __nv_bfloat16 h0 = __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
                    const __nv_bfloat16 h1 = __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
                    p.hdst[(size_t) tm0 * p.ld + rn] = h0;
                    p.hdst[(size_t) tm0 * p.ld + rn + 1] = h1;
                    if (p.amax) row_max0 = fmaxf(row_max0, fmaxf(fabsf(__bfloat162float(h0)), fabsf(__bfloat162float(h1))));
                }
                if (tm1 < p.tokens) {
                    const float g2 = acc0[mt][nt][2] * (gs1 * ws0), u2 = acc1[mt][nt][2] * (gs1 * ws1);
                    const float g3 = acc0[mt][nt][3] * (gs1 * ws0), u3 = acc1[mt][nt][3] * (gs1 * ws1);
                    const __nv_bfloat16 h2 = __float2bfloat16_rn((g2 / (1.0f + __expf(-g2))) * u2);
                    const __nv_bfloat16 h3 = __float2bfloat16_rn((g3 / (1.0f + __expf(-g3))) * u3);
                    p.hdst[(size_t) tm1 * p.ld + rn] = h2;
                    p.hdst[(size_t) tm1 * p.ld + rn + 1] = h3;
                    if (p.amax) row_max1 = fmaxf(row_max1, fmaxf(fabsf(__bfloat162float(h2)), fabsf(__bfloat162float(h3))));
                }
            } else if constexpr (BF) {
                __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.dst);
                if (tm0 < p.tokens) {
                    float v0 = acc0[mt][nt][0] * (gs0 * ws0), v1 = acc0[mt][nt][1] * (gs0 * ws0);
                    __nv_bfloat16* o = dst + (size_t) tm0 * p.ld + rn;
                    if constexpr (ADD) { v0 += __bfloat162float(o[0]); v1 += __bfloat162float(o[1]); }
                    o[0] = __float2bfloat16_rn(v0); o[1] = __float2bfloat16_rn(v1);
                }
                if (tm1 < p.tokens) {
                    float v2 = acc0[mt][nt][2] * (gs1 * ws0), v3 = acc0[mt][nt][3] * (gs1 * ws0);
                    __nv_bfloat16* o = dst + (size_t) tm1 * p.ld + rn;
                    if constexpr (ADD) { v2 += __bfloat162float(o[0]); v3 += __bfloat162float(o[1]); }
                    o[0] = __float2bfloat16_rn(v2); o[1] = __float2bfloat16_rn(v3);
                }
            } else {
                if (tm0 < p.tokens) {
                    float* o = p.dst + (size_t) tm0 * p.ld + rn;
                    if constexpr (ADD) { o[0] += acc0[mt][nt][0] * (gs0 * ws0); o[1] += acc0[mt][nt][1] * (gs0 * ws0); }
                    else               { o[0]  = acc0[mt][nt][0] * (gs0 * ws0); o[1]  = acc0[mt][nt][1] * (gs0 * ws0); }
                }
                if (tm1 < p.tokens) {
                    float* o = p.dst + (size_t) tm1 * p.ld + rn;
                    if constexpr (ADD) { o[0] += acc0[mt][nt][2] * (gs1 * ws0); o[1] += acc0[mt][nt][3] * (gs1 * ws0); }
                    else               { o[0]  = acc0[mt][nt][2] * (gs1 * ws0); o[1]  = acc0[mt][nt][3] * (gs1 * ws0); }
                }
            }
        }
        if constexpr (SWIGLU) {
            if (p.amax) {
                row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
                row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
                row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
                row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));
                if (tig == 0) {
                    if (tm0 < p.tokens) atomic_max_pos_float(&p.amax[tm0], row_max0);
                    if (tm1 < p.tokens) atomic_max_pos_float(&p.amax[tm1], row_max1);
                }
            }
        }
    }
}

template <bool NORM, bool AMAX = false, class In = float, class Xn = float>
__global__ void quantize_kernel(const In* __restrict__ x, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                float* __restrict__ gs, int cols, int64_t ld, int64_t rows, const float* __restrict__ nw = nullptr,
                                float eps = 0.0f, Xn* __restrict__ xn = nullptr, const float* __restrict__ rowmax = nullptr) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int nb = cols / 16, ktiles = cols / 256;
    const int64_t tile_base = (r / kBT) * ktiles;
    uint8_t* srow = scales + (r % kBT) * 16;
    if (r >= rows) {   // padding of the last token tile: its scales are defined (zero), no codes are read
        for (int kt = lane; kt < ktiles; kt += 32) *reinterpret_cast<uint4*>(srow + (tile_base + kt) * kScaleTileBytes) = make_uint4(0, 0, 0, 0);
        return;
    }
    const In* xr = x + r * ld;
    float inv_rms = 1.0f;
    if (NORM) {
        float ss = 0.0f;
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 v;
                if constexpr (std::is_same_v<In, float>) {
                    v = *(const float4*) (xr + 16 * b + 4 * i);
                } else {
                    const uint2 u = *(const uint2*) (xr + 16 * b + 4 * i);
                    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                    const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                    v = make_float4(a.x, a.y, c.x, c.y);
                }
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        inv_rms = rsqrtf(ss / (float) cols + eps);
    }
    // value c of the row as the quantizer sees it
    auto val4 = [&](int c) -> float4 {
        float4 v;
        if constexpr (std::is_same_v<In, float>) {
            v = *(const float4*) (xr + c);
        } else {
            const uint2 u = *(const uint2*) (xr + c);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            v = make_float4(a.x, a.y, b.x, b.y);
        }
        if (NORM) {
            const float4 w = *(const float4*) (nw + c);
            v = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y, v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        }
        return v;
    };
    float amax = 0.0f;
    if (AMAX) {
        amax = rowmax[r];
    } else {
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = val4(16 * b + 4 * i);
                if (NORM && xn) {
                    if constexpr (std::is_same_v<Xn, float>) {
                        *(float4*) (xn + r * cols + 16 * b + 4 * i) = v;
                    } else {
                        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
                        const __nv_bfloat162 c = __floats2bfloat162_rn(v.z, v.w);
                        *reinterpret_cast<uint2*>(xn + r * cols + 16 * b + 4 * i) =
                            make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&c));
                    }
                }
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[r] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    for (int b = lane; b < nb; b += 32) {
        float v[16];
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 t = val4(16 * b + 4 * i);
            v[4 * i] = t.x; v[4 * i + 1] = t.y; v[4 * i + 2] = t.z; v[4 * i + 3] = t.w;
            m = fmaxf(m, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
        }
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short c;
            c = (unsigned short) (f32_to_e2m1_rn_d(v[2 * j] * inv) | (f32_to_e2m1_rn_d(v[2 * j + 1] * inv) << 4));
            w[j >> 2] |= (uint32_t) (c & 0xff) << (8 * (j & 3));
        }
        *reinterpret_cast<uint2*>(codes + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
        srow[(tile_base + b / 16) * kScaleTileBytes + (b & 15)] = (uint8_t) sb;
    }
}

// ----------------------------------------------------------------------------------------------------- host


int64_t padded(int64_t tokens) { return (tokens + kBT - 1) / kBT * kBT; }

template <bool SWIGLU, bool ADD, bool BF = false> void launch(Params p, const void* w0, const void* w1, int64_t rows, int64_t K,
                                             const void* act, int64_t tokens, cudaStream_t s) {
    const uint8_t* a = static_cast<const uint8_t*>(act);
    p.a_codes = a;
    p.a_scales = a + (size_t) tokens * (size_t) (K / 2);
    const uint8_t* wb0 = static_cast<const uint8_t*>(w0);
    p.b_codes[0] = wb0;
    p.b_scales[0] = wb0 + (size_t) rows * (size_t) (K / 2);
    if constexpr (SWIGLU) {
        const uint8_t* wb1 = static_cast<const uint8_t*>(w1);
        p.b_codes[1] = wb1;
        p.b_scales[1] = wb1 + (size_t) rows * (size_t) (K / 2);
    }
    p.rows = (int) rows;
    p.K = (int) K;
    p.tokens = (int) tokens;
    p.tok_tiles = (int) ((tokens + kSm86BT - 1) / kSm86BT);
    const int row_tiles = (int) ((rows + kSm86BR - 1) / kSm86BR);
    kernel_sm86<SWIGLU, ADD, BF><<<(unsigned) (row_tiles * p.tok_tiles), 128, 0, s>>>(p);
    ck(cudaGetLastError(), "product");
}

// `bf16`: the output rows are BF16, written by tensor stores (16-byte aligned, a multiple of 16 bytes apart).
void check(const void* a, const void* b, int64_t rows, int64_t K, int64_t tokens, const void* act, const void* dst, int64_t ld,
           const char* what, bool bf16 = false, const float* gs = nullptr) {
    const auto al = [](const void* v, size_t n) { return (reinterpret_cast<uintptr_t>(v) & (n - 1)) == 0; };
    if (rows <= 0 || rows % 128 || K <= 0 || K % 256 || tokens <= 0 || ld < rows || (ld & (bf16 ? 7 : 1)) || !al(a, 16) || !al(b, 16) ||
        !al(act, 16) || !al(dst, bf16 ? 16 : 8) || (bf16 && !al(gs, 16))) {
        basalt::log::error("basalt", "fp4 dense: %s: rows %lld K %lld tokens %lld ld %lld", what, (long long) rows, (long long) K,
                           (long long) tokens, (long long) ld);
        std::exit(1);
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) (cols / 2) + (size_t) padded(rows) * (size_t) (cols / 16);
}

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize %lld columns, ld %lld", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(x, codes, scales, gs, (int) cols, ld, rows);
    ck(cudaGetLastError(), "quantize");
}

void quantize_amax(const uint16_t* x, const float* rowmax, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs,
                   void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize %lld columns, ld %lld", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<false, true, __nv_bfloat16><<<grid, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), codes, scales, gs, (int) cols, ld, rows, nullptr, 0.0f,
                                                                          static_cast<float*>(nullptr), rowmax);
    ck(cudaGetLastError(), "quantize_amax");
}

void rms_norm_quantize(const float* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs, float* xn,
                       void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize %lld columns", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(x, codes, scales, gs, (int) cols, cols, rows, w, eps, xn);
    ck(cudaGetLastError(), "rms_norm_quantize");
}

void product(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs, int64_t tokens,
             float* dst, int64_t ld, bool add, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product");
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = dst;
    p.ld = ld;
    if (add) launch<false, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
    else launch<false, false>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void product_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                  int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product_bf16", true, gs);
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = reinterpret_cast<float*>(dst);
    p.ld = ld;
    launch<false, false, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void product_add_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                      int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product_add_bf16", true, gs);
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = reinterpret_cast<float*>(dst);
    p.ld = ld;
    launch<false, true, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void rms_norm_quantize(const uint16_t* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs,
                       uint16_t* xn, void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15) ||
        (xn && (reinterpret_cast<uintptr_t>(xn) & 15))) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize %lld columns", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<true, false, __nv_bfloat16, __nv_bfloat16><<<grid, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), codes, scales, gs, (int) cols, cols, rows, w, eps,
        reinterpret_cast<__nv_bfloat16*>(xn));
    ck(cudaGetLastError(), "rms_norm_quantize");
}

void swiglu(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
            const void* act, const float* gs, int64_t tokens, uint16_t* dst, int64_t ld, void* stream, float* amax) {
    check(w_gate, w_up, rows, K, tokens, act, dst, ld, "swiglu", true, gs);
    Params p{};
    p.amax = amax;
    if (amax && cudaMemsetAsync(amax, 0, (size_t) tokens * sizeof(float), (cudaStream_t) stream) != cudaSuccess)
        ck(cudaGetLastError(), "swiglu amax");
    p.gs = gs;
    p.ws[0] = s_gate;
    p.ws[1] = s_up;
    p.hdst = reinterpret_cast<__nv_bfloat16*>(dst);
    p.ld = ld;
    launch<true, false>(p, w_gate, w_up, rows, K, act, tokens, (cudaStream_t) stream);
}

}  // namespace basalt::prefill::fp4_dense
