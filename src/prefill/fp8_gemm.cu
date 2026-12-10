// src/prefill/fp8_gemm.cu - see include/basalt/prefill/fp8_gemm.hpp.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
// The product follows Infernix's fp8_a8_tma_mma_kernel (src/ops/linear/fp8/fp8_a8_tma_mma.cuh, fp8_a8_mma_common.cuh,
// src/ops/common/mbarrier.cuh, mma.cuh): one producer warp streams 128-byte-swizzled TMA tiles (128 tokens x 128 K of
// activations, 256 weight rows x 128 K) through a two-stage mbarrier ring, eight consumer warps as 2 (tokens) x 4
// (rows), each 64 tokens x 64 rows, ldmatrix fragments ping-ponged over the four k32 steps, one CTA per SM, the token
// tiles fastest in the grid.  The activations are the mma's A (m16) and the weight rows its B (n8), so a thread's
// accumulator pair is two adjacent weight rows of one token.  The mma is the block-scaled form with both scales 2^0 (the
// plain e4m3 form accumulates at half rate); fp32 accumulation over K in order, the two scales applied
// with rounded multiplies once at the end, so a row's bits do not depend on the chunk length or the tile it falls in.
// One product may span up to three weight matrices that share the activations (each with its own scale, output and
// stride): their row tiles run in one grid.
//
// BF16 outputs leave through shared memory: once the K loop is over, the weight stages' memory is the block's output
// tile, four slabs of 64 rows x 128 tokens in the 128-byte swizzle (the eight tokens a warp instruction touches fall in
// different banks).  An Add's residual slabs come in by TMA (their lines asked for a few stages before the K loop
// ends), the consumers write their rounded values into the tile and TMA stores write it out, so no thread waits on a
// load or a store of its own; the tile's token scales are copied into shared memory at the block's start for the same
// reason.  FP32 outputs go straight from the accumulators.
#include "basalt/prefill/fp8_gemm.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "basalt/log.hpp"

namespace basalt::prefill::fp8 {
namespace {

constexpr int BT = 128, BR = 256, BK = 128, ST = 2;     // tokens, weight rows, K per stage, stages
constexpr int WT = 2, WR = 4;                           // consumer warps over tokens, rows
constexpr int NCONS = WT * WR * 32, NT = NCONS + 32;    // consumer threads; plus the producer warp
constexpr int WTOK = BT / WT, WROW = BR / WR;           // a warp's 64 tokens x 64 rows
constexpr int MT = WTOK / 16, MR = WROW / 8;            // its mma tiles: 4 x 8
constexpr int ACT_BYTES = ST * BT * BK, W_BYTES = ST * BR * BK;
// A block's BF16 output tile takes the weight stages' memory: slabs of SLAB_ROWS rows (128 bytes a token)
constexpr int SLAB_ROWS = 64, SLABS = BR / SLAB_ROWS, SLAB_BYTES = BT * SLAB_ROWS * 2;
constexpr int OUT_BYTES = SLABS * SLAB_BYTES;
constexpr int FETCH_STAGES = 6;                         // stages before the K loop's end an Add asks for its residual lines
static_assert(OUT_BYTES <= W_BYTES && WROW == SLAB_ROWS && MR == 8, "a warp's rows are one slab, its fragments the slab's 16-byte pieces");
// the stages, the barriers (full and empty per stage, the output tile's two), the tile's token scales
constexpr int SMEM = ACT_BYTES + W_BYTES + (2 * ST + 2) * 8 + BT * 4;
constexpr int MAX_SEG = 3;

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// A tensor map as a kernel argument: the descriptor type is aligned more strictly than the hardware needs on newer
// toolkits, and a by-value argument with that alignment is not representable on every host compiler (MSVC), so the
// argument carries the bytes at the 64-byte boundary the hardware requires and the kernel reads them as a descriptor.
// Ampere (sm_86) / Ada (sm_89) FP8 GEMM: exact E4M3 -> FP16 dequant into shared memory + m16n8k16 FP16 Tensor Cores.
constexpr int kSm86BT = 64, kSm86BR = 64, kSm86BK = 32, kSm86SmemLd = 40;
struct Sm86Seg {
    const uint8_t* w;
    const float* w_scale;
    void* dst;
    int64_t ld_dst;
    int rows;
    int tile0;
};
struct Sm86Args {
    const uint8_t* a;
    const float* a_scale;
    Sm86Seg seg[MAX_SEG];
    int nseg, ntok, w_cols, tok_tiles, epi;
};

__device__ __forceinline__ void mma_f16_m16n8k16(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                 unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool BF16>
__global__ void __launch_bounds__(128, 2) gemm_sm86_kernel(const Sm86Args p) {
    __shared__ __align__(16) uint16_t sa[kSm86BT][kSm86SmemLd];
    __shared__ __align__(16) uint16_t sb[kSm86BR][kSm86SmemLd];

    const int tile_idx = (int) blockIdx.x;
    const int tt = tile_idx % p.tok_tiles;
    const int rt_all = tile_idx / p.tok_tiles;
    int si = 0;
    while (si + 1 < p.nseg && rt_all >= p.seg[si + 1].tile0) ++si;
    const Sm86Seg& sg = p.seg[si];
    const int t0 = tt * kSm86BT;
    const int r0 = (rt_all - sg.tile0) * kSm86BR;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int group = lane >> 2, tig = lane & 3;

    float acc[2][4][4] = {};

    for (int k0 = 0; k0 < p.w_cols; k0 += kSm86BK) {
        for (int idx = tid; idx < kSm86BT * (kSm86BK / 8); idx += 128) {
            const int row = idx >> 2, col8 = (idx & 3) << 3;
            uint16_t* dst_a = &sa[row][col8];
            if (t0 + row < p.ntok) {
                const uint2 u = *reinterpret_cast<const uint2*>(p.a + (size_t) (t0 + row) * p.w_cols + k0 + col8);
                __half2_raw h[4];
                h[0] = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u.x & 0xFFFFu), __NV_E4M3);
                h[1] = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u.x >> 16), __NV_E4M3);
                h[2] = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u.y & 0xFFFFu), __NV_E4M3);
                h[3] = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u.y >> 16), __NV_E4M3);
                *reinterpret_cast<uint4*>(dst_a) = *reinterpret_cast<const uint4*>(h);
            } else {
                *reinterpret_cast<uint4*>(dst_a) = make_uint4(0, 0, 0, 0);
            }
            uint16_t* dst_b = &sb[row][col8];
            if (r0 + row < sg.rows) {
                const uint2 u = *reinterpret_cast<const uint2*>(sg.w + (size_t) (r0 + row) * p.w_cols + k0 + col8);
                __half2_raw h[4];
                h[0] = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u.x & 0xFFFFu), __NV_E4M3);
                h[1] = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u.x >> 16), __NV_E4M3);
                h[2] = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u.y & 0xFFFFu), __NV_E4M3);
                h[3] = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u.y >> 16), __NV_E4M3);
                *reinterpret_cast<uint4*>(dst_b) = *reinterpret_cast<const uint4*>(h);
            } else {
                *reinterpret_cast<uint4*>(dst_b) = make_uint4(0, 0, 0, 0);
            }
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
                    mma_f16_m16n8k16(acc[mt][nt], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[nt][0], bf[nt][1]);
        }
        __syncthreads();
    }

    const float ws = sg.w_scale ? *sg.w_scale : 1.0f;
    const bool add = (p.epi == (int) Epilogue::Add || p.epi == (int) Epilogue::AddBf16);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tm0 = t0 + wm * 32 + mt * 16 + group;
        const int tm1 = tm0 + 8;
        const float sc0 = tm0 < p.ntok ? p.a_scale[tm0] * ws : 0.0f;
        const float sc1 = tm1 < p.ntok ? p.a_scale[tm1] * ws : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int rn = r0 + wn * 32 + nt * 8 + 2 * tig;
            if (rn >= sg.rows) continue;
            if constexpr (BF16) {
                uint16_t* dst = static_cast<uint16_t*>(sg.dst);
                if (tm0 < p.ntok) {
                    float v0 = acc[mt][nt][0] * sc0, v1 = acc[mt][nt][1] * sc0;
                    uint16_t* o = dst + (size_t) tm0 * sg.ld_dst + rn;
                    if (add) { v0 += __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(o)); v1 += __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(o + 1)); }
                    *reinterpret_cast<__nv_bfloat16*>(o) = __float2bfloat16_rn(v0);
                    *reinterpret_cast<__nv_bfloat16*>(o + 1) = __float2bfloat16_rn(v1);
                }
                if (tm1 < p.ntok) {
                    float v2 = acc[mt][nt][2] * sc1, v3 = acc[mt][nt][3] * sc1;
                    uint16_t* o = dst + (size_t) tm1 * sg.ld_dst + rn;
                    if (add) { v2 += __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(o)); v3 += __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(o + 1)); }
                    *reinterpret_cast<__nv_bfloat16*>(o) = __float2bfloat16_rn(v2);
                    *reinterpret_cast<__nv_bfloat16*>(o + 1) = __float2bfloat16_rn(v3);
                }
            } else {
                float* dst = static_cast<float*>(sg.dst);
                if (tm0 < p.ntok) {
                    float* o = dst + (size_t) tm0 * sg.ld_dst + rn;
                    if (add) { o[0] += acc[mt][nt][0] * sc0; o[1] += acc[mt][nt][1] * sc0; }
                    else { o[0] = acc[mt][nt][0] * sc0; o[1] = acc[mt][nt][1] * sc0; }
                }
                if (tm1 < p.ntok) {
                    float* o = dst + (size_t) tm1 * sg.ld_dst + rn;
                    if (add) { o[0] += acc[mt][nt][2] * sc1; o[1] += acc[mt][nt][3] * sc1; }
                    else { o[0] = acc[mt][nt][2] * sc1; o[1] = acc[mt][nt][3] * sc1; }
                }
            }
        }
    }
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

// One block per row: amax over the row, then E4M3 codes of x * 448 / amax (saturating, round to nearest even).
// NORM: the row is RMSNorm'd first (x * rsqrt(mean(x^2) + eps) * nw), the normed row optionally written to xn.
// In: float or __nv_bfloat16 rows (xn, when written, in the same type).
__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 load4(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void store4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
__device__ __forceinline__ void store4(__nv_bfloat16* p, float4 v) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(p) = make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
}
template <bool NORM, class In = float>
__global__ void __launch_bounds__(256) quantize_kernel(const In* __restrict__ x, int64_t cols, int64_t ld,
                                                      uint8_t* __restrict__ codes, float* __restrict__ scale,
                                                      const float* __restrict__ nw = nullptr, float eps = 0.0f,
                                                      In* __restrict__ xn = nullptr) {
    __shared__ float red[8];
    __shared__ float inv_s, inv_rms_s;
    const In* xr = x + (int64_t) blockIdx.x * ld;
    float inv_rms = 1.0f;
    if (NORM) {
        float ss = 0.0f;
        for (int64_t i = threadIdx.x * 4; i < cols; i += 1024) {
            const float4 v = load4(xr + i);
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
        __syncthreads();
        if (threadIdx.x == 0) {
            float t = 0.0f;
            for (int i = 0; i < 8; ++i) t += red[i];
            inv_rms_s = rsqrtf(t / (float) cols + eps);
        }
        __syncthreads();
        inv_rms = inv_rms_s;
    }
    auto val4 = [&](int64_t i) -> float4 {
        float4 v = load4(xr + i);
        if (NORM) {
            const float4 w = *reinterpret_cast<const float4*>(nw + i);
            v = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y, v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        }
        return v;
    };
    float m = 0.0f;
    for (int64_t i = threadIdx.x * 4; i < cols; i += 1024) {
        const float4 v = val4(i);
        if (NORM && xn) store4(xn + (int64_t) blockIdx.x * cols + i, v);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < 8; ++i) t = fmaxf(t, red[i]);
        scale[blockIdx.x] = t / 448.0f;
        const float raw_inv = t > 0.0f ? 448.0f / t : 0.0f;
        inv_s = isfinite(raw_inv) ? raw_inv : 0.0f;
    }
    __syncthreads();
    const float inv = inv_s;
    uint8_t* cr = codes + (int64_t) blockIdx.x * cols;
    for (int64_t i = threadIdx.x * 4; i < cols; i += 1024) {
        const float4 v = val4(i);
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint32_t*>(cr + i) = (uint32_t) lo | ((uint32_t) hi << 16);
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * sizeof(float) + 16; }
float* act_scales(void* act, int64_t rows, int64_t cols) { return (float*) ((uint8_t*) act + scale_off(rows, cols)); }

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0 || ld % 4 != 0) {
        basalt::log::error("basalt", "prefill fp8: rows of %lld values (ld %lld)", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    float* scale = (float*) (codes + scale_off(rows, cols));
    quantize_kernel<false><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, cols, ld, codes, scale);
    ck("quantize");
}

void rms_norm_quantize(const float* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* xn, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0 || cols % 4 != 0) {
        basalt::log::error("basalt", "prefill fp8: rows of %lld values (norm)", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    float* scale = (float*) (codes + scale_off(rows, cols));
    quantize_kernel<true><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, cols, cols, codes, scale, w, eps, xn);
    ck("quantize");
}

void rms_norm_quantize(const uint16_t* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, uint16_t* xn,
                       void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0 || cols % 4 != 0) {
        basalt::log::error("basalt", "prefill fp8: rows of %lld values (norm)", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    float* scale = (float*) (codes + scale_off(rows, cols));
    quantize_kernel<true, __nv_bfloat16><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), cols, cols, codes, scale, w, eps, reinterpret_cast<__nv_bfloat16*>(xn));
    ck("quantize");
}

namespace {
}  // namespace


void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi, void* stream) {
    if (rows <= 0 || nseg < 1) return;
    if (nseg > MAX_SEG || w_cols % 64 != 0) {
        basalt::log::error("basalt", "prefill fp8: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    const bool bf16 = epi == Epilogue::StoreBf16 || epi == Epilogue::AddBf16;
    Sm86Args p{};
    p.a = static_cast<const uint8_t*>(act);
    p.a_scale = reinterpret_cast<const float*>(p.a + scale_off(rows, w_cols));
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || s.rows % 128 != 0 || ((uintptr_t) s.w & 15) != 0 || ((uintptr_t) s.dst & (bf16 ? 15 : 7)) != 0 ||
            s.ld_dst % (bf16 ? 8 : 2) != 0 || s.ld_dst < s.rows) {
            basalt::log::error("basalt", "prefill fp8: segment %d: [%lld x %lld] matrix, ld %lld", i, (long long) s.rows,
                               (long long) w_cols, (long long) s.ld_dst);
            std::exit(1);
        }
        p.seg[i] = {s.w, s.w_scale, s.dst, s.ld_dst, (int) s.rows, tiles};
        tiles += (int) ((s.rows + kSm86BR - 1) / kSm86BR);
    }
    p.nseg = nseg;
    p.ntok = (int) rows;
    p.w_cols = (int) w_cols;
    p.tok_tiles = (int) ((rows + kSm86BT - 1) / kSm86BT);
    p.epi = (int) epi;
    if (bf16) gemm_sm86_kernel<true><<<(unsigned) (tiles * p.tok_tiles), 128, 0, (cudaStream_t) stream>>>(p);
    else      gemm_sm86_kernel<false><<<(unsigned) (tiles * p.tok_tiles), 128, 0, (cudaStream_t) stream>>>(p);
    ck("gemm");
    return;
}

void gemm(const uint8_t* w, int64_t w_rows, int64_t w_cols, const float* w_scale, const void* act, int64_t rows, void* dst,
          int64_t ld_dst, Epilogue epi, void* stream) {
    const Segment s{w, w_rows, w_scale, dst, ld_dst};
    gemm_segmented(&s, 1, w_cols, act, rows, epi, stream);
}

}  // namespace basalt::prefill::fp8
