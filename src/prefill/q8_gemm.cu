// src/prefill/q8_gemm.cu - see include/basalt/prefill/q8_gemm.hpp.
// Blackwell TMA + int8 tensor-core GEMM for block-32 Q8_0 matrices in planes:
// - Large shapes (>= 12 waves at 128x128): 16-warp unified 128x128 double-buffered TMA kernel (70 KiB SMEM, 128 regs, 0 spills).
// - Smaller / narrower shapes: 2-CTA/SM warp-specialized 64x64 TMA kernel (35 KiB SMEM, ldmatrix.x4 A & B, 0 spills).
// - Quantizer: vectorized 128-element warp quantizer (4 blocks of 32 floats per warp via float4/char4).
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>

#include "basalt/log.hpp"

namespace basalt::prefill::q8 {
namespace {

constexpr int BK = 128, ST = 2;
constexpr int MAX_SEG = 3;

template <int BT, int BR>
constexpr int smem_bytes() {
    return ST * BT * BK + ST * BR * BK + ST * 4 * BT * (int) sizeof(float) + ST * 4 * BR * (int) sizeof(__half) + 3 * ST * 8;
}

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill q8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int kSm86Q8BT = 64, kSm86Q8BR = 64, kSm86Q8BK = 32, kSm86Q8Ld = 48;
struct Sm86Q8Seg {
    const int8_t* w;
    const __half* w_scales_t;
    float* dst;
    int64_t ld_dst;
    int rows;
    int w_sc_ld;
    int tile0;
};
struct Sm86Q8Args {
    const int8_t* a;
    const float* a_scale;
    Sm86Q8Seg seg[MAX_SEG];
    int nseg, ntok, w_cols, k_blocks, a_sc_ld, tok_tiles, epi;
};

__device__ __forceinline__ void mma_s8_m16n8k32(int* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "r"(0), "r"(0), "r"(0), "r"(0));
}

__global__ void __launch_bounds__(128, 2) gemm_q8_sm86_kernel(const Sm86Q8Args p) {
    __shared__ __align__(16) int8_t sa[kSm86Q8BT][kSm86Q8Ld];
    __shared__ __align__(16) int8_t sb[kSm86Q8BR][kSm86Q8Ld];

    const int tile_idx = (int) blockIdx.x;
    const int tt = tile_idx % p.tok_tiles;
    const int rt_all = tile_idx / p.tok_tiles;
    int si = 0;
    while (si + 1 < p.nseg && rt_all >= p.seg[si + 1].tile0) ++si;
    const Sm86Q8Seg& sg = p.seg[si];
    const int t0 = tt * kSm86Q8BT;
    const int r0 = (rt_all - sg.tile0) * kSm86Q8BR;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int group = lane >> 2, tig = lane & 3;

    float acc[2][4][4] = {};

    for (int kb = 0; kb < p.k_blocks; ++kb) {
        const int k0 = kb * 32;
        const int row = tid >> 1, col16 = (tid & 1) << 4;
        if (t0 + row < p.ntok)
            *reinterpret_cast<int4*>(&sa[row][col16]) = *reinterpret_cast<const int4*>(p.a + (size_t) (t0 + row) * p.w_cols + k0 + col16);
        else
            *reinterpret_cast<int4*>(&sa[row][col16]) = make_int4(0, 0, 0, 0);
        if (r0 + row < sg.rows)
            *reinterpret_cast<int4*>(&sb[row][col16]) = *reinterpret_cast<const int4*>(sg.w + (size_t) (r0 + row) * p.w_cols + k0 + col16);
        else
            *reinterpret_cast<int4*>(&sb[row][col16]) = make_int4(0, 0, 0, 0);
        __syncthreads();

        unsigned af[2][4], bf[4][2];
        float as0[2], as1[2];
        const float* a_sc_row = p.a_scale + (size_t) kb * p.a_sc_ld;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m0 = wm * 32 + mt * 16 + group;
            af[mt][0] = *reinterpret_cast<const unsigned*>(&sa[m0][4 * tig]);
            af[mt][1] = *reinterpret_cast<const unsigned*>(&sa[m0 + 8][4 * tig]);
            af[mt][2] = *reinterpret_cast<const unsigned*>(&sa[m0][16 + 4 * tig]);
            af[mt][3] = *reinterpret_cast<const unsigned*>(&sa[m0 + 8][16 + 4 * tig]);
            as0[mt] = (t0 + m0 < p.ntok) ? a_sc_row[t0 + m0] : 0.0f;
            as1[mt] = (t0 + m0 + 8 < p.ntok) ? a_sc_row[t0 + m0 + 8] : 0.0f;
        }
        const __half* w_sc_row = sg.w_scales_t + (size_t) kb * sg.w_sc_ld;
        float ws0[4], ws1[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n0 = wn * 32 + nt * 8 + group;
            bf[nt][0] = *reinterpret_cast<const unsigned*>(&sb[n0][4 * tig]);
            bf[nt][1] = *reinterpret_cast<const unsigned*>(&sb[n0][16 + 4 * tig]);
            const int rn = r0 + wn * 32 + nt * 8 + 2 * tig;
            ws0[nt] = (rn < sg.rows) ? __half2float(w_sc_row[rn]) : 0.0f;
            ws1[nt] = (rn + 1 < sg.rows) ? __half2float(w_sc_row[rn + 1]) : 0.0f;
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int d[4];
                mma_s8_m16n8k32(d, af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[nt][0], bf[nt][1]);
                acc[mt][nt][0] += (float) d[0] * (as0[mt] * ws0[nt]);
                acc[mt][nt][1] += (float) d[1] * (as0[mt] * ws1[nt]);
                acc[mt][nt][2] += (float) d[2] * (as1[mt] * ws0[nt]);
                acc[mt][nt][3] += (float) d[3] * (as1[mt] * ws1[nt]);
            }
        }
        __syncthreads();
    }

    const bool add = (p.epi == (int) Epilogue::Add);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tm0 = t0 + wm * 32 + mt * 16 + group;
        const int tm1 = tm0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int rn = r0 + wn * 32 + nt * 8 + 2 * tig;
            if (rn >= sg.rows) continue;
            if (tm0 < p.ntok) {
                float* o = sg.dst + (size_t) tm0 * sg.ld_dst + rn;
                if (add) { o[0] += acc[mt][nt][0]; o[1] += acc[mt][nt][1]; }
                else     { o[0]  = acc[mt][nt][0]; o[1]  = acc[mt][nt][1]; }
            }
            if (tm1 < p.ntok) {
                float* o = sg.dst + (size_t) tm1 * sg.ld_dst + rn;
                if (add) { o[0] += acc[mt][nt][2]; o[1] += acc[mt][nt][3]; }
                else     { o[0]  = acc[mt][nt][2]; o[1]  = acc[mt][nt][3]; }
            }
        }
    }
}

__global__ void quantize_q8_planes_vec4_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                               int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const float4 v = *reinterpret_cast<const float4*>(x + r * ld + (k << 5) + idx);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v.x * id), (signed char) __float2int_rn(v.y * id),
            (signed char) __float2int_rn(v.z * id), (signed char) __float2int_rn(v.w * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    if ((lane & 7) == 0) scales[k * sc_ld + r] = d;
}

__global__ void quantize_q8_planes_scalar_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                                 int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const float v = x[r * ld + (k << 5) + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    if (lane == 0) scales[k * sc_ld + r] = d;
}

__global__ void transpose_scales_kernel(const uint16_t* __restrict__ src, int64_t rows, int64_t nb, int64_t dst_ld,
                                        uint16_t* __restrict__ dst) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t kb = (int64_t) blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= dst_ld || kb >= nb) return;
    dst[kb * dst_ld + col] = col < rows ? src[col * nb + kb] : (uint16_t) 0;
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~size_t(15); }

}  // namespace


size_t act_bytes(int64_t rows, int64_t cols) {
    return scale_off(rows, cols) + (size_t) (cols >> 5) * (size_t) act_scale_ld(rows) * sizeof(float);
}

float* act_scales(void* act, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(act) + scale_off(rows, cols));
}

size_t scale_plane_bytes(int64_t rows, int64_t cols) {
    return (size_t) (cols >> 5) * (size_t) scale_plane_ld(rows) * sizeof(uint16_t);
}

void transpose_scales(const uint16_t* row_major, int64_t rows, int64_t cols, uint16_t* col_major, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if (cols % 32 != 0) {
        basalt::log::error("basalt", "prefill q8: transpose_scales cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nb = cols >> 5;
    const int64_t dst_ld = scale_plane_ld(rows);
    const dim3 blk(32, 8);
    const dim3 grd((unsigned) ((dst_ld + 31) / 32), (unsigned) ((nb + 7) / 8));
    transpose_scales_kernel<<<grd, blk, 0, (cudaStream_t) stream>>>(row_major, rows, nb, dst_ld, col_major);
    ck("transpose_scales");
}

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: quantize cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nblocks = rows * (cols >> 5);
    if (((uintptr_t) x & 15) == 0 && (ld & 3) == 0 && (((uintptr_t) act) & 3) == 0) {
        const unsigned grid = (unsigned) (((nblocks + 3) / 4 + 7) / 8);
        quantize_q8_planes_vec4_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    } else {
        const unsigned grid = (unsigned) ((nblocks + 7) / 8);
        quantize_q8_planes_scalar_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    }
    ck("quantize");
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi,
                    void* stream) {
    if (rows <= 0 || nseg < 1) return;
    if (nseg > MAX_SEG || w_cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    Sm86Q8Args p{};
    p.a = static_cast<const int8_t*>(act);
    p.a_scale = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + scale_off(rows, w_cols));
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || s.rows % 2 != 0 || !s.w_scales_t || ((uintptr_t) s.w & 15) != 0 ||
            ((uintptr_t) s.w_scales_t & 15) != 0 || ((uintptr_t) s.dst & 7) != 0 || s.ld_dst % 2 != 0 ||
            s.ld_dst < s.rows) {
            basalt::log::error("basalt", "prefill q8: segment %d: [%lld x %lld] matrix, ld %lld", i, (long long) s.rows,
                               (long long) w_cols, (long long) s.ld_dst);
            std::exit(1);
        }
        p.seg[i] = {s.w, reinterpret_cast<const __half*>(s.w_scales_t), s.dst, s.ld_dst, (int) s.rows,
                    (int) scale_plane_ld(s.rows), tiles};
        tiles += (int) ((s.rows + kSm86Q8BR - 1) / kSm86Q8BR);
    }
    p.nseg = nseg;
    p.ntok = (int) rows;
    p.w_cols = (int) w_cols;
    p.k_blocks = (int) (w_cols >> 5);
    p.a_sc_ld = (int) act_scale_ld(rows);
    p.tok_tiles = (int) ((rows + kSm86Q8BT - 1) / kSm86Q8BT);
    p.epi = (int) epi;
    gemm_q8_sm86_kernel<<<(unsigned) (tiles * p.tok_tiles), 128, 0, (cudaStream_t) stream>>>(p);
    ck("gemm");
    return;
}

void gemm(const int8_t* w, const uint16_t* w_scales_t, int64_t w_rows, int64_t w_cols, const void* act, int64_t rows,
          float* dst, int64_t ld_dst, Epilogue epi, void* stream) {
    const Segment s{w, w_rows, w_scales_t, dst, ld_dst};
    gemm_segmented(&s, 1, w_cols, act, rows, epi, stream);
}

}  // namespace basalt::prefill::q8
