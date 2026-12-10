// src/models/qwen4exp/kernels/hc8_gr.cu - the hyper-connection read on the matrices' 8-bit copies (int8, one f16 scale per 32
// values of a row; hc_fused.hpp) for every caller that does not run hc_fused_read: fused_gr_read, fused_gr_read_multi
// and gr_read hand such matrices here.  Three kernels:
//
//   norm : R' = R + bo_prev * 2 sigmoid(inj_prev / hc) into R_out (when apply),  rs[c] = rsqrt(mean(R'[c]^2) + eps)
//   down : lo[k] = silu((q_down[k] . xn) / hc),  inject[c] = q_inject[c] . xn,  xn = R' * w_norm * rs (on the fly)
//   up   : mixed[d] = mean_c xn[c,d] * sigmoid(q_up[c*n_embd + d] . lo)
//
// Every token's values come from the same operations in the same order whatever the token count.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/core/diag.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int MT = kFusedGrMaxT;
constexpr int MAX_HC = 4;
constexpr int MAX_LR = 512;
constexpr int G8 = 32;
constexpr int DOWN_ROWS = 2;      // rows per down CTA
constexpr int DOWN_THREADS = 160;
constexpr int UP_THREADS = 256;

struct Hc8Gr {
    const float* R[MT];
    float* R_out[MT];
    const float* bo[MT];
    const float* inj_prev[MT];
    float* lo[MT];
    float* rs[MT];
    float* inj_out[MT];
    float* mixed[MT];
    const float* w_norm;
    const int8_t* qd;
    const uint16_t* sd;
    const int8_t* qu;
    const uint16_t* su;
    const int8_t* qi;
    const uint16_t* si;
    int sd_row, su_row, si_row;
    int T, n, hc, lr, ninj;
    bool apply;
    bool up_apply;   // the up kernel forms R' (and writes R_out): the down kernel left R as it was
    float eps;
};

__device__ __forceinline__ const float* src_of(const Hc8Gr& p, int t) { return p.apply ? p.R_out[t] : p.R[t]; }
__device__ __forceinline__ float s8(uint32_t w, int j) { return (float) (int) (int8_t) (w >> (8 * j)); }
__device__ __forceinline__ float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// one CTA per (stream, token)
__device__ void hc8_norm(const Hc8Gr& p, int c, int t) {
    __shared__ float red[32];
    const int n = p.n;
    const float* r = p.R[t] + (size_t) c * n;
    float w = 0.0f;
    if (p.apply) w = 2.0f / (1.0f + expf(-p.inj_prev[t][c] / (float) p.hc));
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = r[i];
        if (p.apply) {
            v = fmaf(p.bo[t][i], w, v);
            p.R_out[t][(size_t) c * n + i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int k = 0; k < (int) (blockDim.x >> 5); ++k) s += red[k];
        p.rs[t][c] = rsqrtf(s / (float) n + p.eps);
    }
}
__global__ void hc8_norm_kernel(Hc8Gr p) { hc8_norm(p, blockIdx.x, blockIdx.y); }

// DOWN_ROWS rows of [q_down; q_inject] per CTA; a thread takes whole scale groups
__device__ void hc8_down(const Hc8Gr& p, int blk) {
    __shared__ float red[DOWN_THREADS / 32][DOWN_ROWS][MT];
    const int D = p.n * p.hc, gpr = D / G8, nrows = p.lr + p.ninj;
    const int8_t* q[DOWN_ROWS];
    const uint16_t* s[DOWN_ROWS];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r) {
        const int k = min(blk * DOWN_ROWS + r, nrows - 1);
        if (k < p.lr) { q[r] = p.qd + (size_t) k * D; s[r] = p.sd + (size_t) k * p.sd_row; }
        else { q[r] = p.qi + (size_t) (k - p.lr) * D; s[r] = p.si + (size_t) (k - p.lr) * p.si_row; }
    }
    float acc[DOWN_ROWS][MT];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[r][t] = 0.0f;
    for (int g = threadIdx.x; g < gpr; g += blockDim.x) {
        const int col0 = g * G8, c = col0 / p.n;
        float wq[DOWN_ROWS][G8];
        float sc[DOWN_ROWS];
        {
            float wn[G8];
            const float4* w4 = reinterpret_cast<const float4*>(p.w_norm + col0);
#pragma unroll
            for (int j = 0; j < G8 / 4; ++j) {
                const float4 v = w4[j];
                wn[4 * j] = v.x; wn[4 * j + 1] = v.y; wn[4 * j + 2] = v.z; wn[4 * j + 3] = v.w;
            }
#pragma unroll
            for (int r = 0; r < DOWN_ROWS; ++r) {
                const uint4 a = reinterpret_cast<const uint4*>(q[r] + col0)[0];
                const uint4 b = reinterpret_cast<const uint4*>(q[r] + col0)[1];
                const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (int i = 0; i < G8; ++i) wq[r][i] = s8(w[i >> 2], i & 3) * wn[i];
                sc[r] = f16f(s[r][g]);
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < p.T) {
                const float4* x4 = reinterpret_cast<const float4*>(src_of(p, t) + col0);
                float d[DOWN_ROWS];
#pragma unroll
                for (int r = 0; r < DOWN_ROWS; ++r) d[r] = 0.0f;
#pragma unroll
                for (int j = 0; j < G8 / 4; ++j) {
                    const float4 v = x4[j];
#pragma unroll
                    for (int r = 0; r < DOWN_ROWS; ++r) {
                        d[r] = fmaf(wq[r][4 * j], v.x, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 1], v.y, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 2], v.z, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 3], v.w, d[r]);
                    }
                }
                const float rs = p.rs[t][c];
#pragma unroll
                for (int r = 0; r < DOWN_ROWS; ++r) acc[r][t] = fmaf(sc[r] * rs, d[r], acc[r][t]);
            }
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < p.T) {
                float v = acc[r][t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) red[warp][r][t] = v;
            }
        }
    __syncthreads();
    if (threadIdx.x < DOWN_ROWS * MT) {
        const int r = threadIdx.x / MT, t = threadIdx.x % MT, k = blk * DOWN_ROWS + r;
        if (t < p.T && k < nrows) {
            float v = 0.0f;
            for (int w = 0; w < (int) (blockDim.x >> 5); ++w) v += red[w][r][t];
            if (k < p.lr) {
                const float x = v / (float) p.hc;
                p.lo[t][k] = x / (1.0f + expf(-x));
            } else {
                p.inj_out[t][k - p.lr] = v;
            }
        }
    }
}
__global__ void __launch_bounds__(DOWN_THREADS) hc8_down_kernel(Hc8Gr p) { hc8_down(p, blockIdx.x); }

// one warp per output column d: the hc rows c*n + d, lo staged in shared memory; a lane takes 4-value chunks
__device__ void hc8_up(const Hc8Gr& p, int blk) {
    __shared__ __align__(16) float slo[MT * MAX_LR];
    const int lr = p.lr;
    for (int i = threadIdx.x; i < p.T * lr; i += blockDim.x) slo[i] = p.lo[i / lr][i % lr];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int d = blk * (UP_THREADS / 32) + warp;
    if (d >= p.n) return;
    const int nch = lr / 4;   // chunks of 4 per row
    float part[MAX_HC][MT];
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c)
#pragma unroll
        for (int t = 0; t < MT; ++t) part[c][t] = 0.0f;
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c) {
        if (c < p.hc) {
            const size_t row = (size_t) c * p.n + d;
            const uint32_t* qr = reinterpret_cast<const uint32_t*>(p.qu + row * lr);
            const uint16_t* sr = p.su + row * p.su_row;
#pragma unroll
            for (int j = 0; j < MAX_LR / 128; ++j) {
                const int ch = lane + 32 * j;
                if (ch < nch) {
                    const uint32_t w = qr[ch];
                    const float sc = f16f(sr[ch / (G8 / 4)]);
                    const float q0 = s8(w, 0), q1 = s8(w, 1), q2 = s8(w, 2), q3 = s8(w, 3);
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        if (t < p.T) {
                            const float4 l = *reinterpret_cast<const float4*>(slo + t * lr + 4 * ch);
                            float v = q0 * l.x;
                            v = fmaf(q1, l.y, v);
                            v = fmaf(q2, l.z, v);
                            v = fmaf(q3, l.w, v);
                            part[c][t] = fmaf(sc, v, part[c][t]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c)
#pragma unroll
        for (int t = 0; t < MT; ++t)
            if (c < p.hc && t < p.T)
                for (int o = 16; o > 0; o >>= 1) part[c][t] += __shfl_xor_sync(0xffffffffu, part[c][t], o);
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < p.T && lane == t) {
            const float* src = src_of(p, t);
            float m = 0.0f;
#pragma unroll
            for (int c = 0; c < MAX_HC; ++c) {
                if (c < p.hc) {
                    const size_t i = (size_t) c * p.n + d;
                    const float xn = src[i] * p.w_norm[i] * p.rs[t][c];
                    m = fmaf(xn, 1.0f / (1.0f + expf(-part[c][t])), m);
                }
            }
            p.mixed[t][d] = m / (float) p.hc;
        }
    }
}
__global__ void __launch_bounds__(UP_THREADS) hc8_up_kernel(Hc8Gr p) { hc8_up(p, blockIdx.x); }

// ---- The split read (default; BASALT_HC8_SPLIT=0 keeps the three kernels above).  The kernels above read every
// token's whole row in each of the down kernel's 130 blocks; here a block stages only its slice of the rows.  A token's
// values come from the same operations whatever n_tok (and whatever tile), so a window's rows stay bitwise the
// one-token window's.
//
//   down: block (slice s, row block b) takes SW columns of RB rows.  Lane j of a warp takes the group of 32 columns
//         s * SW + 32 j for DS_RPW rows; the lanes meet in a butterfly and the slice's sum goes to the issuing
//         stream's partials.  The last block of a row block to arrive (a counter) adds the slices in order and
//         writes lo and inject.
//   up:   (lr 256, hc 4) a warp per output column d; lane l takes stream l / 8, group l % 8 of the column's row.
constexpr int SW = 1024;                        // columns per slice: 32 lanes x one group
constexpr int RB = 24;                          // rows per down block
constexpr int DS_THREADS = 256;
constexpr int DS_RPW = RB / (DS_THREADS / 32);  // rows per warp
constexpr int kMaxSlices = 10;                  // hc * n_embd up to 10240
constexpr int kMaxRows = 324;                   // lr + inject rows
constexpr int kMinRB = 8;                       // the smallest row block of the down-norm kernels (--exp hc8_rb)
constexpr int kMaxRB = (kMaxRows + kMinRB - 1) / kMinRB;
constexpr int kPool = 32;                       // one slot per issuing stream
__device__ float g_hc8_part[kPool][kMaxSlices * kMaxRows * MT];
__device__ unsigned g_hc8_cnt[kPool][kMaxRB];

__global__ void __launch_bounds__(DS_THREADS) hc8_down_split_kernel(Hc8Gr p, int pool) {
    __shared__ float xs[MT][G8][33];   // [token][value in group][lane]: conflict-free stores and loads
    __shared__ bool last;
    const int s = blockIdx.x, rb = blockIdx.y, S = (int) gridDim.x;
    const int nrows = p.lr + p.ninj, cb = s * SW, D = p.n * p.hc;
    float* part = g_hc8_part[pool];
    for (int e = threadIdx.x; e < p.T * (SW / 4); e += blockDim.x) {
        const int t = e / (SW / 4), k4 = e - t * (SW / 4);
        const float4 v = reinterpret_cast<const float4*>(src_of(p, t) + cb)[k4];
        const int col = 4 * k4, ln = col >> 5, i = col & 31;
        xs[t][i][ln] = v.x; xs[t][i + 1][ln] = v.y; xs[t][i + 2][ln] = v.z; xs[t][i + 3][ln] = v.w;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col0 = cb + lane * G8, c = col0 / p.n, g = col0 / G8;
    float wq[DS_RPW][G8], sc[DS_RPW];
    int krow[DS_RPW];
    {
        float wn[G8];
        const float4* w4 = reinterpret_cast<const float4*>(p.w_norm + col0);
#pragma unroll
        for (int j = 0; j < G8 / 4; ++j) {
            const float4 v = w4[j];
            wn[4 * j] = v.x; wn[4 * j + 1] = v.y; wn[4 * j + 2] = v.z; wn[4 * j + 3] = v.w;
        }
#pragma unroll
        for (int r = 0; r < DS_RPW; ++r) {
            krow[r] = rb * RB + warp * DS_RPW + r;
            const int k = min(krow[r], nrows - 1);
            const int8_t* q = k < p.lr ? p.qd + (size_t) k * D : p.qi + (size_t) (k - p.lr) * D;
            const uint16_t* sr = k < p.lr ? p.sd + (size_t) k * p.sd_row : p.si + (size_t) (k - p.lr) * p.si_row;
            const uint4 a = reinterpret_cast<const uint4*>(q + col0)[0];
            const uint4 b = reinterpret_cast<const uint4*>(q + col0)[1];
            const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < G8; ++i) wq[r][i] = s8(w[i >> 2], i & 3) * wn[i];
            sc[r] = f16f(sr[g]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < p.T) {
            float d[DS_RPW];
#pragma unroll
            for (int r = 0; r < DS_RPW; ++r) d[r] = 0.0f;
#pragma unroll
            for (int i = 0; i < G8; ++i) {
                const float x = xs[t][i][lane];
#pragma unroll
                for (int r = 0; r < DS_RPW; ++r) d[r] = fmaf(wq[r][i], x, d[r]);
            }
            const float rs = p.rs[t][c];
#pragma unroll
            for (int r = 0; r < DS_RPW; ++r) {
                float v = sc[r] * rs * d[r];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0 && krow[r] < nrows) part[((size_t) s * nrows + krow[r]) * MT + t] = v;
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&g_hc8_cnt[pool][rb], 1u) == (unsigned) S - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int e = threadIdx.x; e < RB * p.T; e += blockDim.x) {
        const int r = e / p.T, t = e - r * p.T, k = rb * RB + r;
        if (k >= nrows) continue;
        float v = 0.0f;
        for (int s2 = 0; s2 < S; ++s2) v += __ldcg(part + ((size_t) s2 * nrows + k) * MT + t);
        if (k < p.lr) {
            const float x = v / (float) p.hc;
            p.lo[t][k] = x / (1.0f + expf(-x));
        } else {
            p.inj_out[t][k - p.lr] = v;
        }
    }
    if (threadIdx.x == 0) g_hc8_cnt[pool][rb] = 0u;
}

// The split read's down kernel with the norm folded in (a slice inside one stream: n_embd % SW == 0).  Every block
// forms R' for its slice on the fly (block row 0 also writes R_out) and its slice's sum of squares; a slice's partial
// row sums leave rs out, and the row block's last block applies each stream's rs as it adds the slices (block row 0
// also writes rs).  The same arithmetic for every block of a slice, so the row blocks agree on rs.
__device__ float g_hc8_ss[kPool][kMaxRB][kMaxSlices][MT];

struct DownSmem {
    float xs[MT][G8][33];
    float red[DS_THREADS / 32][MT];
    float rs_sm[MT][MAX_HC];
};

// block (slice s, row block rb) of the down projection: the slice's partial row sums and its sums of squares
template <int RBT>
__device__ __forceinline__ void down_norm_tile(const Hc8Gr& p, int pool, int s, int rb, DownSmem& sm) {
    float (&xs)[MT][G8][33] = sm.xs;
    float (&red)[DS_THREADS / 32][MT] = sm.red;
    const int nrows = p.lr + p.ninj, cb = s * SW, D = p.n * p.hc, cs = cb / p.n;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col0 = cb + lane * G8, g = col0 / G8;
    float* part = g_hc8_part[pool];
    constexpr int RPW = RBT / (DS_THREADS / 32);   // rows per warp
    // the weights first: their loads overlap the rows' staging
    float wq[RPW][G8], sc[RPW];
    int krow[RPW];
    {
        float wn[G8];
        const float4* w4 = reinterpret_cast<const float4*>(p.w_norm + col0);
#pragma unroll
        for (int j = 0; j < G8 / 4; ++j) {
            const float4 v = w4[j];
            wn[4 * j] = v.x; wn[4 * j + 1] = v.y; wn[4 * j + 2] = v.z; wn[4 * j + 3] = v.w;
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            krow[r] = rb * RBT + warp * RPW + r;
            const int k = min(krow[r], nrows - 1);
            const int8_t* q = k < p.lr ? p.qd + (size_t) k * D : p.qi + (size_t) (k - p.lr) * D;
            const uint16_t* sr = k < p.lr ? p.sd + (size_t) k * p.sd_row : p.si + (size_t) (k - p.lr) * p.si_row;
            const uint4 a = reinterpret_cast<const uint4*>(q + col0)[0];
            const uint4 b = reinterpret_cast<const uint4*>(q + col0)[1];
            const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < G8; ++i) wq[r][i] = s8(w[i >> 2], i & 3) * wn[i];
            sc[r] = f16f(sr[g]);
        }
    }
    // R' = R + bo * 2 sigmoid(inj_prev / hc) for the slice, staged; its squares summed per token
    // thread k4 takes the slice's float4 k4 of every token (DS_THREADS == SW / 4)
    static_assert(DS_THREADS == SW / 4, "one float4 of the slice a thread");
    const int k4 = threadIdx.x;
    float sq[MT];
    {   // every token's loads before any of them is used (a block a wave: the registers are there)
        float4 rv[MT], bv[MT];
        float iv[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < p.T) {
                rv[t] = reinterpret_cast<const float4*>(p.R[t] + cb)[k4];
                if (p.apply) {
                    bv[t] = reinterpret_cast<const float4*>(p.bo[t] + (cb - cs * p.n))[k4];   // bo: one row for every stream
                    iv[t] = p.inj_prev[t][cs];
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            sq[t] = 0.0f;
            if (t < p.T) {
                float4 v = rv[t];
                if (p.apply) {
                    const float w = 2.0f / (1.0f + expf(-iv[t] / (float) p.hc));
                    v.x = fmaf(bv[t].x, w, v.x); v.y = fmaf(bv[t].y, w, v.y);
                    v.z = fmaf(bv[t].z, w, v.z); v.w = fmaf(bv[t].w, w, v.w);
                }
                sq[t] = fmaf(v.x, v.x, sq[t]); sq[t] = fmaf(v.y, v.y, sq[t]);
                sq[t] = fmaf(v.z, v.z, sq[t]); sq[t] = fmaf(v.w, v.w, sq[t]);
                const int col = 4 * k4, ln = col >> 5, i = col & 31;
                xs[t][i][ln] = v.x; xs[t][i + 1][ln] = v.y; xs[t][i + 2][ln] = v.z; xs[t][i + 3][ln] = v.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < p.T) {
            for (int o = 16; o > 0; o >>= 1) sq[t] += __shfl_xor_sync(0xffffffffu, sq[t], o);
            if (lane == 0) red[warp][t] = sq[t];
        }
    }
    __syncthreads();
    if (threadIdx.x < p.T) {
        float v = 0.0f;
        for (int w = 0; w < DS_THREADS / 32; ++w) v += red[w][threadIdx.x];
        g_hc8_ss[pool][rb][s][threadIdx.x] = v;
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < p.T) {
            float d[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) d[r] = 0.0f;
#pragma unroll
            for (int i = 0; i < G8; ++i) {
                const float x = xs[t][i][lane];
#pragma unroll
                for (int r = 0; r < RPW; ++r) d[r] = fmaf(wq[r][i], x, d[r]);
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                float v = sc[r] * d[r];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0 && krow[r] < nrows) part[((size_t) s * nrows + krow[r]) * MT + t] = v;
            }
        }
    }
}

// row block rb's rows once every slice's partials are in: each stream's rs applied as the slices add up, in order
template <int RBT>
__device__ __forceinline__ void down_norm_finish(const Hc8Gr& p, int pool, int rb, int S, DownSmem& sm) {
    float (&rs_sm)[MT][MAX_HC] = sm.rs_sm;
    const int nrows = p.lr + p.ninj;
    const float* part = g_hc8_part[pool];
    const int spc = p.n / SW;   // slices per stream
    if (threadIdx.x < p.T * p.hc) {
        const int t = threadIdx.x / p.hc, c = threadIdx.x - t * p.hc;
        float ss = 0.0f;
        for (int k = 0; k < spc; ++k) ss += __ldcg(&g_hc8_ss[pool][rb][c * spc + k][t]);
        const float rs = rsqrtf(ss / (float) p.n + p.eps);
        rs_sm[t][c] = rs;
        if (rb == 0) p.rs[t][c] = rs;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < RBT * p.T; e += blockDim.x) {
        const int r = e / p.T, t = e - r * p.T, k = rb * RBT + r;
        if (k >= nrows) continue;
        float v = 0.0f;
        for (int s2 = 0; s2 < S; ++s2) v = fmaf(rs_sm[t][s2 / spc], __ldcg(part + ((size_t) s2 * nrows + k) * MT + t), v);
        if (k < p.lr) {
            const float x = v / (float) p.hc;
            p.lo[t][k] = x / (1.0f + expf(-x));
        } else {
            p.inj_out[t][k - p.lr] = v;
        }
    }
}

template <int RBT>
__global__ void __launch_bounds__(DS_THREADS) hc8_down_norm_kernel(Hc8Gr p, int pool) {
    __shared__ DownSmem sm;
    __shared__ bool last;
    const int rb = blockIdx.y, S = (int) gridDim.x;
    down_norm_tile<RBT>(p, pool, blockIdx.x, rb, sm);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&g_hc8_cnt[pool][rb], 1u) == (unsigned) S - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    down_norm_finish<RBT>(p, pool, rb, S, sm);
    if (threadIdx.x == 0) g_hc8_cnt[pool][rb] = 0u;
}

constexpr int UP2_THREADS = 256;
constexpr int UP2_LR = 256;
// the window's lo rows into shared memory: [token][value in group][group]; thread v takes lo[t][v] of every token
__device__ __forceinline__ void up2_stage(const Hc8Gr& p, float (&slo)[MT][G8][9]) {
    static_assert(UP2_THREADS == UP2_LR, "one lo value a thread");
    const int v = threadIdx.x;
    float lv[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t)
        if (t < p.T) lv[t] = p.lo[t][v];
#pragma unroll
    for (int t = 0; t < MT; ++t)
        if (t < p.T) slo[t][v & 31][v >> 5] = lv[t];
}

// output columns blk * 8 + warp (a warp each) of the up projection, the lo rows staged; `staged` false: stage them
// here between the weights' loads and the dot (the plain kernel), true: already in shared memory
template <bool STAGED>
__device__ __forceinline__ void up2_cols(const Hc8Gr& p, int blk, float (&slo)[MT][G8][9]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int d = min(blk * (UP2_THREADS / 32) + warp, p.n - 1);   // (a spare warp stages, then leaves)
    const int c = lane >> 3, j = lane & 7;
    const size_t row = (size_t) c * p.n + d;
    const int8_t* q = p.qu + row * UP2_LR + j * G8;
    const uint4 a = reinterpret_cast<const uint4*>(q)[0];
    const uint4 b = reinterpret_cast<const uint4*>(q)[1];
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    const float sc = f16f(p.su[row * p.su_row + j]);
    float xn[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) xn[t] = 0.0f;
    const bool real = blk * (UP2_THREADS / 32) + warp < p.n;
    if (j == 0 && real) {
        const float hcf = (float) p.hc;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < p.T) {
                float v;
                if (p.up_apply) {   // R' formed here as the down kernel formed it; this thread alone reads and writes it
                    const float wgt = 2.0f / (1.0f + expf(-p.inj_prev[t][c] / hcf));
                    v = fmaf(p.bo[t][d], wgt, p.R[t][row]);
                    p.R_out[t][row] = v;
                } else {
                    v = src_of(p, t)[row];
                }
                xn[t] = v * p.w_norm[row] * p.rs[t][c];
            }
        }
    }
    if constexpr (!STAGED) {
        up2_stage(p, slo);
        __syncthreads();
    }
    if (!real) return;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < p.T) {
            float part = 0.0f;
#pragma unroll
            for (int ch = 0; ch < G8 / 4; ++ch) {
                float v = s8(w[ch], 0) * slo[t][4 * ch][j];
                v = fmaf(s8(w[ch], 1), slo[t][4 * ch + 1][j], v);
                v = fmaf(s8(w[ch], 2), slo[t][4 * ch + 2][j], v);
                v = fmaf(s8(w[ch], 3), slo[t][4 * ch + 3][j], v);
                part = fmaf(sc, v, part);
            }
            part += __shfl_xor_sync(0xffffffffu, part, 1);
            part += __shfl_xor_sync(0xffffffffu, part, 2);
            part += __shfl_xor_sync(0xffffffffu, part, 4);
            float m = j == 0 ? xn[t] * (1.0f / (1.0f + expf(-part))) : 0.0f;
            m += __shfl_xor_sync(0xffffffffu, m, 8);
            m += __shfl_xor_sync(0xffffffffu, m, 16);
            if (lane == 0) p.mixed[t][d] = m / (float) p.hc;
        }
    }
}

__global__ void __launch_bounds__(UP2_THREADS) hc8_up2_kernel(Hc8Gr p) {
    __shared__ float slo[MT][G8][9];
    up2_cols<false>(p, blockIdx.x, slo);
}

// ---- The down-norm read and the up projection in one launch (--exp hc8_fused=1, cooperative; 2: a plain launch).
// The two kernels above cost a kernel boundary each read: the up kernel starts only once the down
// kernel's last block has left, then issues its weight loads.  Here the down blocks go on to the up columns after a
// grid barrier, and each warp's first up column is loaded before the down tile, so its latency hides behind it.  A
// column's arithmetic is up2_cols' (same operations, same order), and the down part is hc8_down_norm_kernel's, so the
// values are bitwise those of the two kernels.  The barrier needs every block resident: hc8_fused_fits checks the
// grid against the occupancy, and the cooperative launch guarantees it.
__device__ unsigned g_hc8_arr[kPool];   // arrivals at the barrier (the last one resets it)
__device__ unsigned g_hc8_gen[kPool];   // the barrier's generation (the last arrival advances it)

// every block of the grid, past every block's writes: the last arrival resets the count and advances the generation
__device__ __forceinline__ void hc8_grid_barrier(int pool, unsigned nblk) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* gen = &g_hc8_gen[pool];
        const unsigned g0 = *gen;          // cannot move before this block arrives
        __threadfence();                   // this block's writes before its arrival
        if (atomicAdd(&g_hc8_arr[pool], 1u) == nblk - 1u) {
            g_hc8_arr[pool] = 0u;
            __threadfence();
            atomicAdd(&g_hc8_gen[pool], 1u);
        } else {
            while (*gen == g0) __nanosleep(20);
        }
        __threadfence();                   // the other blocks' writes after the barrier
    }
    __syncthreads();
}

// up column d of the window, its weight words (a, b) and scale already loaded; the lo rows staged in slo.  up2_cols'
// operations in up2_cols' order: R' (when up_apply), xn, the dot, sigmoid, the stream mean.
__device__ __forceinline__ void up2_col(const Hc8Gr& p, int d, const uint4& a, const uint4& b, float sc,
                                        const float (&slo)[MT][G8][9]) {
    const int lane = threadIdx.x & 31, c = lane >> 3, j = lane & 7;
    const size_t row = (size_t) c * p.n + d;
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float xn[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) xn[t] = 0.0f;
    if (j == 0) {
        const float hcf = (float) p.hc;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < p.T) {
                float v;
                if (p.up_apply) {
                    const float wgt = 2.0f / (1.0f + expf(-p.inj_prev[t][c] / hcf));
                    v = fmaf(p.bo[t][d], wgt, p.R[t][row]);
                    p.R_out[t][row] = v;
                } else {
                    v = src_of(p, t)[row];
                }
                xn[t] = v * p.w_norm[row] * __ldcg(&p.rs[t][c]);   // rs: another block's write
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < p.T) {
            float part = 0.0f;
#pragma unroll
            for (int ch = 0; ch < G8 / 4; ++ch) {
                float v = s8(w[ch], 0) * slo[t][4 * ch][j];
                v = fmaf(s8(w[ch], 1), slo[t][4 * ch + 1][j], v);
                v = fmaf(s8(w[ch], 2), slo[t][4 * ch + 2][j], v);
                v = fmaf(s8(w[ch], 3), slo[t][4 * ch + 3][j], v);
                part = fmaf(sc, v, part);
            }
            part += __shfl_xor_sync(0xffffffffu, part, 1);
            part += __shfl_xor_sync(0xffffffffu, part, 2);
            part += __shfl_xor_sync(0xffffffffu, part, 4);
            float m = j == 0 ? xn[t] * (1.0f / (1.0f + expf(-part))) : 0.0f;
            m += __shfl_xor_sync(0xffffffffu, m, 8);
            m += __shfl_xor_sync(0xffffffffu, m, 16);
            if (lane == 0) p.mixed[t][d] = m / (float) p.hc;
        }
    }
}

// the weight words and scale of up column d for this lane
__device__ __forceinline__ void up2_col_load(const Hc8Gr& p, int d, uint4& a, uint4& b, float& sc) {
    const int lane = threadIdx.x & 31, c = lane >> 3, j = lane & 7;
    const size_t row = (size_t) c * p.n + d;
    const int8_t* q = p.qu + row * UP2_LR + j * G8;
    a = reinterpret_cast<const uint4*>(q)[0];
    b = reinterpret_cast<const uint4*>(q)[1];
    sc = f16f(p.su[row * p.su_row + j]);
}

template <int RBT>
__global__ void __launch_bounds__(DS_THREADS) hc8_fused_kernel(Hc8Gr p, int pool) {
    static_assert(DS_THREADS == UP2_THREADS, "the up phase stages one lo value a thread");
    __shared__ DownSmem sm;
    __shared__ float slo[MT][G8][9];
    __shared__ bool last;
    const int rb = blockIdx.y, S = (int) gridDim.x;
    const unsigned nblk = gridDim.x * gridDim.y;
    const int warp = threadIdx.x >> 5;
    const int W = (int) nblk * (DS_THREADS / 32);                                  // warps in the grid
    const int d0 = (int) (blockIdx.y * gridDim.x + blockIdx.x) * (DS_THREADS / 32) + warp;   // first up column
    uint4 ua = {}, ub = {};
    float usc = 0.0f;
    if (d0 < p.n) up2_col_load(p, d0, ua, ub, usc);   // in flight through the down tile
    // ---- the down read: hc8_down_norm_kernel's body
    down_norm_tile<RBT>(p, pool, blockIdx.x, rb, sm);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&g_hc8_cnt[pool][rb], 1u) == (unsigned) S - 1;
    __syncthreads();
    if (last) {
        __threadfence();
        down_norm_finish<RBT>(p, pool, rb, S, sm);
        if (threadIdx.x == 0) g_hc8_cnt[pool][rb] = 0u;
    }
    // ---- every row block's lo, inject and rs are written
    hc8_grid_barrier(pool, nblk);
    {   // up2_stage, through L2 (the rows are other blocks' writes)
        const int v = threadIdx.x;
#pragma unroll
        for (int t = 0; t < MT; ++t)
            if (t < p.T) slo[t][v & 31][v >> 5] = __ldcg(&p.lo[t][v]);
    }
    __syncthreads();
    for (int d = d0; d < p.n; d += W) {
        if (d != d0) up2_col_load(p, d, ua, ub, usc);
        up2_col(p, d, ua, ub, usc, slo);
    }
}


// The issuing stream's slot of the split read's partials and counters (-1: every slot taken, the three kernels run).
// Reads on one stream run in turn, so they share a slot.
int split_slot(void* stream) {
    static std::mutex mu;
    static std::unordered_map<void*, int> slots;
    std::lock_guard<std::mutex> lk(mu);
    const auto it = slots.find(stream);
    if (it != slots.end()) return it->second;
    if ((int) slots.size() >= kPool) return -1;
    const int k = (int) slots.size();
    slots.emplace(stream, k);
    return k;
}

// The down-norm split read's row block (--exp hc8_rb=8, 16 or 24; default 24) and whether its two kernels run
// as one (--exp hc8_fused: 0 no, the default; 1 a cooperative launch; 2 a plain one).  A row's arithmetic does not
// depend on the row block, so every setting gives the same bits.
struct Hc8Split { int rb = 24; int fused = 0; };
const Hc8Split& hc8_split_cfg() {
    static const Hc8Split cfg = [] {
        Hc8Split c;
        const int rb = (int) basalt::core::exp_flag("hc8_rb", 24);
        if (rb == 8 || rb == 16 || rb == 24) c.rb = rb;
        else basalt::log::warn("basalt hc8", "--exp hc8_rb=%d: not 8, 16 or 24; 24 is used", rb);
        const int fused = (int) basalt::core::exp_flag("hc8_fused", 0);
        c.fused = fused == 1 || fused == 2 ? fused : 0;
        if (c.rb != 24 || c.fused != 0)
            basalt::log::info("basalt hc8", "split read: %d-row blocks, %s", c.rb,
                              c.fused == 1 ? "down and up in one cooperative launch" : c.fused == 2 ? "down and up in one launch" : "two kernels");
        return c;
    }();
    return cfg;
}

// whether a fused grid of `blocks` is resident at once on this device (the occupancy, once per row block)
template <int RBT>
bool hc8_fused_fits(int blocks) {
    static int cap = -1;
    if (cap < 0) {
        int dev = 0, sms = 0, per_sm = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, hc8_fused_kernel<RBT>, DS_THREADS, 0) != cudaSuccess) per_sm = 0;
        cap = per_sm * sms;
        if (blocks > cap)
            basalt::log::warn("basalt hc8", "the fused read's %d blocks are not resident at once (%d): two kernels run", blocks, cap);
    }
    return blocks <= cap;
}

// the down-norm read (R' formed on the fly) and the up projection, as two kernels or one
template <int RBT>
void hc8_split_read(const Hc8Gr& p, int pool, int D, int nrows, int fused, cudaStream_t st) {
    const dim3 grid((unsigned) (D / SW), (unsigned) ((nrows + RBT - 1) / RBT));
    if (fused != 0 && hc8_fused_fits<RBT>((int) (grid.x * grid.y))) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(DS_THREADS);
        cfg.stream = st;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeCooperative;
        at[0].val.cooperative = 1;
        cfg.attrs = fused == 1 ? at : nullptr;
        cfg.numAttrs = fused == 1 ? 1 : 0;
        (void) cudaLaunchKernelEx(&cfg, hc8_fused_kernel<RBT>, p, pool);   // its error: the caller's cudaGetLastError
        return;
    }
    hc8_down_norm_kernel<RBT><<<grid, DS_THREADS, 0, st>>>(p, pool);
    hc8_up2_kernel<<<(unsigned) ((p.n + UP2_THREADS / 32 - 1) / (UP2_THREADS / 32)), UP2_THREADS, 0, st>>>(p);
}

}  // namespace

bool hc8_gr_read_multi(const FusedGrArgs* a, int n_tok, int64_t n_embd, int64_t hc, void* stream) {
    if (!hc8_enabled() || n_tok < 1 || a == nullptr) return false;
    // fused_gr_read_multi hands this read windows up to kHc8MaxT tokens ("its own tiles"), while one launch holds MT:
    // a wider window runs in MT-token tiles. A token's values do not depend on its tile, and every tile reads the
    // same matrices, so the first tile decides for all of them. (Several slots at once made 12-row windows, which
    // stopped the engine with "unsupported geometry".)
    if (n_tok > MT) {
        for (int t0 = 0; t0 < n_tok; t0 += MT) {
            if (hc8_gr_read_multi(a + t0, n_tok - t0 < MT ? n_tok - t0 : MT, n_embd, hc, stream)) continue;
            if (t0 == 0) return false;
            basalt::log::error("basalt", "hc8_gr_read: tile at token %d refused after the first was taken", t0);
            std::exit(1);
        }
        return true;
    }
    Hc8View vd, vu, vi;
    if (!hc8_view(a[0].w_down, vd)) return false;
    const bool inj = a[0].w_inject != nullptr;
    const int64_t D = n_embd * hc;
    const bool have = hc8_view(a[0].w_up, vu) && (!inj || hc8_view(a[0].w_inject, vi));
    if (!have) {
        if (vd.owned || vu.owned) {
            basalt::log::error("basalt", "hc8_gr_read: a read's matrices are not all 8-bit copies");
            std::exit(1);
        }
        return false;
    }
    if (n_tok > MT || hc < 1 || hc > MAX_HC || vd.cols != D || vu.rows != D || vu.cols != vd.rows || vd.rows > MAX_LR ||
        (inj && (vi.rows != hc || vi.cols != D)) || n_embd % G8 != 0) {
        basalt::log::error("basalt", "hc8_gr_read: unsupported geometry (%d tokens, n_embd %lld, hc %lld, lr %d)", n_tok,
                     (long long) n_embd, (long long) hc, vd.rows);
        std::exit(1);
    }
    Hc8Gr p{};
    for (int t = 0; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !x.lo || !x.rs || !x.mixed || (inj && !x.inject_out) || x.apply != a[0].apply ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm) {
            basalt::log::error("basalt", "hc8_gr_read: invalid arguments for token %d", t);
            std::exit(1);
        }
        p.R[t] = x.R; p.R_out[t] = x.R_out; p.bo[t] = x.bo_prev; p.inj_prev[t] = x.inj_prev;
        p.lo[t] = x.lo; p.rs[t] = x.rs; p.inj_out[t] = x.inject_out; p.mixed[t] = x.mixed;
    }
    p.w_norm = a[0].w_norm;
    p.qd = vd.q; p.sd = vd.s; p.sd_row = vd.srow;
    p.qu = vu.q; p.su = vu.s; p.su_row = vu.srow;
    if (inj) { p.qi = vi.q; p.si = vi.s; p.si_row = vi.srow; }
    p.T = n_tok; p.n = (int) n_embd; p.hc = (int) hc; p.lr = vd.rows; p.ninj = inj ? (int) hc : 0;
    p.apply = a[0].apply; p.eps = a[0].eps;
    cudaStream_t st = (cudaStream_t) stream;
    const int nrows = p.lr + p.ninj;
    // the split read on its slot pool, with the norm folded into it where the shape allows
    const int pool = D % SW == 0 && D / SW <= kMaxSlices && nrows <= kMaxRows ? split_slot(stream) : -1;
    const dim3 dgrid((unsigned) (D / SW), (unsigned) ((nrows + RB - 1) / RB));
    const bool up2 = pool >= 0 && p.lr == UP2_LR && p.hc == 4;
    if (up2 && n_embd % SW == 0) {   // the norm folded into the down read
        p.up_apply = p.apply;
        const Hc8Split& cfg = hc8_split_cfg();
        if (cfg.rb == 8) hc8_split_read<8>(p, pool, (int) D, nrows, cfg.fused, st);
        else if (cfg.rb == 16) hc8_split_read<16>(p, pool, (int) D, nrows, cfg.fused, st);
        else hc8_split_read<24>(p, pool, (int) D, nrows, cfg.fused, st);
    } else {
        hc8_norm_kernel<<<dim3((unsigned) hc, (unsigned) n_tok), 256, 0, st>>>(p);
        if (pool >= 0)
            hc8_down_split_kernel<<<dgrid, DS_THREADS, 0, st>>>(p, pool);
        else
            hc8_down_kernel<<<(unsigned) ((nrows + DOWN_ROWS - 1) / DOWN_ROWS), DOWN_THREADS, 0, st>>>(p);
        if (up2)
            hc8_up2_kernel<<<(unsigned) ((n_embd + UP2_THREADS / 32 - 1) / (UP2_THREADS / 32)), UP2_THREADS, 0, st>>>(p);
        else
            hc8_up_kernel<<<(unsigned) ((n_embd + UP_THREADS / 32 - 1) / (UP_THREADS / 32)), UP_THREADS, 0, st>>>(p);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc8_gr_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace basalt::kernels
