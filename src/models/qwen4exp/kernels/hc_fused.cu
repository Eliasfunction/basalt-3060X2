// src/models/qwen4exp/kernels/hc_fused.cu - see include/basalt/models/qwen4exp/kernels/hc_fused.hpp.
//
// Built WITHOUT fast math, like fused_gr.cu, so the hc arithmetic below is fused_gr.cu's expressions compiled the
// same way.  The router part reproduces kernels built WITH fast math (the MMVF GEMV and the native top-10): those
// operations are spelled out as the flush-to-zero PTX instructions that build emits.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

// the widths: Flash-Next's, or another shape's where a translation unit defines them before including this file
// (hc_fused_a3b.cu); the router part stays Flash-Next's (512 experts, top-10) and runs for that shape only
#ifndef HC_FUSED_N
#define HC_FUSED_N 2560
#define HC_FUSED_LR 320
#endif
constexpr int N = HC_FUSED_N;        // n_embd
constexpr int HC = 4;                // streams
constexpr int D = N * HC;            // 10240 at Flash-Next's width
constexpr int LR = HC_FUSED_LR;      // hc_lr
constexpr int NE = 512;              // experts
constexpr int KT = 10;               // routed per token
constexpr int MAXT = 8;              // tokens of one read (a tile)
constexpr int kHcMaxWindow = 64;     // tokens of a window the read tiles
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int NRT = 81;              // router items: the experts split over this many CTAs
constexpr int SMEM = 98 * 1024;      // dynamic shared memory per CTA
constexpr int RT_MAX_ROWS = (NE + NRT - 1) / NRT;   // router rows per router item
static_assert(NE / NRT < RT_MAX_ROWS, "router item 0 has a spare row");

// down items over half-streams (no norm tasks)
constexpr int CN_HS = 2 * HC;                  // half-streams
constexpr int CN_W = N / 2;                    // elements per half-stream
constexpr int CN_RG = 32;                      // w_down rows per item
constexpr int CN_G = LR / CN_RG;               // row groups
constexpr int CN_ND = CN_G * CN_HS + CN_HS;    // items: w_down's, then w_inject's (one per half-stream)
constexpr int CN_ROWS = LR + HC;               // dot products per (token, half-stream): w_down's rows, then w_inject's
constexpr int CN_SB = CN_W / 32 * 2;           // scale bytes per row and half-stream
constexpr int CN_WB = CN_RG * CN_W;            // weight bytes in shared memory
constexpr int CN_SWB = 4 * CN_SB;              // scale bytes per warp's four rows
constexpr int CN_SWT = 384;                    // tensor copies: a warp's scales on their own 128-byte aligned run
constexpr int CN_XOFF = CN_WB + WARPS * CN_SWT; // x after the weights and scales
constexpr int CN_MIN_NU = N / 32;              // up slices of 32 columns at most
constexpr int CN_PART = MAXT * CN_HS * CN_ROWS;   // floats of the dot products
constexpr int CN_SSN = MAXT * CN_HS;              // floats of the sums of squares
static_assert(LR % CN_RG == 0 && CN_W % 256 == 0 && CN_XOFF % 16 == 0 && CN_SWT >= CN_SWB && CN_SWT % 128 == 0 &&
              CN_WB % 128 == 0 && (4 * CN_W) % 128 == 0, "cn geometry");
static_assert(CN_XOFF + MAXT * CN_W * 4 <= SMEM, "cn item fits");
static_assert(32 * (4 * LR + 16) + 128 + 4 * 32 * 16 * 2 + (MAXT * (LR + 8) + 3 * MAXT * 4 * 32) * 4 + 10240 + 3 * (2 * 512 + 20) * 4 <= SMEM,
              "an 8-bit mma up slice of 32 columns with its B fragments and the top-10's dry run");

// One q8_1 block (iq_kernels.cu's block_q8_1) and its q8_1_store: lane i holds value i of block ib.
struct HcQ81 {
    half2 ds;
    int8_t qs[32];
};
__device__ __forceinline__ void hc_q8_1_store(float xi, HcQ81* __restrict__ y, int ib, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    y[ib].qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}

// native_quantize_q8_1's arithmetic (its file is built with --use_fast_math: approximate flush-to-zero divisions)
__device__ __forceinline__ float div_approx_ftz(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ void hc_q8_1_store_native(float xi, HcQ81* __restrict__ y, int ib, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(div_approx_ftz(amax, 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float v = roundf(div_approx_ftz(xi, d));
        q = (int8_t) (v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v);
    }
    y[ib].qs[lane] = q;
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}

// A read without a router that writes xq, up slices of whole q8_1 blocks: the epilogue's warps write them (each warp
// stores 32 consecutive values of one token: T * nc is a multiple of 32 and THREADS of 32)
__device__ __forceinline__ bool up_q8_inline(const HcFusedArgs& a, int c0, int nc) {
    return a.xq != nullptr && a.w_router == nullptr && nc == 32 && c0 % 32 == 0;
}

// A read without a router that writes xq: per q8_1 block of a token row, the columns of the up slices done so far
// (the slice that completes a block quantizes it for every token and zeroes its count)
// consecutive reads (and the tiles of one wide window, which run side by side) take different counter sets: a read's
// CTAs claim work before the previous kernel is done
constexpr int NSLOT = kHcMaxWindow / MAXT;
__device__ unsigned g_hc_q8cnt[NSLOT][N / 32];

// The up slice's mixed columns are written: count them per q8_1 block, and the slice that completes a block writes its
// q8_1 rows (on the stored values: the same bits as native_quantize_q8_1).
template <int T>
__device__ void hc_up_q8(const HcFusedArgs& a, int c0, int nc, int tid, unsigned* __restrict__ cnt) {
    __shared__ int s_done[4];
    const int j0 = c0 / 32, nj = (c0 + nc - 1) / 32 - j0 + 1;   // nc <= 32 * 3 + 1
    __threadfence();
    __syncthreads();
    if (tid < nj) {
        const int j = j0 + tid, lo = max(c0, 32 * j), hi = min(c0 + nc, 32 * j + 32);
        const unsigned n = (unsigned) (hi - lo);
        const bool done = atomicAdd(&cnt[j], n) + n == 32u;
        if (done) {
            cnt[j] = 0;
            __threadfence();
        }
        s_done[tid] = done;
    }
    __syncthreads();
    for (int w = tid >> 5; w < nj * T; w += WARPS) {
        const int jj = w / T, k = w - jj * T;
        if (!s_done[jj]) continue;
        const int q = k * (N / 32) + j0 + jj;
        hc_q8_1_store_native(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), static_cast<HcQ81*>(a.xq), q, tid & 31);
    }
}

// each counter in its own 256-byte block: the CTAs polling one do not queue behind the atomics on another
struct alignas(256) HcCtr {
    unsigned v;
};
struct HcSync {
    HcCtr q, down, up, exit, epoch;
};
__device__ HcSync g_hc_sync[NSLOT];
static_assert(sizeof(g_hc_q8cnt) / sizeof(g_hc_q8cnt[0]) == NSLOT, "a q8_1 count set per counter set");

// A tensor map as a kernel argument. The descriptor type is aligned more strictly than the hardware needs on newer
// toolkits, and a by-value argument with that alignment is not representable on every host compiler, so the argument
// carries the bytes at the boundary the hardware requires and the kernel reads them as descriptors.
struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");

struct HcLaunch {
    HcFusedArgs a;
    int nb;          // CTAs (one per SM)
    int slot;        // counter set
    int nu;          // up slices (0: every CTA past the down items)
    unsigned long long* dbg;   // bench only: per-CTA phase times [nb][16]
    int early;       // 1: the next kernel let in at the start; 2: once the previous kernel is done
    int chain;       // a later tile of a wide window: no wait at the start (the first tile's wait covers the kernel
                     // before the read), the previous tile awaited at the end instead
    float* cnp;      // [MAXT][CN_HS][CN_ROWS] the down items' dot products
    float* cns;      // [MAXT][CN_HS] the half-streams' sums of squares
    float* t10_dummy;                      // [NE] fixed logits for the top-10's dry run
    float* t10_scratch;                    // [nb][2 * KT] its outputs
    unsigned long long* lg64;              // [MAXT][NE] logits tagged with the read's epoch (tag << 32 | f32 bits)
    TmaDesc tm[6];   // q_down, s_down, q_inject, s_inject by four rows; q_up, s_up
};

// cuda.h gives the descriptor its alignas only when the compiler reports a C++11 __cplusplus, which MSVC does not
// unless the build passes /Zc:__cplusplus. A descriptor off the boundary faults when the kernel reads it, so the build
// says so at compile time rather than at launch. The boundary is named here rather than taken from the header, whose
// spelling of it changed between toolkit versions; 64 is what the hardware requires, and the newer toolkits align
// the type more strictly, which satisfies it.
static_assert(alignof(CUtensorMap) >= 64, "CUtensorMap lost its alignas: the build needs /Zc:__cplusplus");
static_assert(offsetof(HcLaunch, tm) % 64 == 0, "the TMA descriptors must sit on the map boundary");

// ---------------------------------------------------------------- primitives
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
constexpr int G8 = 32;
__global__ void hc_fused_kernel(const __grid_constant__ HcLaunch) {}

#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code
using KernelFn = void (*)(HcLaunch);
constexpr KernelFn kKernels[2][MAXT] = {
    {hc_fused_kernel<1, false>, hc_fused_kernel<2, false>, hc_fused_kernel<3, false>, hc_fused_kernel<4, false>,
     hc_fused_kernel<5, false>, hc_fused_kernel<6, false>, hc_fused_kernel<7, false>, hc_fused_kernel<8, false>},
    {hc_fused_kernel<1, true>, hc_fused_kernel<2, true>, hc_fused_kernel<3, true>, hc_fused_kernel<4, true>,
     hc_fused_kernel<5, true>, hc_fused_kernel<6, true>, hc_fused_kernel<7, true>, hc_fused_kernel<8, true>}};

unsigned long long* g_dbg = nullptr;
int g_slot = 0;
#endif
}  // namespace
#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code

#ifndef HC_FUSED_READ
bool hc_fused_q8_rows_ok() { return true; }

unsigned hc_fused_pub_arrivals() { return NRT; }
#endif

namespace {

struct DevInfo {
    std::atomic<bool> checked{false};
    bool ok = false;
    int sms = 0;
    float* t10 = nullptr;                 // [NE] fixed logits for the top-10's dry run, then [sms][2 * KT] float scratch
    unsigned long long* lg = nullptr;     // [NSLOT][MAXT][NE] tagged router logits (zero: no tag)
    float* cn = nullptr;                  // [NSLOT][MAXT * CN_HS * CN_ROWS + MAXT * CN_HS]
};
constexpr size_t CN_SLOT = (size_t) CN_PART + CN_SSN;
DevInfo g_dev[16];
std::mutex g_dev_mu;

const DevInfo& dev_info() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) {
        static DevInfo none;
        return none;
    }
    DevInfo& d = g_dev[dev];
    if (!d.checked.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(g_dev_mu);
        if (!d.checked.load(std::memory_order_relaxed)) {
            int major = 0, sms = 0, optin = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
            d.sms = sms;
            d.ok = major == 12 && optin >= SMEM + 1024 &&
                   cudaMalloc((void**) &d.t10, ((size_t) NE + (size_t) sms * 2 * KT) * 4) == cudaSuccess &&
                   cudaMalloc((void**) &d.cn, (size_t) NSLOT * CN_SLOT * 4) == cudaSuccess &&
                   cudaMalloc((void**) &d.lg, (size_t) NSLOT * MAXT * NE * 8) == cudaSuccess &&
                   cudaMemset(d.lg, 0, (size_t) NSLOT * MAXT * NE * 8) == cudaSuccess;
            if (d.ok) {   // distinct logits with a few ties, so the dry run takes the usual path
                std::vector<float> f(NE);
                for (int e = 0; e < NE; ++e) f[e] = (float) (((e * 389) % NE) / 64.0 - 4.0 + (e % 97 == 0 ? 0.0 : 0.001));
                d.ok = basalt::core::device_copy(d.t10, f.data(), NE * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            }
            for (int t = 0; t < MAXT && d.ok; ++t)
                d.ok = cudaFuncSetAttribute(kKernels[0][t], cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess &&
                       cudaFuncSetAttribute(kKernels[1][t], cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess;
            cudaGetLastError();
            d.checked.store(true, std::memory_order_release);
        }
    }
    return d;
}

#ifndef HC_FUSED_READ
// 8-bit copies: q = round(w / s) in [-127, 127], s = f16(absmax / 127) per G8 consecutive values of a row; a row's
// `gpr` scales start every `srow` f16 (a multiple of 8: 16-byte aligned runs).  `err` (optional): the sums of w^2
// and of the error^2.
__global__ void hc8_quant_kernel(const uint16_t* w, int64_t groups, int gpr, int srow, int8_t* q, uint16_t* sc,
                                 double* err) {
    const int64_t gi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    double e[2] = {0.0, 0.0};
    if (gi < groups) {
        float x[G8], amax = 0.0f;
        for (int i = 0; i < G8; ++i) {
            x[i] = __uint_as_float((uint32_t) w[gi * G8 + i] << 16);
            amax = fmaxf(amax, fabsf(x[i]));
        }
        const __half h = __float2half_rn(amax / 127.0f);
        const float s = __half2float(h);
        sc[gi / gpr * srow + gi % gpr] = __half_as_ushort(h);
        for (int i = 0; i < G8; ++i) {
            const float v = s > 0.0f ? fminf(fmaxf(rintf(x[i] / s), -127.0f), 127.0f) : 0.0f;
            q[gi * G8 + i] = (int8_t) v;
            e[0] += (double) x[i] * x[i];
            e[1] += (double) (v * s - x[i]) * (v * s - x[i]);
        }
    }
    if (err != nullptr)
        for (int k = 0; k < 2; ++k) {
            double v = e[k];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if ((threadIdx.x & 31) == 0) atomicAdd(&err[k], v);
        }
}
struct Hc8Copy {
    int8_t* q = nullptr;   // then the scales, in the same allocation
    uint16_t* s = nullptr;
    size_t bytes = 0;
    int rows = 0, cols = 0, srow = 0;
    bool owned = false;    // keyed by q itself: no bf16 matrix behind it
};
std::mutex g_hc8_mu;
std::unordered_map<const void*, Hc8Copy> g_hc8;
size_t g_hc8_bytes = 0;

// The copies are carved out of large allocations: one cudaMalloc per matrix rounds each up to the allocator's
// granularity, which costs a fraction of a MiB per matrix.  Offsets stay 256-byte aligned, as separate allocations are.
// Copies are never returned, so a chunk is never freed.
cudaError_t hc8_alloc(void** out, size_t bytes) {
    constexpr size_t kChunk = (size_t) 32 << 20, kAlign = 256;
    static char* bases[16] = {};
    static size_t lefts[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return cudaMalloc(out, bytes);
    char*& base = bases[dev];
    size_t& left = lefts[dev];
    bytes = (bytes + kAlign - 1) / kAlign * kAlign;
    if (bytes > left) {
        if (bytes > kChunk / 2) return cudaMalloc(out, bytes);
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, kChunk);
        if (e != cudaSuccess) return e;
        base = (char*) p;
        left = kChunk;
    }
    *out = base;
    base += bytes;
    left -= bytes;
    return cudaSuccess;
}

// the copy of the bf16 matrix w (device memory of the current card); false when there is no VRAM for it
bool hc8_make(const uint16_t* w, int rows, int cols, Hc8Copy& c) {
    const int64_t n = (int64_t) rows * cols, groups = n / G8;
    const int gpr = cols / G8, srow = (gpr + 7) & ~7;
    c.bytes = (size_t) n + (size_t) rows * srow * 2;
    c.rows = rows;
    c.cols = cols;
    c.srow = srow;
    if (hc8_alloc((void**) &c.q, c.bytes) != cudaSuccess) {
        cudaGetLastError();
        basalt::log::error("basalt hc8", "no VRAM for an 8-bit copy (%zu bytes)", c.bytes);
        return false;
    }
    c.s = reinterpret_cast<uint16_t*>(c.q + n);
    cudaMemset(c.s, 0, (size_t) rows * srow * 2);
    hc8_quant_kernel<<<(unsigned) ((groups + 255) / 256), 256>>>(w, groups, gpr, srow, c.q, c.s, nullptr);
    cudaDeviceSynchronize();
    return true;
}

__global__ void hc8_dequant_bf16_kernel(const int8_t* q, const uint16_t* s, int cols, int srow, int64_t row0, int64_t n,
                                        uint16_t* out) {
    const int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 8;   // 8 values, one scale group
    if (i >= n * cols) return;
    const int64_t r = row0 + i / cols;
    const int k = (int) (i % cols);
    const float sc = __half2float(__ushort_as_half(s[r * srow + k / G8]));
    const uint2 w = *reinterpret_cast<const uint2*>(q + r * cols + k);
    uint16_t o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int v = (int) (int8_t) ((j < 4 ? w.x : w.y) >> (8 * (j & 3)));
        o[j] = __bfloat16_as_ushort(__float2bfloat16_rn((float) v * sc));
    }
    *reinterpret_cast<uint4*>(out + i) = *reinterpret_cast<const uint4*>(o);
}

#endif
}  // namespace
#ifndef HC_FUSED_READ

bool hc8_enabled() { return true; }

bool hc8_only() { return true; }

void hc8_prepare(const uint16_t* w, int rows, int cols) {
    if (w == nullptr || rows <= 0 || cols <= 0 || cols % G8 != 0) return;
    std::lock_guard<std::mutex> lk(g_hc8_mu);
    if (g_hc8.count(w)) return;
    int dev = 0;
    cudaPointerAttributes pa{};
    cudaGetDevice(&dev);
    if (cudaPointerGetAttributes(&pa, w) != cudaSuccess || pa.type != cudaMemoryTypeDevice || pa.device != dev) {
        cudaGetLastError();
        return;   // another card's matrix: its reads stay bf16
    }
    Hc8Copy c;
    if (!hc8_make(w, rows, cols, c)) return;   // that read stays bf16
    g_hc8[w] = c;
    g_hc8_bytes += c.bytes;
}

const void* hc8_adopt(const uint16_t* w, int rows, int cols) {
    if (w == nullptr || rows <= 0 || cols <= 0 || cols % G8 != 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_hc8_mu);
    Hc8Copy c;
    if (!hc8_make(w, rows, cols, c)) return nullptr;
    c.owned = true;
    g_hc8[c.q] = c;
    g_hc8_bytes += c.bytes;
    return c.q;
}

const void* hc8_register(const uint16_t* w, int rows, int cols, int8_t** q, uint16_t** s) {
    *q = nullptr;
    *s = nullptr;
    if (rows <= 0 || cols <= 0 || cols % G8 != 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_hc8_mu);
    if (w != nullptr && g_hc8.count(w)) return w;
    const int64_t n = (int64_t) rows * cols;
    Hc8Copy c;
    c.rows = rows;
    c.cols = cols;
    c.srow = ((cols / G8) + 7) & ~7;
    c.bytes = (size_t) n + (size_t) rows * c.srow * 2;
    if (hc8_alloc((void**) &c.q, c.bytes) != cudaSuccess) {
        cudaGetLastError();
        basalt::log::error("basalt hc8", "no VRAM for an 8-bit copy (%zu bytes)", c.bytes);
        return nullptr;
    }
    c.s = reinterpret_cast<uint16_t*>(c.q + n);
    c.owned = w == nullptr;
    const void* key = w != nullptr ? (const void*) w : (const void*) c.q;
    g_hc8[key] = c;
    g_hc8_bytes += c.bytes;
    *q = c.q;
    *s = c.s;
    return key;
}

bool hc8_lookup(const void* w, const int8_t** q, const uint16_t** s, size_t* bytes) {
    std::lock_guard<std::mutex> lk(g_hc8_mu);
    const auto it = g_hc8.find(w);
    if (it == g_hc8.end()) return false;
    *q = it->second.q;
    *s = it->second.s;
    if (bytes != nullptr) *bytes = it->second.bytes;
    return true;
}

bool hc8_view(const void* w, Hc8View& v) {
    std::lock_guard<std::mutex> lk(g_hc8_mu);
    const auto it = g_hc8.find(w);
    if (it == g_hc8.end()) return false;
    const Hc8Copy& c = it->second;
    v.q = c.q; v.s = c.s; v.rows = c.rows; v.cols = c.cols; v.srow = c.srow; v.bytes = c.bytes; v.owned = c.owned;
    return true;
}

void hc8_dequant_bf16(const Hc8View& v, int64_t row0, int64_t n, uint16_t* out, void* stream) {
    if (n <= 0) return;
    const int64_t units = n * v.cols / 8;
    hc8_dequant_bf16_kernel<<<(unsigned) ((units + 255) / 256), 256, 0, (cudaStream_t) stream>>>(v.q, v.s, v.cols, v.srow,
                                                                                              row0, n, out);
}

size_t hc8_bytes() {
    std::lock_guard<std::mutex> lk(g_hc8_mu);
    return g_hc8_bytes;
}
#endif

#ifdef HC_FUSED_VARIANT
bool hc_fused_supported_a3b() { return dev_info().ok; }
void hc_fused_set_debug_a3b(unsigned long long* dbg) { g_dbg = dbg; }
#else
bool hc_fused_supported_a3b();
void hc_fused_set_debug_a3b(unsigned long long* dbg);
// both widths' builds set up together: the first read may run inside a graph capture
bool hc_fused_supported() { return dev_info().ok && hc_fused_supported_a3b(); }
void hc_fused_init() { (void) hc_fused_supported(); }
void hc_fused_set_debug(unsigned long long* dbg) {
    g_dbg = dbg;
    hc_fused_set_debug_a3b(dbg);
}
#endif

#ifdef HC_FUSED_VARIANT   // another width's build keeps its copies of these to itself
namespace {
#endif
// cuTensorMapEncodeTiled from the driver; the maps of a read's 8-bit matrices, kept per q_down.
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(p);
    }();
    return f;
}
// dims[0] elements of the type, innermost; strides (bytes) of dims 1.. ; box per dim.
bool tmap(CUtensorMap* m, const void* base, CUtensorMapDataType ty, int rank, const cuuint64_t* dims,
          const cuuint64_t* strides, const cuuint32_t* box) {
    const EncodeFn f = encode_fn();
    if (f == nullptr || base == nullptr) return false;
    const cuuint32_t es[5] = {1, 1, 1, 1, 1};
    return f(m, ty, (cuuint32_t) rank, const_cast<void*>(base), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
// A row-major [rows][cols] matrix (row stride `stride` bytes), box [box_r][box_c].
bool tmap_2d(CUtensorMap* m, const void* base, CUtensorMapDataType ty, uint64_t cols, uint64_t rows, uint64_t stride,
             uint32_t box_c, uint32_t box_r) {
    const cuuint64_t dim[2] = {cols, rows}, str[1] = {stride};
    const cuuint32_t box[2] = {box_c, box_r};
    return tmap(m, base, ty, 2, dim, str, box);
}
struct CnMaps {
    CUtensorMap tm[6];
    bool ok;
};
// The tensor maps of a read's 8-bit matrices; false when one failed.
bool cn_maps(const HcFusedArgs& h, CUtensorMap* tm) {
    (void) h; (void) tm;
    return false;
}
#ifdef HC_FUSED_VARIANT
}  // namespace
#endif

// chain: a later tile of a wide window (HcLaunch::chain); early_after: the next tile let in once this one waited
static void hc_fused_read_tile(const HcFusedArgs& a, void* stream, bool chain = false, bool early_after = false) {
    const DevInfo& d = dev_info();
    if (!d.ok || a.T < 1 || a.T > MAXT || !a.R || !a.R_out || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs ||
        !a.mixed || !a.xn || (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev)) ||
        (a.w_router && (!a.logits || !a.ids || !a.weights)) || (a.apply && a.inj_prev == a.inject_out) ||
        (a.pub_ctr && (!a.w_router || !a.xq)) ||
        (a.w_gate_sh && (!a.w_router || !a.gate_sh || (reinterpret_cast<uintptr_t>(a.w_gate_sh) & 15u) != 0)) ||
        (a.xq_sh && !a.w_router)) {
        basalt::log::error("basalt", "hc_fused_read: invalid arguments or unsupported device");
        std::exit(1);
    }
    HcLaunch L{};
    L.a = a;
    L.nb = d.sms;
    L.slot = g_slot;
    g_slot = (g_slot + 1) % NSLOT;
    L.dbg = g_dbg;
    L.t10_dummy = d.t10;
    L.t10_scratch = d.t10 + NE;
    L.early = early_after ? 2 : a.next_early ? 1 : 0;
    L.chain = chain ? 1 : 0;
    // the 8-bit copies of the matrices; the prefetches then take the copies too
    {
        HcFusedArgs& h = L.a;
        bool q8 = false;
        if (h.q_down == nullptr) {
            q8 = hc8_lookup(a.w_down, &h.q_down, &h.s_down) && hc8_lookup(a.w_up, &h.q_up, &h.s_up) &&
                 (a.w_inject == nullptr || hc8_lookup(a.w_inject, &h.q_inject, &h.s_inject));
            for (int r = 0; q8 && r < 4; ++r) {
                const int8_t* q = nullptr;
                const uint16_t* sc = nullptr;
                size_t bytes = 0;
                if (h.pf[r] != nullptr && hc8_lookup(h.pf[r], &q, &sc, &bytes)) { h.pf[r] = q; h.pf_bytes[r] = bytes; }
            }
        } else {
            q8 = h.q_up != nullptr && h.s_down != nullptr && h.s_up != nullptr &&
                 (a.w_inject == nullptr || (h.q_inject != nullptr && h.s_inject != nullptr));
        }
        if (!q8) {
            basalt::log::error("basalt", "hc_fused_read: the matrices need their 8-bit copies (hc8_prepare)");
            std::exit(1);
        }
        if (a.w_inject == nullptr) h.q_inject = nullptr;
    }
    L.cnp = d.cn + (size_t) L.slot * CN_SLOT;
    L.cns = L.cnp + CN_PART;
    L.lg64 = d.lg + (size_t) L.slot * MAXT * NE;
    CUtensorMap maps[6];
    if (!cn_maps(L.a, maps)) {
        basalt::log::error("basalt", "hc_fused_read: the tensor maps of the 8-bit matrices failed");
        std::exit(1);
    }
    std::memcpy(L.tm, maps, sizeof L.tm);
    L.nu = a.xq != nullptr && a.w_router == nullptr ? CN_MIN_NU : 0;   // whole q8_1 blocks
    launch_pdl(kKernels[g_dbg != nullptr ? 1 : 0][a.T - 1], dim3((unsigned) L.nb), dim3(THREADS), (size_t) SMEM,
               (cudaStream_t) stream, L);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc_fused_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

// A window of more tokens than a tile (MAXT: the tokens' x rows share one CTA's shared memory) runs as one read per tile
// of MAXT tokens, each with its own counter set; every token's outputs are independent of the tile it is in.  The tiles
// run side by side: a tile's CTAs take the SMs the previous tile's leave (programmatic launch), and each tile waits on
// the previous one only at its end.  The published counts (pub_ctr) are one read's, so a wide window has none.
#ifndef HC_FUSED_READ
#define HC_FUSED_READ hc_fused_read
void hc_fused_read_a3b(const HcFusedArgs& a, void* stream);
#define HC_FUSED_DISPATCH 1
#endif
void HC_FUSED_READ(const HcFusedArgs& a, void* stream) {
#ifdef HC_FUSED_DISPATCH
    if (a.n_embd == 2048) return hc_fused_read_a3b(a, stream);   // the 2048-wide shape's own build of this read
#endif
#ifdef HC_FUSED_VARIANT
    if (a.w_router != nullptr) {
        basalt::log::error("basalt", "hc_fused_read: the router part is built at Flash-Next's width only");
        std::exit(1);
    }
#endif
    if (a.n_embd != N) {
        basalt::log::error("basalt", "hc_fused_read: built for width %d, called at %d", N, a.n_embd);
        std::exit(1);
    }
    if (a.T <= MAXT) {
        hc_fused_read_tile(a, stream);
        return;
    }
    if (a.T > kHcMaxWindow || a.pub_ctr != nullptr) {
        basalt::log::error("basalt", "hc_fused_read: a window of %d tokens%s", a.T, a.pub_ctr != nullptr ? " with published counts" : "");
        std::exit(1);
    }
    for (int t0 = 0; t0 < a.T; t0 += MAXT) {
        const int m = std::min(MAXT, a.T - t0);
        const bool last = t0 + m >= a.T;
        HcFusedArgs b = a;
        b.T = m;
        auto at = [&](auto*& p, size_t per) { if (p != nullptr) p += (size_t) t0 * per; };
        at(b.R, (size_t) D);
        at(b.R_out, (size_t) D);
        at(b.bo_prev, (size_t) N);
        at(b.inj_prev, (size_t) HC);
        at(b.lo, (size_t) LR);
        at(b.rs, (size_t) HC);
        at(b.inject_out, (size_t) HC);
        at(b.mixed, (size_t) N);
        at(b.xn, (size_t) D);
        at(b.logits, (size_t) NE);
        at(b.ids, (size_t) KT);
        at(b.weights, (size_t) KT);
        at(b.gate_sh, (size_t) 1);
        if (b.xq != nullptr) b.xq = (char*) b.xq + (size_t) t0 * (N / 32) * sizeof(HcQ81);
        if (b.xq_sh != nullptr) b.xq_sh = (char*) b.xq_sh + (size_t) t0 * (N / 32) * sizeof(HcQ81);
        // the tiles run side by side: each lets the next one in (the first once the kernel before the read is done)
        b.next_early = last ? a.next_early : t0 > 0;
        if (!last)
            for (int r = 0; r < 4; ++r) { b.pf[r] = nullptr; b.pf_bytes[r] = 0; }
        hc_fused_read_tile(b, stream, t0 > 0, t0 == 0);
    }
}

#ifdef HC_FUSED_DISPATCH
namespace {
__global__ void hold_sms_kernel(volatile int* go, int* started) {
    extern __shared__ char hold_smem[];
    if (threadIdx.x == 0) {
        hold_smem[0] = 0;
        atomicAdd(started, 1);
        __threadfence_system();
        while (*go == 0) __nanosleep(1000);
    }
}
}  // namespace
void hc_test_hold_sms(int k, int* go, int* started, void* stream) {
    constexpr int bytes = 64 * 1024;
    cudaFuncSetAttribute(hold_sms_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    hold_sms_kernel<<<k, 32, bytes, (cudaStream_t) stream>>>(go, started);
}
#endif

#endif
}  // namespace basalt::kernels
