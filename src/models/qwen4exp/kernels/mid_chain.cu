// src/models/qwen4exp/kernels/mid_chain.cu - see include/basalt/models/qwen4exp/kernels/mid_chain.hpp.
//
// Its own translation unit: the device code of dense_tc.cu / gdn_window.cu / hc_fused.cu (and the helpers of
// attn_chain_kernel.cuh's phase code) without their host sides.  Built WITHOUT fast math, like them.
#define FZ_DEV_ONLY
#include "hc_fused.cu"
#define smem smem_dtc
#include "dense_tc.cu"
#undef smem
#define div_approx_ftz div_approx_ftz_rec
#include "../../../kernels/cuda/gdn_window.cu"
#undef div_approx_ftz
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

using namespace basalt::kernels;
// the wait helpers of the bound header: this translation unit keeps its own copies
#define mkb_word mid_mkb_word
#define mkb_give_up mid_mkb_give_up
#define mkb_mwait mid_mkb_mwait
#define mkb_now mid_mkb_now
#define mkb_try mid_mkb_try
#include "attn_chain_bound.cuh"
#ifndef MID_NS
#define MID_NS mkmid
#endif
#define mkc MID_NS
#include "attn_chain_kernel.cuh"
#include "basalt/log.hpp"

namespace basalt::kernels {
bool tmap_2d(CUtensorMap* m, const void* base, CUtensorMapDataType ty, uint64_t cols, uint64_t rows, uint64_t stride, uint32_t box_c, uint32_t box_r);
}

namespace mkc {

// the kernel's argument record
struct MP {
    Geo geo;
    int T;                               // window rows (the instance's TM when TM <= RXT)
    const uint8_t* xq;                   // the first read's q8_1 rows
    const uint8_t *wq, *wz, *wo;
    DecRecArgs rec;
    float *qkv, *z;                      // the pair's outputs
    float* bo;                           // the output projection's result
    float* abv;                          // the rec heads' alpha/beta [R_HV][2 XT]
    unsigned* cnt;                       // [2][NCTR] hand-off counters, then the arrival ticket
    unsigned par;                        // the counter set of this launch
    int pair_only;                       // bench: stop after the pair
    int out;                             // the output projection in the chain (0: it ends at the recurrence's q8_1)
    TmaDesc stm;                         // rec state [S rows][R_HV * S], box S x S
    unsigned long long* stamps;          // bench: [launch][CTA][point] phase times
    int lay;                             // bench: the launch's index in the stamp buffer
};
// the stamp points
enum { ST_ENTRY, ST_WAIT, ST_TILE0, ST_PAIR_REL = ST_TILE0 + 7, ST_PZ_REL = ST_PAIR_REL + 2, ST_PAIR_END = ST_PZ_REL + 2, ST_OUT_REQ0, ST_OUT_REQ1,
       ST_OFULL, ST_R_PAIR, ST_R_STATE, ST_R_TOKENS, ST_R_PZ, ST_R_REC, ST_O_REC, ST_O_DONE, ST_N };
static_assert(ST_N == kMidStampPts, "stamp points");
// the CTA's shared-memory tail: barriers, the IQ3_S grid, the layer's pointers and arguments
struct MPerm {
    uint64_t slot[P_SLOTS], ofull, oxbar, rbar;
    uint32_t grid[512];
    const uint8_t *lwq, *lwz, *lwo, *lyq;
    float* lbo;
    DecRecArgs ra;
    Geo geo;
    int vb;   // logical CTA id (arrival ticket)
};
static_assert(sizeof(MPerm) <= 4096, "perm");

__device__ __forceinline__ void m_tile(const MP& p, const MPerm& L, int tile, const uint8_t*& src, int& bytes, int& type, float*& y, int& n_out, int& row0) {
    if (tile < P_NTQ) { src = L.lwq + (size_t) tile * L.geo.tbq; bytes = L.geo.tbq; type = L.geo.tq; y = p.qkv; n_out = P_NQ; row0 = tile * 16; }
    else { const int t = tile - P_NTQ; src = L.lwz + (size_t) t * L.geo.tbz; bytes = L.geo.tbz; type = L.geo.tz; y = p.z; n_out = P_NZ; row0 = t * 16; }
}
// tile k of this CTA (k < ns: issued at the start) into slot k % ns
__device__ __forceinline__ void m_fill(const MP& p, MPerm& P, const PSplit& ps, int k, char* sm) {
}

__device__ __forceinline__ void stamp_at(const MP& p, int b, int pt) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    p.stamps[((size_t) p.lay * kMidStampCtas + b) * kMidStampPts + pt] = t;
}

// TM: the window's rows, or (TM > RXT) their bound, the rows then read from p.T
template <int TM, int FQ, int FZ, int FO, bool ST>
__global__ void __launch_bounds__(CT, 1) k_mid(const __grid_constant__ MP p) {
}

}  // namespace mkc

#ifdef MID_VARIANT   // another width's build: its entry points carry the suffix, the default build dispatches to them
#define MID_FN(x) x##_a3b
#else
#define MID_FN(x) x
#endif

namespace basalt::kernels {
#ifndef MID_VARIANT
void mid_chain_init_a3b();
bool mid_chain_supported_a3b(const MidChainArgs& a);
void mid_chain_a3b(const MidChainArgs& a, void* stream);
#endif
namespace {
using namespace MID_NS;

struct MidDev {
    bool checked = false, ok = false;
    int ctas = 0;              // the grid: one CTA per SM, at most kMidCtas
    unsigned* cnt = nullptr;   // [2][NCTR] hand-off counters, then the arrival ticket
    float* abv = nullptr;
};
MidDev g_mid[16];
MidDev& mid_dev() {
    int dev = 0;
    cudaGetDevice(&dev);
    static MidDev none;
    if (dev < 0 || dev >= 16) return none;
    return g_mid[dev];
}

constexpr int kMidCtas = R_CTA0 + R_HV;   // the grid that keeps the tuned split; a device with fewer SMs gets one CTA per SM
constexpr int kMidMinCtas = 16;
using MFn = void (*)(MP);
bool type_ok(int t) { return t == 8 || t == 12 || t == 13 || t == 14 || t == 21 || t == 23; }
// Q8_0 has its own instance: all three types Q8_0, not the stamping build
bool types_ok(const MidChainArgs& a) {
    if (!type_ok(a.type_q) || !type_ok(a.type_z) || !type_ok(a.type_o)) return false;
    const int n8 = (a.type_q == 8) + (a.type_z == 8) + (a.type_o == 8);
    return n8 == 0 || (n8 == 3 && a.stamps == nullptr);
}

// One kernel per (window rows, projection types) for the projection type triples of the packs, and the generic one (the
// types picked at run time) for any other.
#define MID_TRIPLES X(14, 14, 14) X(23, 21, 12) X(8, 8, 8)
template <int T>
MFn mid_pick_t(int q, int z, int o) {
#define X(a, b, c) if (q == a && z == b && o == c) return k_mid<T, a, b, c, false>;
    MID_TRIPLES
#undef X
    return k_mid<T, 0, 0, 0, false>;
}
// the stamping instances (bench only): (14, 14, 14) and the generic one
template <int T>
MFn mid_pick_st(int q, int z, int o) {
    if (q == 14 && z == 14 && o == 14) return k_mid<T, 14, 14, 14, true>;
    return k_mid<T, 0, 0, 0, true>;
}
// a window of more than RXT rows: one instance per type triple, the rows at run time
MFn mid_pick(int T, int q, int z, int o, bool st = false) {
    switch (T) {
        case 1: return st ? mid_pick_st<1>(q, z, o) : mid_pick_t<1>(q, z, o);
        case 2: return st ? mid_pick_st<2>(q, z, o) : mid_pick_t<2>(q, z, o);
        case 3: return st ? mid_pick_st<3>(q, z, o) : mid_pick_t<3>(q, z, o);
        case 4: return st ? mid_pick_st<4>(q, z, o) : mid_pick_t<4>(q, z, o);
        default: return st ? mid_pick_st<XT>(q, z, o) : mid_pick_t<XT>(q, z, o);
    }
}
}  // namespace

void MID_FN(mid_chain_init)() {
#ifndef MID_VARIANT
    mid_chain_init_a3b();
#endif
    MidDev& d = mid_dev();
    if (d.checked) return;
    d.checked = true;
    int dev = 0, optin = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (!hc_fused_supported() || sms < kMidMinCtas || optin < SMEM_MAX) {
        basalt::log::warn("basalt", "mid_chain: device not covered (%d SMs, %d B optin smem; need %d, %d): the unfused kernels run", sms, optin, kMidMinCtas, SMEM_MAX);
        return;
    }
    d.ctas = sms < kMidCtas ? sms : kMidCtas;
    wait_abort_init();
    unsigned long long* const word = wait_abort_device_word();
    bool ok = cudaMalloc((void**) &d.cnt, (2 * NCTR + 1) * 4) == cudaSuccess &&
              cudaMemset(d.cnt, 0, (2 * NCTR + 1) * 4) == cudaSuccess &&
              cudaMalloc((void**) &d.abv, (size_t) R_HV * 2 * XT * 4) == cudaSuccess &&
              cudaMemcpyToSymbol(mkb_word, &word, sizeof word) == cudaSuccess;
    for (const int t : {1, 2, 3, 4, XT}) {
        if (!ok) break;
        ok = cudaFuncSetAttribute((const void*) mid_pick(t, 0, 0, 0), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX) == cudaSuccess;
        if (ok) ok = cudaFuncSetAttribute((const void*) mid_pick(t, 0, 0, 0, true), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX) == cudaSuccess;
        if (ok) ok = cudaFuncSetAttribute((const void*) mid_pick(t, 14, 14, 14, true), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX) == cudaSuccess;
#define X(a, b, c) if (ok) ok = cudaFuncSetAttribute((const void*) mid_pick(t, a, b, c), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX) == cudaSuccess;
        MID_TRIPLES
#undef X
    }
    cudaDeviceSynchronize();
    d.ok = ok && cudaGetLastError() == cudaSuccess;
    if (!d.ok) {
        basalt::log::error("basalt", "mid_chain: FATAL: kernel initialisation failed on a covered device (%s)", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
}

#ifndef MID_VARIANT
int mid_chain_ring_slots(int type_q, int type_z, int type_o) { return make_geo(type_q, type_z, type_o, 4).ns; }
#endif

#ifndef MID_VARIANT
// the out phase adds a row as dense_tc_one does (Q8_0: as the two-warp-group 1024-value chunks)
bool mid_chain_out_exact(int type_o, const void* wo) {
    return dense_tc_layout(type_o, O_NIN, O_NOUT, wo) == (type_o == 8 ? DenseTcLayout::split2 : DenseTcLayout::one);
}
#endif

bool MID_FN(mid_chain_supported)(const MidChainArgs& a) {
#ifndef MID_VARIANT
    if (a.rec.n_embd == 2048) return mid_chain_supported_a3b(a);
#endif
    const MidDev& d = mid_dev();
    return d.ok && a.ctas >= 0 && a.ctas <= d.ctas && (a.ctas == 0 || a.ctas >= kMidMinCtas) && a.T >= 1 && a.T <= kMidChainMaxT && types_ok(a) &&
           a.xq != nullptr && a.bo != nullptr && a.rec.yq != nullptr && a.rec.qkv != nullptr && a.rec.z != nullptr &&
           ((uintptr_t) a.wq & 15) == 0 && ((uintptr_t) a.wz & 15) == 0 && ((uintptr_t) a.wo & 15) == 0 &&
           ((uintptr_t) a.rec.state & 15) == 0 && ((uintptr_t) a.xq & 3) == 0 && a.rec.n_embd == MID_N && a.rec.h_v == R_HV &&
           a.rec.h_k == R_HK && a.rec.C == R_C && a.rec.nk == 0;
}

void MID_FN(mid_chain)(const MidChainArgs& a, void* stream) {
#ifndef MID_VARIANT
    if (a.rec.n_embd == 2048) { mid_chain_a3b(a, stream); return; }
#endif
    MidDev& d = mid_dev();
    if (!MID_FN(mid_chain_supported)(a)) {
        basalt::log::error("basalt", "mid_chain: unsupported arguments or device");
        std::exit(1);
    }
    MP p{};
    p.geo = make_geo(a.type_q, a.type_z, a.type_o, o_rc(a.T));
    p.T = a.T;
    p.xq = static_cast<const uint8_t*>(a.xq);
    p.wq = static_cast<const uint8_t*>(a.wq);
    p.wz = static_cast<const uint8_t*>(a.wz);
    p.wo = static_cast<const uint8_t*>(a.wo);
    p.rec = a.rec;
    p.qkv = const_cast<float*>(a.rec.qkv);
    p.z = const_cast<float*>(a.rec.z);
    p.bo = a.bo;
    p.abv = d.abv;
    p.cnt = d.cnt;
    p.pair_only = a.pair_only ? 1 : 0;
    p.out = a.out ? 1 : 0;
    p.stamps = a.stamps;
    p.lay = a.ord;
    CUtensorMap stm_map;
    if (!tmap_2d(&stm_map, a.rec.state, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, (uint64_t) R_HV * S, S, (uint64_t) R_HV * S * 4, S, S)) {
        basalt::log::error("basalt", "mid_chain: the state's tensor map failed");
        std::exit(1);
    }
    std::memcpy(&p.stm, &stm_map, sizeof stm_map);
    // consecutive launches of a graph alternate between two counter sets; the first zeroes both, the others clear the
    // set the next one uses once their predecessor has completed (see the kernel)
    p.par = (unsigned) (a.ord & 1);
    if (a.ord == 0) cudaMemsetAsync(d.cnt, 0, (2 * NCTR + 1) * 4, (cudaStream_t) stream);
    launch_pdl(mid_pick(a.T, a.type_q, a.type_z, a.type_o, a.stamps != nullptr), dim3(a.ctas > 0 ? a.ctas : d.ctas), dim3(CT), (size_t) SMEM_MAX, (cudaStream_t) stream, p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "mid_chain: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
