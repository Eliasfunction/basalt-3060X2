#pragma once
// Grouped expert stage functions at 2304 x 1152 that stream the weights through shared memory. NVFP4 gate/up (type 40) sums
// exact int32 sub-block dots on mma.m16n8k16.s32.s8.s8.s32 in row_dot_sub8's tree order (v1's bits at every row count).
// MXFP8 (type 46) and NVFP4 down sum each 32-value block on two mma.m16n8k16.f32.f16.f16.f32 from zero on exact f16 forms
// of the weights (E4M3, or E2M1 times its UE4M3 sub-block scale) and of the int8 activations, then one fp32 chain step,
// and the blocks in one fixed order: their own bits, the same at every row count. The f16 tile design (weights as the M
// side, a thread's k positions chosen so its code bytes are contiguous) is adapted from ingine-batch's batch/moe.cu
// (Apache-2.0).

namespace {

// CT: the column tiles of 8 entries a thread holds activations for (a chunk of a group's entries is 8 CT of them)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t nvfp4_frag_s8(const block_nvfp4* b, int iqs, int t) {
    const uint32_t q4 = (uint32_t) get_int_b4(b->qs, 2 * iqs + (t & 1));
    const uint32_t nibs = (t & 2) ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
    const uint32_t sel = (nibs & 0x0Fu) | ((nibs >> 4) & 0xF0u) | ((nibs >> 8) & 0xF00u) | ((nibs >> 12) & 0xF000u);
    const uint32_t lo = __byte_perm(0x03020100u, 0x0c080604u, sel);
    const uint32_t hi = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
    return __byte_perm(lo, hi, 0x3210u | ((sel & 0x8888u) >> 1));
}

__device__ __forceinline__ void mma_s8_k16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}
#endif

// The stages stream the experts' weights: the work is (group, 16-row tile of its gate and up rows, or of its down
// rows), group-major, and a block takes one contiguous run of it (the runs split it evenly), so it reads its weights as one
// stream. The tiles come into shared memory as bulk copies, NS in flight, the next one past them requested into L2. A
// thread holds the activation words and scales its k steps meet, for up to 8 CT of a group's entries, in registers: read once
// for all the group's tiles of the run. Each warp multiplies the tile's 16 rows against them over its share of K on
// mma.m16n8k16, and the block adds the warps' sums in row_dot_sub8's tree order: the arithmetic and its order are the
// per-tile stage's, on the same bytes, so every NVFP4 gate/up entry's bits are v1's at any row count. MXFP8 and NVFP4 down
// run the same frame with their own block products (mx_tile_mma) and the same tree; an entry's arithmetic never depends on
// the entries beside it.
constexpr int kNvSubRows = 16;
// bytes of a weight row of K NVFP4 values (blocks of 64 values in 36 bytes); a tile's bytes; tiles in flight; a warp's k16
// steps (k = wp + 8 j; MXFP8 rows are K / 128 blocks of 132 bytes, a warp's steps its 32-value blocks u = wp + 8 j)
template<int TY, int K> constexpr int kNvRowBytes = TY == 40 ? K / 64 * 36 : K / 128 * 132;
template<int TY, int K> constexpr int kNvTileBytes = kNvSubRows * kNvRowBytes<TY, K>;
template<bool GU> constexpr int kNvStages = GU ? 2 : 3;
template<int K> constexpr int kNvSteps = K / 128;
template<int K> constexpr int kMxSteps = (K / 32 + 7) / 8;
template<int TY, int K, bool GU, int CT>
constexpr size_t kNvSmemBytes = (size_t) kNvStages<GU> * kNvTileBytes<TY, K> + (size_t) 8 * CT * kNvSubRows * 9 * 4;


// A thread's activations for a chunk of up to 8 CT entries: per column tile ct and step j, the word of entry 8 ct + g it
// gives the B fragment and the scales of entries 8 ct + 2 t and + 1 (0 past the chunk).
template<int K, int CT>
struct NvCols {
    uint32_t b[CT][kNvSteps<K>];
    float d0[CT][kNvSteps<K>], d1[CT][kNvSteps<K>];
};
template<int K, bool GU, int CT>
__device__ __forceinline__ void nv_cols_load(NvCols<K, CT>& x, const block_q8_1* __restrict__ xq, const int32_t* __restrict__ ent, int e,
                                             int ne, int wp, int g, int t) {
    const auto entry = [&](int c) {
        return reinterpret_cast<const uint32_t*>(xq + (GU ? (size_t) ent[e + c] : (size_t) (e + c)) * (K / 32));
    };
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = 8 * ct + g, c0 = 8 * ct + 2 * t, c1 = c0 + 1;
        const uint32_t* xg = cg < ne ? entry(cg) : nullptr;
        const uint32_t* x0 = c0 < ne ? entry(c0) : nullptr;
        const uint32_t* x1 = c1 < ne ? entry(c1) : nullptr;
#pragma unroll
        for (int j = 0; j < kNvSteps<K>; ++j) {
            const int kk = wp + 8 * j, yb = kk >> 1, a_off = 1 + 4 * ((kk & 3) & 1) + t;
            x.b[ct][j] = xg ? __ldg(xg + 9 * yb + a_off) : 0u;
            x.d0[ct][j] = x0 ? __low2float(*reinterpret_cast<const half2*>(x0 + 9 * yb)) : 0.0f;
            x.d1[ct][j] = x1 ? __low2float(*reinterpret_cast<const half2*>(x1 + 9 * yb)) : 0.0f;
        }
    }
}

// A warp's sums of a tile's rows g and g + 8 (wra, wrb) against the first CU column tiles of x: step j is k = wp + 8 j, summed in
// acc[.][j % 4] (the per-tile stage's k = wp + 8 s + 32 m).
template<int K, int CU, int CT>
__device__ __forceinline__ void nv_tile_mma(const uint8_t* wra, const uint8_t* wrb, const NvCols<K, CT>& x, int wp, int t,
                                            float (&acc)[CT][4][4]) {
    (void) wra; (void) wrb; (void) x; (void) wp; (void) t; (void) acc;
}

// MXFP8 and NVFP4 down: a thread's activations for a chunk of up to 8 CT entries, as f16 (an int8 is exact in f16), for
// the two k16 MMAs of each 32-value block u = wp + 8 j: b[ct][j] holds entry 8 ct + g's pairs for the first MMA's B
// fragment (its k 2 t, 2 t + 1 and 2 t + 8, 2 t + 9), then the second's, and d0 / d1 the scales of entries 8 ct + 2 t and
// + 1 (0 past the chunk or past K). The MMA k is a permutation of the block's 32 positions that the weights share: NVFP4
// the natural one (a sub-block of 16 a MMA, as its codes pair value j with j + 8), MXFP8 4 t .. 4 t + 3 then
// 16 + 4 t .. 16 + 4 t + 3 (contiguous code bytes).
template<int K, int CT>
struct MxCols {
    uint32_t b[CT][kMxSteps<K>][4];
    float d0[CT][kMxSteps<K>], d1[CT][kMxSteps<K>];
};
__device__ __forceinline__ uint32_t s8x2_half2(uint32_t w) {
    const __half2 h = __halves2half2(__short2half_rn((short) (int8_t) (w & 0xFFu)), __short2half_rn((short) (int8_t) (w >> 8)));
    return *reinterpret_cast<const uint32_t*>(&h);
}
template<int TY, int K, bool GU, int CT>
__device__ __forceinline__ void mx_cols_load(MxCols<K, CT>& x, const block_q8_1* __restrict__ xq, const int32_t* __restrict__ ent, int e,
                                             int ne, int wp, int g, int t) {
    const auto entry = [&](int c) {
        return reinterpret_cast<const uint32_t*>(xq + (GU ? (size_t) ent[e + c] : (size_t) (e + c)) * (K / 32));
    };
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = 8 * ct + g, c0 = 8 * ct + 2 * t, c1 = c0 + 1;
        const uint32_t* xg = cg < ne ? entry(cg) : nullptr;
        const uint32_t* x0 = c0 < ne ? entry(c0) : nullptr;
        const uint32_t* x1 = c1 < ne ? entry(c1) : nullptr;
#pragma unroll
        for (int j = 0; j < kMxSteps<K>; ++j) {
            const int u = wp + 8 * j;
            const bool in = u < K / 32;
            if constexpr (TY == 40) {   // bytes 2 t, 2 t + 8, 16 + 2 t, 24 + 2 t and the ones after them
                const int w = 1 + (t >> 1), sh = 16 * (t & 1);
#pragma unroll
                for (int m = 0; m < 4; ++m) x.b[ct][j][m] = s8x2_half2(xg && in ? __ldg(xg + 9 * u + w + 2 * m) >> sh : 0u);
            } else {
                const uint32_t q0 = xg && in ? __ldg(xg + 9 * u + 1 + t) : 0u, q1 = xg && in ? __ldg(xg + 9 * u + 5 + t) : 0u;
                x.b[ct][j][0] = s8x2_half2(q0);
                x.b[ct][j][1] = s8x2_half2(q0 >> 16);
                x.b[ct][j][2] = s8x2_half2(q1);
                x.b[ct][j][3] = s8x2_half2(q1 >> 16);
            }
            x.d0[ct][j] = x0 && in ? __low2float(*reinterpret_cast<const half2*>(x0 + 9 * u)) : 0.0f;
            x.d1[ct][j] = x1 && in ? __low2float(*reinterpret_cast<const half2*>(x1 + 9 * u)) : 0.0f;
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_f16_k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const float (&c)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
// two E4M3 codes (the low 16 bits) as an f16 pair, exactly
__device__ __forceinline__ uint32_t e4m3x2_half2(uint32_t w) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w & 0xFFFFu), __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&h);
}
// two E2M1 codes (the low byte, the first in its low nibble) as an f16 pair, exactly
// (an f16 E2M1 value has a zero low byte: the high byte of magnitude m comes from a table, the sign from bit 3)
__device__ __forceinline__ uint32_t e2m1x2_half2(uint32_t w) {
    const uint32_t hi = __byte_perm(0x3E3C3800u, 0x46444240u, ((w & 7u) << 4) | ((w & 0x70u) << 8));
    return hi | ((w & 8u) << 12) | ((w & 0x80u) << 24);
}
// NVFP4's UE4M3 sub-block scale as nvfp4_scale_dev reads it, but whole (ggml halves it and doubles the codes), in both
// halves of an f16 pair: bit 7 ignored, 0x7F as 0
__device__ __forceinline__ uint32_t ue4m3_half2(uint32_t x) {
    const uint32_t v = x & 0x7Fu;
    const uint32_t h = v == 0x7Fu ? 0u : e4m3x2_half2(v) & 0xFFFFu;
    return h | h << 16;
}
#endif

// A warp's sums of a tile's rows g and g + 8 (wra, wrb) against the first CU column tiles of x: block u = wp + 8 j is two
// k16 MMAs from zero, then acc[.][j % 4] += (d_x * d_w) * that. MXFP8: the E4M3 codes times int8, d_w the block's UE8M0
// scale. NVFP4: the E2M1 codes times their sub-block's UE4M3 scale (exact in f16) times int8, d_w 1 (the expert's FP32
// scale multiplies the sum).
template<int TY, int K, int CU, int CT>
__device__ __forceinline__ void mx_tile_mma(const uint8_t* wra, const uint8_t* wrb, const MxCols<K, CT>& x, int wp, int t,
                                            float (&acc)[CT][4][4]) {
    (void) wra; (void) wrb; (void) x; (void) wp; (void) t; (void) acc;
}

// A call's groups at most (the stage's prefix of their chunks sits in shared memory)
constexpr int kNvMaxGroups = 256;

// TY: 40 NVFP4 or 46 MXFP8. GU: gate/up (K = n_embd 2304, rows 2 n_ff, entries' tokens `ent`, out0 gate and out1 up [entry][n_ff]); else down (K =
// n_ff 1152, rows n_embd, entries' destinations `ent`, out0 [dest][n_embd]). DEP: a programmatic dependent, its weights
// requested before the wait (they and the plan are ready before the kernel before it starts). A group of more than 8 CT
// entries runs as one per 8 CT of them (chunk-major), each streaming the group's weights again, so a thread's activations
// change only when its run reaches another chunk.
template<int TY, int K, bool GU, bool DEP, int CT>
__device__ __forceinline__ void expert_stream_stage(int block, int blocks, int tid, uint8_t* smem,
                                                   const unsigned long long* __restrict__ grp_ptr,
                                                   const int32_t* __restrict__ grp_start,
                                                   const int32_t* __restrict__ n_groups,
                                                   const int32_t* __restrict__ ent,
                                                   const block_q8_1* __restrict__ xq,
                                                   NativeExpertLayout L,
                                                   float* __restrict__ out0,
                                                   float* __restrict__ out1) {
    (void) block; (void) blocks; (void) tid; (void) smem; (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent;
    (void) xq; (void) L; (void) out0; (void) out1;
    __trap();
}

}  // namespace
