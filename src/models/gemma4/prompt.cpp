// src/models/gemma4/prompt.cpp - the prompt path of a Gemma 4 session (prompt.hpp).
#include "models/gemma4/prompt.hpp"

#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/model/beside.hpp"
#include "models/gemma4/model.hpp"

#include <algorithm>

namespace basalt::models::gemma4 {

namespace bk = basalt::kernels;

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g, int64_t context, KvType kv) {
    const size_t C = kChunk, E = (size_t) g.n_embd, F = (size_t) g.n_ff;
    size_t qmax = 0, kmax = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        const LayerShape s = g.shape(l);
        qmax = std::max(qmax, (size_t) s.n_head * s.hd);
        kmax = std::max(kmax, (size_t) s.n_kv * s.hd);
    }
    io_ = c.take<int32_t>(2 * C);
    x_ = c.take<float>(C * E), tmp_ = c.take<float>(C * E), mlp_ = c.take<float>(C * E), xn_ = c.take<float>(C * E);
    q_ = c.take<float>(C * qmax), qp_ = c.take<float>(C * qmax), k_ = c.take<float>(C * kmax), v_ = c.take<float>(C * kmax);
    g_ = c.take<float>(C * F), u_ = c.take<float>(C * F);
    size_t one = 0;   // a full layer's cache cell whose keys are its values
    for (int l = 0; l < g.n_layers; ++l)
        if (g.shape(l).one) one = std::max(one, (size_t) g.shape(l).n_kv * g.shape(l).hd);
    k16_ = one ? c.take<uint16_t>((size_t) context * one) : nullptr;
    v16_ = one && kv == KvType::F8 ? c.take<uint16_t>((size_t) context * one) : nullptr;
}

uint64_t PromptPath::bytes(const Geometry& g, int64_t max_k, int64_t context, KvType kv) {
    PromptPath p;
    Carve c;
    p.layout(c, g, context, kv);
    return c.at + QScratch::bytes(kChunk, max_k);
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    if (io_h_) cudaFreeHost(io_h_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const Gemma4Model& m, std::string& err) {
    m_ = &m;
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    Carve c;
    layout(c, m.geo(), m.context(), m.kv_type());
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m.geo(), m.context(), m.kv_type());
    return qs_.init(kChunk, m.max_k(), err);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced) {
    const Gemma4Model& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t F = g.n_ff;
    const float eps = g.rms_eps;
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    const int32_t* pos = io_ + kChunk;
    const Mat& emb = m.head();
    bk::dequant_rows_f32(emb.type, emb.w, io_, rows, E, g.embed_scale, x_, st);
    constexpr int kSlice = 4;   // layers a paced slice launches
    for (int l = 0; l < g.n_layers; ++l) {
        if (paced && l % kSlice == 0) {   // the slice's share of the step budget: its rows times its part of the layers
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);   // the slice before the last has run
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        const int64_t qd = (int64_t) s.n_head * s.hd, kd = (int64_t) s.n_kv * s.hd;
        // attention
        bk::rms_norm_rows(x_, w.attn_norm, rows, E, eps, xn_, st);
        qmat_product(w.q, xn_, rows, q_, qd, qs_, st);
        qmat_product(w.k, xn_, rows, k_, kd, qs_, st);
        if (!s.one) qmat_product(w.v, xn_, rows, v_, kd, qs_, st);
        Prep p;
        p.q = q_, p.k = k_, p.v = v_, p.ldq = qd, p.ldk = kd, p.ldv = kd, p.pos = pos;
        p.q_norm = w.q_norm, p.k_norm = w.k_norm, p.rope = w.rope, p.eps = eps, p.sh = s, p.kv_type = m.kv_type();
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.k_norm = w.k_norm, a.rope = w.rope, a.sh = s, a.kv_type = m.kv_type();
        a.kv = caches[(size_t) l];
        if (s.one) {   // its keys rotated once into fp16, read in place with the values
            const bool f8 = m.kv_type() == KvType::F8;
            derive_keys(a.kv, w.k_norm, w.rope, s, m.kv_type(), pos0 + rows, k16_, f8 ? v16_ : nullptr, st);
            a.kv = {k16_, f8 ? v16_ : a.kv.k, a.kv.cap, 0, f8 ? 0 : a.kv.cs};
            a.sh.one = false;
            a.kv_type = KvType::F16;
        }
        a.out = q_;   // the projections are spent
        attn_prompt(a, rows, st);
        qmat_product(w.o, q_, rows, tmp_, E, qs_, st);
        add_norm(x_, tmp_, w.post_attn, eps, rows, E, st);
        // the MLP
        bk::rms_norm_rows(x_, w.ffn_norm, rows, E, eps, xn_, st);
        qmat_product(w.gate, xn_, rows, g_, F, qs_, st);
        qmat_product(w.up, xn_, rows, u_, F, qs_, st);
        gelu_mul(g_, u_, rows, (int) F, F, F, g_, st);
        qmat_product(w.down, g_, rows, mlp_, E, qs_, st);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.scalar = w.scalar, fe.eps = eps;
        ffn_end(fe, rows, E, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == g.n_layers)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

}  // namespace basalt::models::gemma4
