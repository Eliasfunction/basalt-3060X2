// src/models/gemma4/model.cpp - loads a Gemma 4 pack: every matrix to the main card in its GGUF blocks (qmat.hpp), the
// tied head doubling as the token embedding, then the context sized from what they leave.
#include "models/gemma4/model.hpp"

#include "models/gemma4/prompt.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace basalt::models::gemma4 {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeF32 = 0;
// what each session needs beside its caches (its graphs and staging), and what the card keeps free for the kernels'
// modules and the driver
constexpr uint64_t kSessionFixed = 96 * kMiB;
constexpr uint64_t kCardSpare = 1024 * kMiB;
// with the KV pool: what a session keeps beside the pool (the drafter's chain buffers, the sampling buffers)
constexpr uint64_t kSessionOwn = 16 * kMiB;

uint64_t layer_cache_bytes(const Geometry& g, int l, int64_t context, KvType kv) {
    const LayerShape s = g.shape(l);
    const uint64_t cell = (uint64_t) s.n_kv * s.hd * kv_elem_bytes(kv) * (s.one ? 1 : 2);
    return cell * (s.window > 0 ? (uint64_t) s.window + kChunk : (uint64_t) context);
}

}  // namespace

uint64_t session_bytes(const Geometry& g, int64_t context, KvType kv) {
    uint64_t caches = 0;
    for (int l = 0; l < g.n_layers; ++l) caches += layer_cache_bytes(g, l, context, kv);
    return caches + kSessionFixed + (uint64_t) kRows * (uint64_t) g.n_vocab * 4;
}

uint64_t shared_bytes(const Geometry& g, int64_t max_k, int64_t context, KvType kv, bool pooled) {
    const uint64_t E = (uint64_t) g.n_embd;
    const uint64_t qmax = (uint64_t) g.n_head * std::max(g.hd_swa, g.hd_full);
    const auto rowbuf = [&](uint64_t R) { return R * (5 * E + 3 * qmax + 3 * (uint64_t) g.n_ff) * 4; };
    const uint64_t attn = attn_scratch_floats(kRows, g.n_head, std::max(g.hd_swa, g.hd_full)) * 4;   // (in groups of kRows rows)
    // batch windows of kBatchRows rows, and with the KV pool a decode window's rows for a short prompt piece read beside
    // them (no head)
    const uint64_t R = kBatchRows;
    const uint64_t side = pooled ? rowbuf(kRows) + attn + QScratch::bytes(kRows, max_k) : 0;
    return rowbuf(R) + attn + side + QScratch::bytes((int) R, max_k) + R * (uint64_t) g.n_vocab * 4 + 256 * kMiB +
           PromptPath::bytes(g, max_k, context, kv);
}

Gemma4Model::Gemma4Model() = default;

Gemma4Model::~Gemma4Model() {
    if (clear_stream_) cudaStreamDestroy(clear_stream_);
    for (void* p : dev_) cudaFree(p);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* Gemma4Model::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    dev_.push_back(p);
    return p;
}

float* Gemma4Model::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of the expected size" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    return static_cast<float*>(p);
}

bool Gemma4Model::mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t) {
        err = name + ".weight is missing";
        return false;
    }
    const uint64_t want = qmat_bytes(t->type, rows, K);
    if (want == 0 || t->bytes != want || t->shape.size() != 2 || (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows) {
        err = name + ".weight is not a [" + std::to_string(rows) + "][" + std::to_string(K) + "] matrix of a GGUF type the " +
              "products take (type " + std::to_string(t->type) + ")";
        return false;
    }
    m.rows = rows;
    m.K = K;
    m.type = t->type;
    if (!qmat_fits(m)) {
        err = name + ".weight: llama.cpp's MMQ has no tile for it on this card";
        return false;
    }
    // MMQ's tile loads may read past the last row: zeroed bytes there (a stray scale could be a NaN)
    const uint64_t past = qmat_read_past(t->type, K);
    void* p = device_buf(t->bytes + past);
    if (!p || (past && cudaMemset(static_cast<uint8_t*>(p) + t->bytes, 0, past) != cudaSuccess)) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m.w = static_cast<uint8_t*>(p);
    weight_bytes_ += t->bytes;
    max_k_ = std::max(max_k_, K);
    mats_.push_back(m);
    return true;
}

model::Result Gemma4Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "gemma4: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "gemma4: " + err};
    flags_ = req;
    cudaGetDevice(&device_);
    kv_ = req.kv == "fp8" ? KvType::F8 : KvType::F16;
    const Geometry& g = pack_.geo;
    desc_.arch = "gemma4";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.context_length = g.context_length;
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return {model::Status::Error, "gemma4: cannot open " + path};
    const int file = reads.file_fd(fd_);
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "gemma4: " + e}; };
    const int64_t E = g.n_embd, V = g.n_vocab, F = g.n_ff;

    // the head is the tied embedding (Gemma 4 ties them): the token rows are read from its blocks
    if (pack_.find("output.weight")) return fail("an untied head (output.weight): Gemma 4 packs tie it to token_embd");
    if (!mat("token_embd", V, E, reads, file, head_, err)) return fail(err);
    if (!(output_norm_ = small("output_norm.weight", (uint64_t) E, reads, file, err))) return fail(err);
    // the rotary tables of the two layer kinds, for the longest context the model takes
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    for (int kind = 0; kind < 2; ++kind) {
        const int l = (int) (std::find(g.swa.begin(), g.swa.end(), kind == 0) - g.swa.begin()) % g.n_layers;
        const LayerShape sh = g.shape(l);
        std::vector<float> lo(rope_lo_floats(sh.hd)), hi(rope_hi_floats(sh.hd, want));
        rope_tables(sh.hd, sh.rot, kind == 0 ? g.rope_base_swa : g.rope_base, want, lo.data(), hi.data());
        float* dl = (float*) device_buf(lo.size() * 4);
        float* dh = (float*) device_buf(hi.size() * 4);
        if (!dl || !dh || core::device_copy(dl, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            core::device_copy(dh, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("out of device memory for the rotary tables");
        (kind == 0 ? rope_swa_ : rope_full_) = {dl, dh};
    }

    layers_.assign((size_t) g.n_layers, LayerWeights{});
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        w.sh = g.shape(l);
        w.rope = w.sh.window > 0 ? rope_swa_ : rope_full_;
        const int64_t qd = (int64_t) w.sh.n_head * w.sh.hd, kd = (int64_t) w.sh.n_kv * w.sh.hd;
        auto S = [&](const char* suffix, uint64_t floats) { return small(b + suffix, floats, reads, file, err); };
        if (!mat(b + "attn_q", qd, E, reads, file, w.q, err) || !mat(b + "attn_k", kd, E, reads, file, w.k, err) ||
            (!w.sh.one && !mat(b + "attn_v", kd, E, reads, file, w.v, err)) ||
            !mat(b + "attn_output", E, qd, reads, file, w.o, err) || !mat(b + "ffn_gate", F, E, reads, file, w.gate, err) ||
            !mat(b + "ffn_up", F, E, reads, file, w.up, err) || !mat(b + "ffn_down", E, F, reads, file, w.down, err))
            return fail(err);
        if (w.sh.one && pack_.find(b + "attn_v.weight")) return fail(b + "attn_v.weight on a layer whose keys are its values");
        if (!(w.attn_norm = S("attn_norm.weight", (uint64_t) E)) || !(w.q_norm = S("attn_q_norm.weight", (uint64_t) w.sh.hd)) ||
            !(w.k_norm = S("attn_k_norm.weight", (uint64_t) w.sh.hd)) || !(w.post_attn = S("post_attention_norm.weight", (uint64_t) E)) ||
            !(w.ffn_norm = S("ffn_norm.weight", (uint64_t) E)) || !(w.post_ffw = S("post_ffw_norm.weight", (uint64_t) E)) ||
            !(w.scalar = S("layer_output_scale.weight", 1)))
            return fail(err);
    }

    // the assistant drafter (llama.cpp's gemma4-assistant GGUF under `assistant.`), when the pack has one and the verify
    // window drafts
    if (req.spec >= 2 && g.drafter.present) {
        const DrafterGeometry& dg = g.drafter;
        auto d = std::make_unique<DrafterWeights>();
        const int64_t DE = dg.n_embd;
        d->n_embd = dg.n_embd;
        d->n_ff = dg.n_ff;
        if (!mat("assistant.nextn.pre_projection", DE, 2 * E, reads, file, d->pre, err) ||
            !mat("assistant.nextn.post_projection", E, DE, reads, file, d->post, err) ||
            !mat("assistant.token_embd", V, DE, reads, file, d->head, err) ||
            !(d->out_norm = small("assistant.output_norm.weight", (uint64_t) DE, reads, file, err)))
            return fail(err);
        int last_swa = -1, last_full = -1;
        for (int l = 0; l < g.n_layers; ++l) (g.swa[(size_t) l] ? last_swa : last_full) = l;
        for (int l = 0; l < dg.n_layers; ++l) {
            DrafterLayer w;
            const bool sw = dg.swa[(size_t) l];
            w.source = sw ? last_swa : last_full;
            if (w.source < 0) return fail("the drafter reads a kind of layer the model does not have");
            w.sh = g.shape(w.source);
            w.sh.n_head = dg.n_head;
            // its rows sit at the anchor's position, whose keys are not cached yet: session.cpp's draft_chain reads the
            // keys up to pos - 1 as a row at pos - 1, so a window one short keeps llama.cpp's sliding mask at pos (keys
            // pos - window + 1 .. pos - 1); the ring is indexed by its capacity, not the window
            if (w.sh.window > 0) w.sh.window -= 1;
            w.rope = sw ? rope_swa_ : rope_full_;
            const std::string b = "assistant.blk." + std::to_string(l) + ".";
            const int64_t qd = (int64_t) w.sh.n_head * w.sh.hd;
            auto S = [&](const char* suffix, uint64_t floats) { return small(b + suffix, floats, reads, file, err); };
            if (!mat(b + "attn_q", qd, DE, reads, file, w.q, err) || !mat(b + "attn_output", DE, qd, reads, file, w.o, err) ||
                !mat(b + "ffn_gate", d->n_ff, DE, reads, file, w.gate, err) || !mat(b + "ffn_up", d->n_ff, DE, reads, file, w.up, err) ||
                !mat(b + "ffn_down", DE, d->n_ff, reads, file, w.down, err) ||
                !(w.attn_norm = S("attn_norm.weight", (uint64_t) DE)) || !(w.q_norm = S("attn_q_norm.weight", (uint64_t) w.sh.hd)) ||
                !(w.post_attn = S("post_attention_norm.weight", (uint64_t) DE)) || !(w.ffn_norm = S("ffn_norm.weight", (uint64_t) DE)) ||
                !(w.post_ffw = S("post_ffw_norm.weight", (uint64_t) DE)) || !(w.scalar = S("layer_output_scale.weight", 1)))
                return fail(err);
            d->layers.push_back(w);
        }
        drafter_ = std::move(d);
    }

    // the context: what the weights leave, less the card's spare
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);   // (the matrices' buffers are allocated already)
    const uint64_t spare = req.vram_reserve_mib > 0 ? (uint64_t) req.vram_reserve_mib * kMiB : kCardSpare;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    // with the KV pool a session costs nothing idle: the pool holds one of the whole context
    pooled_ = req.kv_pool;
    pool_spare_ = spare;
    // (slots past the first are made in attach while the card has room for them)
    const uint64_t need = pooled_ ? shared_bytes(g, max_k_, want, kv_, pooled_) + spare + kSessionOwn +
                                        (session_bytes(g, want, kv_) - kSessionFixed)
                                  : session_bytes(g, want, kv_) * n_sess + shared_bytes(g, max_k_, want, kv_, pooled_) + spare;
    if (need > free_b) {
        const uint64_t per = (session_bytes(g, 2, kv_) - session_bytes(g, 1, kv_)) * (pooled_ ? 1 : n_sess) +
                             shared_bytes(g, max_k_, 2, kv_, pooled_) - shared_bytes(g, max_k_, 1, kv_, pooled_);
        const uint64_t base = need - per * (uint64_t) want;
        const int64_t fits = free_b > base && per ? (int64_t) ((free_b - base) / per) : 0;
        return fail("--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) + " MiB beside the weights, " +
                    std::to_string(free_b >> 20) + " MiB are free: at most about " + std::to_string(fits) +
                    " positions fit (a smaller --max-context, --kv fp8 or a lower --max-running)");
    }
    ctx_ = want;
    basalt::log::info("basalt gemma4", "weights: %.2f GiB of GGUF blocks on the card (the tied head is the embedding); context "
                      "%lld x %llu sessions, %s KV%s",
                      (double) weight_bytes_ / (double) kGiB, (long long) ctx_, (unsigned long long) n_sess,
                      kv_ == KvType::F8 ? "fp8" : "fp16", drafter_ ? ", the assistant drafter" : "");
    return {};
}

model::Result Gemma4Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    for (const Mat& m : mats_) qmat_load(m);   // before any graph captures a product
    if (pooled_) {
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (cudaStreamCreateWithPriority(&clear_stream_, cudaStreamNonBlocking, hi) != cudaSuccess)
            return {model::Status::Error, "gemma4: cannot create a stream"};
    }
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        // with the KV pool a slot costs only its own small buffers idle: slots past the first are made while the pool keeps
        // one conversation of the whole context (running slots share it; a long conversation preempts the newest)
        if (i > 0 && pooled_ && pool_room() < least_ + position_bytes() * (uint64_t) ctx_ + rings_bytes() + kSessionOwn) {
            basalt::log::info("basalt gemma4", "%d slots of %d: the next would leave the KV pool short of one conversation of the "
                              "whole context", i, req.sessions);
            break;
        }
        std::string err;
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "gemma4: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;
    if (pooled_) {
        const uint64_t budget = pool_room(), full = least_ + position_bytes() * (uint64_t) ctx_ + rings_bytes();
        if (budget < full)
            return {model::Status::Error, "gemma4: the KV pool's " + std::to_string(budget >> 20) + " MiB do not hold one conversation of " +
                                              "the whole context (" + std::to_string(full >> 20) + " MiB); lower --max-context"};
        kv_pool_.pool.set_budget(budget);
        basalt::log::info("basalt gemma4", "KV pool: %.2f GiB for the running slots' logits (%.0f MiB each at least), rings and cells, "
                          "%lld positions in all (%.1f KiB each)", (double) budget / (double) kGiB, (double) least_ / (double) kMiB,
                          (long long) (budget / std::max<uint64_t>(position_bytes(), 1)), (double) position_bytes() / 1024.0);
    }
    return {};
}

uint64_t Gemma4Model::position_bytes() const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l]) {
            const LayerShape s = g.shape(l);
            n += (uint64_t) s.n_kv * s.hd * kv_elem_bytes(kv_) * (s.one ? 1 : 2);
        }
    return n;
}

uint64_t Gemma4Model::rings_bytes() const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (g.swa[(size_t) l]) {
            const LayerShape s = g.shape(l);
            n += ((uint64_t) s.window + kChunk) * s.n_kv * s.hd * kv_elem_bytes(kv_) * (s.one ? 1 : 2);
        }
    return n;
}

uint64_t Gemma4Model::pool_room() const {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    return free_b > pool_spare_ ? free_b - pool_spare_ : 0;
}

}  // namespace basalt::models::gemma4
