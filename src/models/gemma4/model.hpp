// src/models/gemma4/model.hpp - a loaded Gemma 4 pack (the dense 31B, text): every weight on the main card in its GGUF
// blocks (qmat.hpp), the token embedding read from the tied head's blocks, the context sized from what they leave.
#pragma once

#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/gemma4/kernels.hpp"
#include "models/gemma4/pack.hpp"
#include "models/gemma4/qmat.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::gemma4 {

constexpr int64_t kDefaultContext = 8192;
/// Rows of a prompt chunk (prompt.hpp): a window layer's ring holds its window and a chunk.
constexpr int kChunk = 2048;

struct LayerWeights {
    LayerShape sh;
    RopeTab rope;                         ///< the layer kind's rotary tables
    const float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *post_attn = nullptr;
    const float *ffn_norm = nullptr, *post_ffw = nullptr, *scalar = nullptr;
    Mat q, k, v, o, gate, up, down;       ///< v empty on a layer whose keys are its values
};

/// One layer of the assistant drafter: its queries read the keys and values of the model's last layer of its kind
/// (`source`), at the anchor's position.
struct DrafterLayer {
    LayerShape sh;
    int source = 0;
    RopeTab rope;
    const float *attn_norm = nullptr, *q_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
    const float* scalar = nullptr;
    Mat q, o, gate, up, down;
};

/// Google's assistant drafter (gemma4.assistant.*): [the anchor's embedding | the model's last normed state] projected
/// to its width, its layers, its head over the vocabulary, and the state it hands its next step.
struct DrafterWeights {
    int n_embd = 0;
    int64_t n_ff = 0;
    Mat pre, post, head;
    const float* out_norm = nullptr;
    std::vector<DrafterLayer> layers;
};

class PromptPath;

class Gemma4Model final : public model::LoadedModel {
public:
    Gemma4Model();
    ~Gemma4Model() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    /// The tied head [n_vocab][n_embd] in its GGUF blocks; the token embedding is its rows (times the embedding scale).
    const Mat& head() const { return head_; }
    const float* output_norm() const { return output_norm_; }
    int64_t n_ff() const { return pack_.geo.n_ff; }
    /// The widest K of any product (the scratch's rows).
    int64_t max_k() const { return max_k_; }
    KvType kv_type() const { return kv_; }
    int device() const { return device_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    const model::LoadRequest& flags() const { return flags_; }
    /// The assistant drafter; null without one in the pack or with --spec below 2.
    const DrafterWeights* drafter() const { return drafter_.get(); }
    /// What the sessions share (session.cpp's Shared): made by the first, gone with the last.
    std::weak_ptr<void>& shared() { return shared_; }
    /// A pack served on one card backs every session from a KV pool (model/adapter.hpp kv_back): its full layers' cells as
    /// its conversation grows, its rings and logits while it holds one.
    bool pooled() const { return pooled_; }
    /// The rows of a batch window.
    int window_rows() const { return kBatchRows; }
    core::SharedKvPool& kv_pool() { return kv_pool_; }
    cudaStream_t clear_stream() const { return clear_stream_; }   ///< new pool pages are cleared here (the greatest priority)
    /// What a running session takes from the pool at least (set by each session made).
    void set_least(uint64_t bytes) { least_ = bytes; }
    /// The full layers' bytes of one position.
    uint64_t position_bytes() const;
    /// One conversation's window rings, whole (the KV pool maps them as far as the conversation reaches).
    uint64_t rings_bytes() const;

private:
    bool pooled_ = false;
    core::SharedKvPool kv_pool_;
    cudaStream_t clear_stream_ = nullptr;
    uint64_t least_ = 0, pool_spare_ = 0;
    uint64_t pool_room() const;   ///< the device memory the pool may take now
    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    /// A [rows][K] matrix in any GGUF type the products take; its bytes added to weight_bytes_.
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err);
    void* device_buf(uint64_t bytes);

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    std::vector<void*> dev_;                 ///< every device allocation, freed with the model
    std::vector<Mat> mats_;                  ///< every matrix (MMQ readies its kernels for each before a graph runs)
    Mat head_;
    float* output_norm_ = nullptr;
    RopeTab rope_swa_, rope_full_;
    int64_t max_k_ = 0;
    uint64_t weight_bytes_ = 0;              ///< the card's matrix bytes
    KvType kv_ = KvType::F16;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    std::weak_ptr<void> shared_;
    std::unique_ptr<DrafterWeights> drafter_;
};

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(Gemma4Model& model, std::string& err);

/// The device bytes a session takes for `context` positions: its caches (a window layer's ring of the window and a
/// chunk's rows, a full layer's cells), its logits and graphs.
uint64_t session_bytes(const Geometry& g, int64_t context, KvType kv);
/// The device bytes every session shares once on the card: the forward's scratch and the prompt path's.
uint64_t shared_bytes(const Geometry& g, int64_t max_k, int64_t context, KvType kv, bool pooled);

}  // namespace basalt::models::gemma4
