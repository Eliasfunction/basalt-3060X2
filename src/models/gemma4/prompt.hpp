// src/models/gemma4/prompt.hpp - the prompt path of Gemma 4: a read of more rows than a decode window runs in chunks of up
// to kChunk rows, each one forward over chunk-wide row buffers. The projections and the MLP are MMQ products on the int8
// tensor cores against the GGUF blocks (qmat.hpp), the attention flash style over the caches (attn_prompt); the rest are
// the decode forward's kernels over all the rows. A full layer whose keys are its values has its keys rotated once a chunk
// into an fp16 buffer the attention reads in place. A chunk leaves the caches as decode windows of the same tokens would:
// a window layer's ring holds the window and a chunk, so the chunk's keys go straight to their cells.
#pragma once

#include "basalt/models/gemma4/kernels.hpp"
#include "models/gemma4/qmat.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::gemma4 {

class Gemma4Model;
struct Geometry;

/// The prompt path's buffers, shared by the model's sessions (one read at a time), and its chunk forward.
class PromptPath {
public:
    ~PromptPath();
    bool init(const Gemma4Model& m, std::string& err);
    /// The device bytes init takes for a model of geometry `g` whose widest product reads `max_k` values, `context`
    /// positions and caches of `kv`.
    static uint64_t bytes(const Geometry& g, int64_t max_k, int64_t context, KvType kv);
    /// One chunk: `rows` (at most kChunk) tokens at positions pos0.. through every layer, their keys and values written to
    /// `caches` ([layer]); no head. Queued on `st`; `tokens` are host memory, staged before the call returns. `paced`: decode
    /// windows run beside it (PrefillRequest::beside): its layers go out a slice at a time against the step budget
    /// (model/beside.hpp), at most two slices in flight.
    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false);
    /// The stream a chunk read beside decode windows runs on (the greatest priority: the windows take what it leaves).
    cudaStream_t beside_stream() const { return beside_; }

private:
    struct Carve;
    void layout(Carve& c, const Geometry& g, int64_t context, KvType kv);

    const Gemma4Model* m_ = nullptr;
    void* base_ = nullptr;
    int32_t* io_h_ = nullptr;          // pinned: tokens [kChunk], positions [kChunk]
    cudaEvent_t staged_ = nullptr;     // the last chunk's staging read
    int32_t* io_ = nullptr;            // device: the same
    float *x_ = nullptr, *tmp_ = nullptr, *mlp_ = nullptr, *xn_ = nullptr;   // [C][E]
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *qp_ = nullptr;
    float *g_ = nullptr, *u_ = nullptr;                                       // [C][n_ff]
    void *k16_ = nullptr, *v16_ = nullptr;   // a full layer's keys (and an E4M3 cache's values) as fp16, [context][n_kv][hd]
    QScratch qs_;
    cudaEvent_t pace_[2] = {};           // a paced chunk's last two slices
    cudaStream_t beside_ = nullptr;
};

}  // namespace basalt::models::gemma4
