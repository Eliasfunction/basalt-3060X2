// src/models/gemma4/qmat.hpp - Gemma 4's weight products on GGUF blocks, for cards without FP8/FP4 block-scaled tensor
// cores (sm_89): every matrix stays as the GGUF stores it (Q4_K, Q6_K, Q8_0, ...), its input rows are rounded to q8_1 and
// the product runs on llama.cpp's int8 kernels: MMVQ for up to kMmvqRows rows (a decode window of one conversation, a
// drafter step), MMQ on the int8 tensor cores above that (batch windows, prompt chunks).
//
// A row's result depends on the path its call took (MMVQ and MMQ sum in different orders): a window's rows match plain
// decoding's only when both run the same path. Within one path a row does not depend on the rows beside it.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace basalt::prefill::mmq {
class Context;
}

namespace basalt::models::gemma4 {

constexpr int kMmvqRows = 8;   ///< the most rows a call takes on MMVQ (its widest column table)

/// A projection [rows][K] in GGUF blocks of ggml type `type` (row-major, K the reduction).
struct Mat {
    const uint8_t* w = nullptr;
    int64_t rows = 0, K = 0;
    int type = -1;
};

/// The GGUF types the products take.
bool qmat_supported(int type);
/// Bytes of a [rows][K] matrix of `type`; 0 when the type is not supported or K is not whole blocks.
uint64_t qmat_bytes(int type, int64_t rows, int64_t K);
/// Bytes MMQ may read past a matrix's end (allocated and zeroed after it).
uint64_t qmat_read_past(int type, int64_t K);
/// MMQ has a tile for this matrix on the current card.
bool qmat_fits(const Mat& m);
/// Readies MMQ's kernels for the matrix: before a graph captures a product of it.
void qmat_load(const Mat& m);

/// The products' scratch for one stream: an input's q8_1 rows, MMQ's row ranges and launch context.
class QScratch {
public:
    QScratch();
    ~QScratch();
    QScratch(const QScratch&) = delete;
    QScratch& operator=(const QScratch&) = delete;
    /// For calls of up to `rows` rows of up to `K` values.
    bool init(int rows, int64_t K, std::string& err);
    /// The device bytes init takes.
    static uint64_t bytes(int rows, int64_t K);

private:
    friend void qmat_product(const Mat&, const float*, int, float*, int64_t, QScratch&, cudaStream_t);
    void* q8_ = nullptr;
    int32_t* ranges_ = nullptr;   // [2r] = 0, [2r + 1] = r: the bounds of an r-row MMQ call
    int32_t* iota_ = nullptr;     // [r] = r: its destination rows
    int rows_ = 0;
    int64_t K_ = 0;
    std::unique_ptr<prefill::mmq::Context> mmq_;
};

/// y[r * ld_y + i] = sum_k W[i][k] x[r * m.K + k] for r < rows (x contiguous rows of m.K floats), queued on `st`.
void qmat_product(const Mat& m, const float* x, int rows, float* y, int64_t ld_y, QScratch& s, cudaStream_t st);

}  // namespace basalt::models::gemma4
