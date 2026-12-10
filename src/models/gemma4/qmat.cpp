// src/models/gemma4/qmat.cpp - see qmat.hpp.
#include "models/gemma4/qmat.hpp"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <algorithm>
#include <vector>

namespace basalt::models::gemma4 {

namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

bool qmat_supported(int type) { return bk::native_mmvq_supported(type) && mmq::supported(type); }

uint64_t qmat_bytes(int type, int64_t rows, int64_t K) {
    if (!qmat_supported(type) || rows <= 0 || K <= 0) return 0;
    const uint64_t n = mmq::matrix_bytes(type, rows, K);
    return n == bk::native_mmvq_weight_bytes(type, (int) K, (int) rows) ? n : 0;
}

uint64_t qmat_read_past(int type, int64_t K) { return mmq::read_past_bytes(type, K); }

bool qmat_fits(const Mat& m) { return mmq::fits(m.type, m.rows); }

void qmat_load(const Mat& m) { mmq::load(m.type, m.rows); }

QScratch::QScratch() = default;

QScratch::~QScratch() {
    for (void* p : {q8_, (void*) ranges_, (void*) iota_})
        if (p) cudaFree(p);
}

uint64_t QScratch::bytes(int rows, int64_t K) {
    const uint64_t q8 = std::max<uint64_t>(bk::native_q8_1_bytes((int) K, kMmvqRows), mmq::q8_bytes(rows, K));
    return q8 + (uint64_t) (2 * (rows + 1) + rows) * 4;
}

bool QScratch::init(int rows, int64_t K, std::string& err) {
    rows_ = rows;
    K_ = K;
    const size_t q8 = std::max<size_t>(bk::native_q8_1_bytes((int) K, kMmvqRows), mmq::q8_bytes(rows, K));
    std::vector<int32_t> ranges((size_t) 2 * (rows + 1)), iota((size_t) rows);
    for (int r = 0; r <= rows; ++r) ranges[(size_t) 2 * r] = 0, ranges[(size_t) 2 * r + 1] = r;
    for (int r = 0; r < rows; ++r) iota[(size_t) r] = r;
    if (cudaMalloc(&q8_, q8) != cudaSuccess || cudaMalloc((void**) &ranges_, ranges.size() * 4) != cudaSuccess ||
        cudaMalloc((void**) &iota_, iota.size() * 4) != cudaSuccess ||
        cudaMemcpy(ranges_, ranges.data(), ranges.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(iota_, iota.data(), iota.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        err = "out of device memory for the products' scratch";
        return false;
    }
    mmq_ = std::make_unique<mmq::Context>();
    return true;
}

void qmat_product(const Mat& m, const float* x, int rows, float* y, int64_t ld_y, QScratch& s, cudaStream_t st) {
    // MMVQ writes column r at y + r * rows: a call whose outputs are spaced otherwise takes MMQ
    if (rows <= kMmvqRows && (rows == 1 || ld_y == m.rows)) {
        bk::native_quantize_q8_1(x, s.q8_, (int) m.K, rows, st);
        bk::native_mmvq(m.type, m.w, s.q8_, y, (int) m.K, (int) m.rows, rows, st);
        return;
    }
    mmq::quantize(x, nullptr, s.q8_, m.type, m.K, m.K, rows, st);
    mmq::Product p;
    p.w = m.w;
    p.type = m.type;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.expert_bytes = mmq::matrix_bytes(m.type, m.rows, m.K);
    p.n = 1;
    p.xq = s.q8_;
    p.bounds = s.ranges_ + 2 * rows;
    p.ids = s.iota_;
    p.total_rows = rows;
    p.max_rows = rows;
    p.dst = y;
    p.ld_dst = ld_y;
    s.mmq_->run(p, st);
}

}  // namespace basalt::models::gemma4
