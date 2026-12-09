#include "common.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/q5k_head.hpp"
#include "basalt/kernels/pdl.hpp"
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <set>
#include <string>
#include <tuple>

namespace basalt::core::verify_detail {

// one stderr line per distinct fast-path fallback (what, a, b)
void note_fallback(const char* what, int a, int b) {
    static std::mutex mu;
    static std::set<std::tuple<std::string, int, int>> seen;
    std::lock_guard<std::mutex> lk(mu);
    if (seen.insert({what, a, b}).second)
        basalt::log::warn("basalt verify", "fallback: %s (types %d / %d)", what, a, b);
}
// BASALT_Q5K_DENSE=0 keeps Q5_K projections on native_mmvq's one-row blocks
bool q5k_dense_on() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_Q5K_DENSE");
        return !(e != nullptr && e[0] == '0');
    }();
    return on;
}
// a dense projection of the window: dense_tc where dense_tc_mask has the projection's bit and the type, else
// native_mmvq (either one for every window width, so a column's value never depends on T).  A 2048-wide model also
// takes the GDN z and the QSA k/v projections on dense_tc: its batch windows run them faster there.
void dense_proj(int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s) {
    const int mask = kernels::dense_tc_mask() | (n_in == 2048 ? 2 | 32 : 0);
    if ((mask & bit) && kernels::dense_tc_supported(type, n_in, n_out, w) &&
        kernels::dense_tc_type_on(type))
        kernels::dense_tc(type, w, xq, y, n_in, n_out, n, s);
    else if (type == 13 && n <= 8 && q5k_dense_on() && kernels::q5k_head_supported(n_in, n)) {
        // Q5_K rows in one resident wave of warps (the head's kernel): native_mmvq's bits, without a block a row
        kernels::q5k_head_mmvq(w, xq, y, n_in, n_out, n, s);
    } else {
        if (mask & bit) note_fallback("dense_tc projection on native_mmvq", bit, type);
        kernels::native_mmvq(type, w, xq, y, n_in, n_out, n, s);
    }
}

// Memory bandwidth of a card from its attributes, bytes per second.
double card_bandwidth(int dev) {
    int khz = 0, bits = 0;
    if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, dev) != cudaSuccess) {
        cudaGetLastError();
        return 0.0;
    }
    return 2.0 * khz * 1e3 * bits / 8.0;
}

}  // namespace basalt::core::verify_detail
