#pragma once
#include <algorithm>

namespace amperegen {
constexpr bool q4_compact_verify_default = true;
constexpr int q4_compact_verify_default_max_batch = 4;
// Experimental policy for the BF16 T<=8 / decode T<=16 kernels. Never change
// the sampling path or turn speculation off mid-request (the draft state must
// stay current). B=2 -> q<=4 (T<=8), B=3..4 -> q<=2 (T<=8), B=5..8 -> q<=2 (T<=16).
constexpr int q4_verify_width(int block, int batch, bool enabled, bool greedy, int max_batch = 4) {
    if (!enabled || !greedy || batch < 2 || batch > max_batch) return block;
    return std::min(block, batch == 2 ? 4 : 2);
}
constexpr int q4_prefill_limit(int chunk, int off) {
    // Also cover non-aligned offsets after a partial prefix cache hit.
    return off < 65536 ? std::min(chunk, 65536 - off) : std::min(chunk, 1024);
}
} // namespace amperegen
