#pragma once
#include <algorithm>

namespace amperegen {
// Experimental policy for the BF16 T<=8 kernels. Never change the sampling
// path or turn speculation off mid-request (the draft state must stay current).
constexpr int q4_verify_width(int block, int batch, bool enabled, bool greedy) {
    if (!enabled || !greedy || batch < 2 || batch > 4) return block;
    return std::min(block, batch == 2 ? 4 : 2);
}
constexpr int q4_prefill_limit(int chunk, int off) {
    // Also cover non-aligned offsets after a partial prefix cache hit.
    return off < 65536 ? std::min(chunk, 65536 - off) : std::min(chunk, 1024);
}
} // namespace amperegen
