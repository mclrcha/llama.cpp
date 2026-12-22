#pragma once

#include "llama.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <vector>

// Only discard tokens that cannot enter top-k after the upcoming suppressions.
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>

static inline bool append_top_k_candidates(const float * logits, int i, unsigned keep, std::vector<llama_token_data> & cur) {
    for (unsigned m = keep; m; m &= m - 1) {
        const int id = i + __builtin_ctz(m);
        if (!(logits[id] < INFINITY)) {
            return false;
        }
        cur.push_back({id, logits[id], 0.0f});
    }
    return true;
}

__attribute__((target("avx512f")))
static int collect_top_k_avx512(const float * logits, int i, int count, float cutoff, std::vector<llama_token_data> & cur) {
    const __m512 threshold = _mm512_set1_ps(cutoff);
    for (; i <= count - 16; i += 16) {
        const auto values = _mm512_loadu_ps(logits + i);
        const unsigned keep = _mm512_cmp_ps_mask(values, threshold, _CMP_NLT_UQ);
        if (keep && !append_top_k_candidates(logits, i, keep, cur)) {
            return -1;
        }
    }
    return i;
}

__attribute__((target("avx2")))
static int collect_top_k_avx2(const float * logits, int i, int count, float cutoff, std::vector<llama_token_data> & cur) {
    const __m256 threshold = _mm256_set1_ps(cutoff);
    for (; i <= count - 8; i += 8) {
        const auto values = _mm256_loadu_ps(logits + i);
        const unsigned keep = _mm256_movemask_ps(_mm256_cmp_ps(values, threshold, _CMP_NLT_UQ));
        if (keep && !append_top_k_candidates(logits, i, keep, cur)) {
            return -1;
        }
    }
    return i;
}

__attribute__((target("avx2")))
static bool collect_top_k_candidates(const float * logits, int count, int rank, std::vector<llama_token_data> & cur,
                                     bool allow_avx512 = true) {
    constexpr int prefix = 2048;
    if (count < 4*prefix || rank <= 0 || rank >= prefix) {
        return false;
    }
    std::array<float, prefix> scores;
    std::copy_n(logits, prefix, scores.begin());
    // Positive infinity followed by a suppression would produce a NaN.
    if (std::any_of(scores.begin(), scores.end(), [](float v) { return !(v < INFINITY); })) {
        return false;
    }
    std::nth_element(scores.begin(), scores.begin() + rank - 1, scores.end(), std::greater<float>());
    cur.resize(prefix);
    for (int i = 0; i < prefix; ++i) {
        cur[i] = {i, logits[i], 0.0f};
    }
    const auto collect_blocks = allow_avx512 && __builtin_cpu_supports("avx512f")
            ? collect_top_k_avx512 : collect_top_k_avx2;
    int i = prefix;
    if (count >= 32768) {
        i = collect_blocks(logits, i, 8192, scores[rank - 1], cur);
        if (i < 0) {
            return false;
        }
        // Keep the first rank scores, then raise the bound using only candidates
        // already seen. Never reorder or remove earlier entries (including ties).
        const int extra = std::min(int(cur.size()) - prefix, prefix - rank);
        for (int j = 0; j < extra; ++j) {
            scores[rank + j] = cur[prefix + j].logit;
        }
        if (extra > 0) {
            std::nth_element(scores.begin(), scores.begin() + rank - 1, scores.begin() + rank + extra, std::greater<float>());
        }
    }
    const float cutoff = scores[rank - 1];
    i = collect_blocks(logits, i, count, cutoff, cur);
    if (i < 0) {
        return false;
    }
    for (; i < count; ++i) {
        if (!(logits[i] < INFINITY)) {
            return false;
        }
        if (logits[i] >= cutoff) {
            cur.push_back({i, logits[i], 0.0f});
        }
    }
    return true;
}
#endif
