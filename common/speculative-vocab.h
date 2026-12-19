#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <istream>
#include <iterator>
#include <vector>

// Bounded history plus a low-ID prefix or a ranked list of tokens.
struct common_speculative_vocab {
    int32_t n_vocab = 0;
    int32_t capacity = 0;
    std::deque<int32_t> recent;

    void configure(int32_t vocab, int32_t count) {
        n_vocab = vocab;
        capacity = count >= 16 && count < vocab ? count : 0;
        recent.clear();
        core.clear();
        fallback.clear();
        in_core.clear();
    }

    // The first integer identifies the vocabulary size. Read only the requested prefix of the ranking.
    bool load_ranking(std::istream & input, int32_t vocab, int32_t count) {
        int32_t size;
        if (count < 16 || count >= vocab || !(input >> size) || size != vocab) {
            return false;
        }
        std::vector<int32_t> ids(count);
        std::vector<uint8_t> seen(vocab, 0);
        for (auto & id : ids) {
            if (!(input >> id) || id < 0 || id >= vocab || seen[id]) {
                return false;
            }
            seen[id] = 1;
        }
        configure(vocab, count);
        // Keep a small tail for names and other tokens seen in the current request.
        const int32_t tail = std::min<int32_t>(512, count/4);
        core.assign(ids.begin(), ids.end() - tail);
        fallback.assign(ids.end() - tail, ids.end());
        std::sort(core.begin(), core.end());
        for (int32_t id : fallback) {
            seen[id] = 0;
        }
        in_core.swap(seen);
        return true;
    }

    void observe(int32_t id) {
        if (capacity == 0 || id < 0 || id >= n_vocab) {
            return;
        }
        recent.push_back(id);
        if (recent.size() > 3072) {
            recent.pop_front();
        }
    }

    std::vector<int32_t> select(const int32_t * priority, size_t n_priority) const {
        if (capacity == 0) {
            return {};
        }
        if (!core.empty()) {
            return select_ranked(priority, n_priority);
        }
        std::vector<uint8_t> seen(n_vocab, 0);
        int32_t selected = 0;
        const auto add = [&](int32_t id) {
            if (id >= 0 && id < n_vocab && !seen[id] && selected < capacity) {
                seen[id] = 1;
                ++selected;
            }
        };
        for (size_t i = 0; i < n_priority; ++i) {
            add(priority[i]);
        }
        for (int32_t i = 0; i < capacity/2; ++i) {
            add(i);
        }
        for (auto it = recent.rbegin(); it != recent.rend(); ++it) {
            add(*it);
        }
        for (int32_t i = 0; selected < capacity; ++i) {
            add(i);
        }
        std::vector<int32_t> ids;
        ids.reserve(capacity);
        // Emit in token-ID order directly; sorting tens of thousands of rows every draft round
        // can erase the savings from the smaller head.
        for (int32_t i = 0; i < n_vocab && ids.size() < size_t(capacity); ++i) {
            if (seen[i]) { ids.push_back(i); }
        }
        return ids;
    }

private:
    std::vector<int32_t> core;
    std::vector<int32_t> fallback;
    std::vector<uint8_t> in_core;

    std::vector<int32_t> select_ranked(const int32_t * priority, size_t n_priority) const {
        auto seen = in_core;
        std::vector<int32_t> extra;
        extra.reserve(fallback.size());
        const auto add = [&](int32_t id) {
            if (id >= 0 && id < n_vocab && !seen[id] && extra.size() < fallback.size()) {
                seen[id] = 1;
                extra.push_back(id);
            }
        };
        for (size_t i = 0; i < n_priority; ++i) {
            add(priority[i]);
        }
        for (auto it = recent.rbegin(); it != recent.rend() && extra.size() < fallback.size(); ++it) {
            add(*it);
        }
        for (int32_t id : fallback) {
            add(id);
        }
        std::sort(extra.begin(), extra.end());
        std::vector<int32_t> ids;
        ids.reserve(capacity);
        std::merge(core.begin(), core.end(), extra.begin(), extra.end(), std::back_inserter(ids));
        return ids;
    }
};
