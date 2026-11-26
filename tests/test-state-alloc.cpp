#include "common.h"

#include <cinttypes>
#include <cstdio>
#include <limits>
#include <new>

#if defined(__linux__) && SIZE_MAX > UINT32_MAX
// Check the mapping before touching it, so an undersized allocation fails without a crash.
static bool covers_allocation(void * ptr, size_t size) {
    FILE * maps = fopen("/proc/self/maps", "r");
    GGML_ASSERT(maps != nullptr);
    const uintptr_t begin = reinterpret_cast<uintptr_t>(ptr);
    char line[1024];
    bool covered = false;
    while (fgets(line, sizeof(line), maps)) {
        uintptr_t lo, hi;
        char perms[5] = {};
        if (sscanf(line, "%" SCNxPTR "-%" SCNxPTR " %4s", &lo, &hi, perms) == 3 &&
                lo <= begin && begin < hi && perms[0] == 'r' && perms[1] == 'w') {
            covered = size <= hi - begin;
            if (!covered) {
                fprintf(stderr, "requested %zu bytes, writable mapping has only %zu bytes\n", size, size_t(hi - begin));
            }
            break;
        }
    }
    fclose(maps);
    return covered;
}
#endif

int main() {
    common_state_bytes small(1024);
    small.front() = 17;
    small.back() = 31;
    GGML_ASSERT(small.front() == 17 && small.back() == 31);

#if defined(__linux__) && SIZE_MAX > UINT32_MAX
    const size_t four_gib = size_t(1) << 32;
    bool ok = true;
    for (size_t size : { size_t(4) << 20, four_gib - (size_t(2) << 20), four_gib, four_gib + 17, 2 * four_gib + 17 }) {
        try {
            // The allocator does not initialize bytes; only touch a few pages of each large mapping.
            common_state_bytes state(size);
            if (!covers_allocation(state.data(), size)) {
                ok = false;
                continue;
            }
            state.front() = 17;
            state.at(size - 1) = 31;
            if (size > four_gib) {
                state[four_gib] = 47;
                GGML_ASSERT(state[four_gib] == 47);
            }
            GGML_ASSERT(state.front() == 17 && state.back() == 31);
            printf("allocation %zu bytes: OK\n", size);
        } catch (const std::bad_alloc &) {
            fprintf(stderr, "allocation %zu bytes unexpectedly failed\n", size);
            ok = false;
        }
    }
    try {
        const size_t size = std::numeric_limits<size_t>::max();
        void * ptr = common_state_alloc(size);
        common_state_free(ptr, size);
        fprintf(stderr, "overflowing allocation unexpectedly succeeded\n");
        ok = false;
    } catch (const std::bad_alloc &) {
        printf("overflowing allocation rejected: OK\n");
    }
    return ok ? 0 : 1;
#else
    printf("large mmap allocation tests require 64-bit Linux\n");
    return 0;
#endif
}
