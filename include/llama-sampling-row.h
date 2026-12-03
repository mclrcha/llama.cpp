#pragma once
#include "llama.h"
#ifdef __cplusplus
extern "C" {
#endif
// A borrowed view of one output. A later evaluation or state change can invalidate its pointers.
struct llama_sampling_row {
    const float * logits;
    const float * probs;
    const llama_token * ids;
    uint32_t count;
    llama_token selected;
    bool backend_candidates;
};
LLAMA_API struct llama_sampling_row llama_get_sampling_row(struct llama_context * ctx, int32_t idx);
#ifdef __cplusplus
}
#endif
