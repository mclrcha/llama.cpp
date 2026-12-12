#pragma once

struct ggml_cuda_mm_id_tile_spec {
    int32_t expert;
    int32_t col_low;
    int32_t col_high;

    int32_t padding;
};
static_assert(sizeof(ggml_cuda_mm_id_tile_spec) == 16, "bad ggml_cuda_mm_id_tile_spec size");

// Sorted indices are nonnegative. Other inputs can use -1 to skip expert slots.
static inline bool ggml_cuda_mm_ids_nonnegative(const ggml_tensor * ids) {
    const ggml_tensor * source = ids->view_src ? ids->view_src : ids;
    return source->op == GGML_OP_ARGSORT || source->op == GGML_OP_TOP_K;
}

void ggml_cuda_launch_mm_ids_helper(
        const ggml_tensor * ids_tensor,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        float * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream);
