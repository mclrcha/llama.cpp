#pragma once

#include "common-context.cuh"

constexpr int GGML_CUDA_MMQ_MAX_SHARED = 4;

// Consecutive dense NVFP4 projections validated by the graph fusion pass.
void ggml_cuda_mul_mat_q_shared(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int count);
bool ggml_cuda_try_mmq_few_shared(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int count);
