#include "common-context.cuh"

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#ifdef GGML_USE_HIP
bool ggml_hip_top_k_rows_pair(ggml_backend_cuda_context & ctx, ggml_tensor * rows, ggml_tensor * mask);
#endif
