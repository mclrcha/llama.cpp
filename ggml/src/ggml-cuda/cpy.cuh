#include "common-context.cuh"

#define CUDA_CPY_BLOCK_SIZE 64

bool ggml_cuda_cpy_nvfp4_supported(const ggml_tensor * src, const ggml_tensor * dst);

void ggml_cuda_cpy(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1);

void ggml_cuda_dup(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
