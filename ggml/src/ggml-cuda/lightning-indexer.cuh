#include "common-context.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
#if defined(GGML_USE_HIP)
void ggml_cuda_lightning_indexer_gather(ggml_backend_cuda_context & ctx, const ggml_tensor * rows, ggml_tensor * dst);
#endif
