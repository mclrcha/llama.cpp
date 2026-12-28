#pragma once
#include "common-context.cuh"

bool ggml_hip_gfx1151_prefill(ggml_backend_cuda_context & ctx,
                              const ggml_tensor *         weight,
                              const ggml_tensor *         input,
                              const ggml_tensor *         ids,
                              ggml_tensor *               dst,
                              const ggml_tensor *         weight2 = nullptr,
                              ggml_tensor *               dst2    = nullptr,
                              ggml_tensor *               fused   = nullptr);
