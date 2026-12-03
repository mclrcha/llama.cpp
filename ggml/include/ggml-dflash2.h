#pragma once
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Causal depthwise convolution used by DFlash2. Each token supplies one extra coefficient per group and tap.
// blocks: [channels, block size, sequences], base: [channels, taps], coeffs: [groups, taps, tokens].
GGML_API struct ggml_tensor * ggml_dflash2_conv(
        struct ggml_context * ctx, struct ggml_tensor * blocks, struct ggml_tensor * base, struct ggml_tensor * coeffs);
GGML_API bool ggml_is_dflash2_conv(const struct ggml_tensor * tensor);

#ifdef __cplusplus
}
#endif
