#pragma once

#include <cstdlib>

static inline bool ggml_hip_qwen4_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_HIP_QWEN4");
        return value && value[0] == '1' && value[1] == 0;
    }();
    return enabled;
}
