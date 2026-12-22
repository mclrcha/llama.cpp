#pragma once

#include "common-context.cuh"
#include "common-math.cuh"
#include "convert.cuh"

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#if defined(GGML_USE_HIP)
void ggml_cuda_op_rms_norm_scale_128(ggml_backend_cuda_context & ctx, const ggml_tensor * norm, ggml_tensor * dst);
#endif

#if defined(GGML_USE_HIP)
void ggml_cuda_op_rms_norm_scale_pair_128(ggml_backend_cuda_context & ctx,
        const ggml_tensor * norm_a, ggml_tensor * dst_a, const ggml_tensor * norm_b, ggml_tensor * dst_b);
#endif

#if defined(GGML_USE_HIP)
void ggml_cuda_op_residual_rms(ggml_backend_cuda_context & ctx, ggml_tensor * add,
                             const ggml_tensor * norm, const ggml_tensor * weight, ggml_tensor * dst,
                             const ggml_tensor * first, const ggml_tensor * gated_mul, void * quantized = nullptr,
                             void * mmq_d4 = nullptr, void * mmq_ds4 = nullptr,
                             const ggml_tensor * moe_experts = nullptr, const ggml_tensor * moe_weights = nullptr, void * f16 = nullptr);
#endif

#if defined(GGML_USE_HIP)
void ggml_cuda_op_rms_norm_gate_128(ggml_backend_cuda_context & ctx, const ggml_tensor * norm,
        const ggml_tensor * weight, const ggml_tensor * gate, ggml_tensor * dst, void * quantized = nullptr);
#endif

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);
