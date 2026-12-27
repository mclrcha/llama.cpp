#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

template <bool saved_sum = false>
static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_TQ1_0:   return vec_dot_tq1_0_q8_1;
        case GGML_TYPE_TQ2_0:   return vec_dot_tq2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1<saved_sum>;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1<saved_sum>;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ1_0:   return VDR_TQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_0:   return VDR_TQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5, // RDNA3.5 and RDNA4_M: default parameters
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        if (small_k) {
            return type == GGML_TYPE_Q4_K ? 4 : 1;
        }
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_TQ1_0:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                if (table_id == MMVQ_PARAMETERS_TURING && (type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0)) {
                    return 4;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    // RDNA4, 2..4 columns: two rows per wave reuse the loaded activations. Each row keeps its lane mapping and sum
    // order, so results are bit-identical (build with -DGGML_HIP_MMVQ_RDNA4_ROWS=1 for the previous kernel).
#ifndef GGML_HIP_MMVQ_RDNA4_ROWS
#define GGML_HIP_MMVQ_RDNA4_ROWS 2
#endif
    if (table_id == MMVQ_PARAMETERS_RDNA4 && !small_k && ncols_dst >= 2 && ncols_dst <= 4) {
        return GGML_HIP_MMVQ_RDNA4_ROWS;
    }
    // 5..8 columns (speculative verify of longer drafts): one row per wave reloaded 8 activation columns per weight row
    // and was L2 bound; same bit-identical row sharing (-DGGML_HIP_MMVQ_RDNA4_ROWS_WIDE=1 for the previous kernel).
#ifndef GGML_HIP_MMVQ_RDNA4_ROWS_WIDE
#define GGML_HIP_MMVQ_RDNA4_ROWS_WIDE 2
#endif
    if (table_id == MMVQ_PARAMETERS_RDNA4 && !small_k && ncols_dst >= 5 && ncols_dst <= 8) {
        return GGML_HIP_MMVQ_RDNA4_ROWS_WIDE;
    }
    return 1;
}

// The weights and outputs of MUL_MATs on one src1; matrix m owns the row blocks [m > 0 ? block_end[m - 1] : 0, block_end[m]).
struct mmvq_group_args {
    const void * x[MMVQ_MAX_GROUP_SIZE];
    float      * dst[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_row_x[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_col_dst[MMVQ_MAX_GROUP_SIZE]; // The row count dst->ne[0], also the column stride as dst is contiguous.
    uint32_t     block_end[MMVQ_MAX_GROUP_SIZE];
    int          n;
};

// The group args from the parameter pack of a group mul_mat_vec_q.
static __device__ __forceinline__ const mmvq_group_args & mmvq_group(const mmvq_group_args & group) {
    return group;
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
// For a group launch, group holds the mmvq_group_args (one weight type, 2D src1, F32 dst, no fusion, ids, channels or samples), otherwise it is empty.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, bool saved_sum = false, typename... group_t>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, group_t... group) {
    constexpr bool is_group = sizeof...(group_t) > 0;
    static_assert(sizeof...(group_t) <= 1 && !(is_group && has_fusion), "MMVQ groups take one mmvq_group_args and no fusion");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ == GGML_CUDA_CC_GB10)
    // groups only run with Volta+ device code other than cc 12.1 (ggml_cuda_mul_mat_vec_q_group_supported), so the other archs get a stub
    if constexpr (is_group) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ == GGML_CUDA_CC_GB10)

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr; // of type type_dst

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda<saved_sum>(type);

    // in a group, find this block's matrix m, its first block and its row stride
    uint32_t block0 = 0;
    [[maybe_unused]] uint32_t group_stride_row_x = 0;
    if constexpr (is_group) {
        const mmvq_group_args & args = mmvq_group(group...);
        int m = 0;
        while (m < args.n - 1 && blockIdx.x >= args.block_end[m]) {
            ++m;
        }
        block0             = m > 0 ? args.block_end[m - 1] : 0;
        vx                 = args.x[m];
        dst                = args.dst[m];
        stride_col_dst     = args.stride_col_dst[m];
        nrows_dst          = args.stride_col_dst[m];
        group_stride_row_x = args.stride_row_x[m];
        ids                = nullptr; // groups have no ids, so the ids branch below compiles out
    }

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*(blockIdx.x - block0);
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    // rows past the end of a group matrix read its last row, their results are not written
    int row_offset[rows_per_cuda_block];
    if constexpr (is_group) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            row_offset[i] = min(row0 + i, int(stride_col_dst) - 1) * int(group_stride_row_x);
        }
    }

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
                const int64_t i_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[i_dst] = 0.0f;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[i_dst] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        break;
                    default:
                        __trap(); // the host code allows F32 and BF16 results only
                }
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }
    // zero in a group, so the compiler drops the src1 channel term and the sample terms
    if constexpr (is_group) {
        channel_y  = 0;
        sample_dst = 0;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                // an F32 bias, or a BF16 one of a BF16 result
                if (fusion.x_bias_type == GGML_TYPE_BF16) {
                    const nv_bfloat16 * x_bias_bf16 = (const nv_bfloat16 *) fusion.x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = ggml_cuda_cast<float>(x_bias_bf16[j * stride_col_dst + threadIdx.x]);
                    }
                } else {
                    x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                    }
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

#if defined(RDNA4)
#pragma unroll 2
#endif
    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], (is_group ? row_offset[i] : kbx_offset + i*stride_row_x) + kbx, kqs);
                if constexpr (has_fusion && !small_k) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    // With several rows per block (small_k), it is faster to read the gate weights in a separate loop
    if constexpr (has_fusion && small_k) {
        if (use_gate) {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }

                tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }

                if (threadIdx.x == uint32_t(i) && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                    float result = tmp[j][i];
                    if constexpr (has_fusion) {
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            result *= x_scales;
                        }
                        result += x_biases[j];
                        if (use_gate) {
                            float gate_value = tmp_gate[j][i];
                            if constexpr (type == GGML_TYPE_NVFP4) {
                                gate_value *= gate_scales;
                            }
                            gate_value += gate_biases[j];
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                    break;
                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }

#if defined(GGML_USE_HIP)
    if constexpr (has_fusion && ncols_dst == 1 && warp_size == QK8_1) {
        static_assert(QK8_1 % rows_per_cuda_block == 0, "a block must not straddle Q8_1 groups");
        if (fusion.q8_out) {
            // The last block to finish a group of QK8_1 outputs quantizes it, with the lane mapping and reductions of
            // quantize_q8_1. Requires contiguous output rows that are a multiple of QK8_1 per channel.
            const uint32_t out0  = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;
            const uint32_t group = out0 / QK8_1;
            unsigned int * counter = fusion.q8_counters + group;
            __threadfence();
            unsigned int prev = 0;
            if (threadIdx.x == 0) {
                prev = atomicAdd(counter, rows_per_cuda_block);
            }
            prev = __shfl(prev, 0, warp_size);
            if (prev + rows_per_cuda_block == QK8_1) {
                __threadfence();
                const float xi = ((const volatile float *) dst_ptr)[group*QK8_1 + threadIdx.x];
                const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
                const float sum  = warp_reduce_sum<QK8_1>(xi);
                const float d = amax / 127.0f;
                const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
                block_q8_1 * y = (block_q8_1 *) fusion.q8_out + group;
                y->qs[threadIdx.x] = q;
                if (threadIdx.x == 0) {
                    y->ds = make_half2(d, sum);
                    *counter = 0;
                }
            }
        }
    }
#endif // defined(GGML_USE_HIP)

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

#if defined(GGML_USE_HIP)
// Called by a converged warp after it wrote `count` contiguous outputs starting at flat index out0 (same group).
// When a wave has written this row for all nt tokens, one counter covers
// the whole batch. The last writer packs the rows in quantize_q8_1 order.
template <int nt = 1>
static __device__ __forceinline__ void mmvq_q8_out_group(
        const float * dst, void * q8_out, unsigned int * counters, const uint32_t out0,
        const unsigned int count, const int stride = 0) {
    const int lane = threadIdx.x;
    const uint32_t group = out0 / QK8_1;
    __threadfence();
    unsigned int prev = 0;
    if (lane == 0) {
        prev = atomicAdd(counters + group, count);
    }
    prev = __shfl(prev, 0, QK8_1);
    if (prev + count != QK8_1) {
        return;
    }
    __threadfence();
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        const int offset = group + t*stride/QK8_1;
        const float xi = ((const volatile float *) dst)[offset*QK8_1 + lane];
        const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
        const float sum  = warp_reduce_sum<QK8_1>(xi);
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        block_q8_1 * y = (block_q8_1 *) q8_out + offset;
        y->qs[lane] = q;
        if (lane == 0) {
            y->ds = make_half2(d, sum);
        }
    }
    if (lane == 0) {
        counters[group] = 0;
    }
}
#endif // defined(GGML_USE_HIP)

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// This kernel has few compiled configurations, so the type of dst is a template parameter.
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    uint32_t xrow   = blockIdx.x;
    uint32_t expert = blockIdx.y;
#if defined(RDNA4)
    if constexpr (!has_fusion && (type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) && c_rows_per_block == 2 && type_dst == GGML_TYPE_F32) {
        if (gridDim.y == 8 && gridDim.x == 1024 && ncols_x == 512 && nrows_x == 2048) {
            // Interleave eight row blocks per rank so tokens that select the
            // same expert at different ranks can reuse the same cache lines.
            expert = (blockIdx.x >> 3) & 7;
            xrow   = blockIdx.y*128 + (blockIdx.x/64)*8 + (blockIdx.x & 7);
        }
    }
#endif
    const int row0 = c_rows_per_block*xrow;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : expert;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

#if defined(GGML_USE_HIP)
    if constexpr (has_fusion && type_dst == GGML_TYPE_F32 && warp_size == QK8_1) {
        static_assert(QK8_1 % c_rows_per_block == 0, "a block must not straddle Q8_1 groups");
        if (fusion.q8_out) {
            mmvq_q8_out_group(dst_ptr, fusion.q8_out, fusion.q8_counters,
                channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0, c_rows_per_block);
        }
    }
#endif // defined(GGML_USE_HIP)

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

static bool mmvq_has_fusion(const ggml_cuda_mm_fusion_args_device & fusion) {
    return fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
           fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = mmvq_has_fusion(fusion);

    const auto launch = [&](auto kernel, auto * dst_d) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    };

    switch (type_dst) {
        case GGML_TYPE_F32:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_F32>, (float *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_F32>, (float *) dst);
            }
            break;
        case GGML_TYPE_BF16:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// The small_k and halve_iters flags of the ncols_dst == 1 kernel, halve_iters not yet masked by can_halve_iters.
template <ggml_type type>
static std::pair<bool, bool> mmvq_flags_ncols_dst_1(const int cc, const mmvq_parameter_table_id table_id, const int warp_size, const int ncols_x,
        const bool has_ids) {
    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&] {
        if (table_id == MMVQ_PARAMETERS_RDNA4 &&
                ncols_x <= (type == GGML_TYPE_Q4_K ? 2048 : 1024)) {
            switch (type) {
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_Q8_0:
                    return true;
                default:
                    break;
            }
        }
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration.
        const int  nwarps = calc_nwarps(type, 1, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if (std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end() ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    const bool small_k = should_use_small_k();
    return {small_k, !small_k && should_halve_iters()};
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    const bool has_fusion = mmvq_has_fusion(fusion);
    GGML_ASSERT((ncols_dst == 1 || !has_fusion) && "fusion only supported for ncols_dst=1");

    // Avoid compiling a second GB10 kernel for types whose block width does not change.
    static constexpr bool can_halve_iters =
        calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10, false, true) != calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10);
    const auto flags = ncols_dst == 1 ? mmvq_flags_ncols_dst_1<type>(cc, table_id, warp_size, ncols_x, has_ids) : std::pair<bool, bool>{};
    const bool small_k     = flags.first;
    const bool halve_iters = can_halve_iters && flags.second;

    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb    = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const bool shared_expert = ncols_dst == 1 && fusion.shared_up != nullptr;
    const dim3 block_nums((int64_t(nrows_x) + rpb - 1) / rpb, nchannels_dst + shared_expert, nsamples_dst);
    const dim3 block_dims(warp_size, nwarps);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);

    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
    };

    const auto dispatch = [&](auto sum_tag) {
        constexpr bool saved_sum = decltype(sum_tag)::value;
        if (ncols_dst == 1) {
            const auto launch_single = [&](auto fusion_tag) {
                constexpr bool fused = decltype(fusion_tag)::value;
                if (small_k) {
                    launch(mul_mat_vec_q<type, 1, fused, true>);
                } else if (halve_iters) {
                    launch(mul_mat_vec_q<type, 1, fused, false, can_halve_iters>);
                } else {
                    launch(mul_mat_vec_q<type, 1, fused, false, false, saved_sum>);
                }
            };
            if (has_fusion) {
                launch_single(std::true_type{});
            } else {
                launch_single(std::false_type{});
            }
            return;
        }

        switch (ncols_dst) {
            case 2: launch(mul_mat_vec_q<type, 2, false, false, false, saved_sum>); break;
            case 3: launch(mul_mat_vec_q<type, 3, false, false, false, saved_sum>); break;
            case 4: launch(mul_mat_vec_q<type, 4, false, false, false, saved_sum>); break;
            case 5: launch(mul_mat_vec_q<type, 5, false, false, false, saved_sum>); break;
            case 6: launch(mul_mat_vec_q<type, 6, false, false, false, saved_sum>); break;
            case 7: launch(mul_mat_vec_q<type, 7, false, false, false, saved_sum>); break;
            case 8: launch(mul_mat_vec_q<type, 8, false, false, false, saved_sum>); break;
            default:
                GGML_ABORT("fatal error");
        }
    };
#if defined(GGML_USE_HIP)
    // Keep expert arithmetic unchanged. The saved Q8_1 sum helps large dense rows.
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        if (!has_ids && ncols_x >= 4096 && GGML_CUDA_CC_IS_RDNA4(cc)) {
            dispatch(std::true_type{});
            return;
        }
    }
#endif
    dispatch(std::false_type{});
}

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_can_fuse_shared_q8(const ggml_tensor * up, const ggml_tensor * gate,
                                const ggml_tensor * src, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    static const bool enabled = [] {
        const char * value = getenv("GGML_HIP_Q8_SHARED_FFN");
        return !value || std::atoi(value) != 0;
    }();
    return enabled && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
        up->type == GGML_TYPE_Q8_0 && gate->type == GGML_TYPE_Q8_0 && ggml_are_same_shape(up, gate) &&
        up->ne[0] == 2048 && up->ne[1] == 512 && up->ne[2] == 1 && up->ne[3] == 1 &&
        src->type == GGML_TYPE_F32 && src->ne[0] == 2048 && src->ne[1] >= 2 && src->ne[1] <= 4 &&
        src->ne[2] == 1 && src->ne[3] == 1 &&
        dst->type == GGML_TYPE_F32 && dst->op == GGML_OP_GLU && ggml_get_glu_op(dst) == GGML_GLU_OP_SWIGLU &&
        !ggml_get_op_params_i32(dst, 1) && dst->ne[0] == 512 && dst->ne[1] == src->ne[1] &&
        dst->ne[2] == 1 && dst->ne[3] == 1 &&
        ggml_is_contiguous(up) && ggml_is_contiguous(gate) && ggml_is_contiguous(src) && ggml_is_contiguous(dst);
#else
    GGML_UNUSED_VARS(up, gate, src, dst);
    return false;
#endif
}

bool ggml_cuda_can_fuse_mixed_mmvq(const ggml_tensor * up, const ggml_tensor * gate,
                                  const ggml_tensor * src, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    static const int enabled = [] {
        const char * value = getenv("GGML_HIP_MIXED_FFN");
        return value ? atoi(value) : 2;
    }();
    const auto supported = [](ggml_type type) {
        return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ4_XS;
    };
    // up to 4 tokens: from 6 on, one row per block loses to the two-row MMVQ plus the separate GLU
    return enabled && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
        supported(up->type) && supported(gate->type) &&
        (up->type != gate->type || (enabled == 2 && src->ne[1] > 1)) &&
        ggml_are_same_shape(up, gate) && up->ne[0] >= 4096 && up->ne[2] == 1 && up->ne[3] == 1 &&
        src->type == GGML_TYPE_F32 && src->ne[1] >= 1 && src->ne[1] <= (enabled == 2 ? 4 : 1) &&
        src->ne[2] == 1 && src->ne[3] == 1 &&
        dst->type == GGML_TYPE_F32 && dst->op == GGML_OP_GLU && ggml_get_glu_op(dst) == GGML_GLU_OP_SWIGLU &&
        ggml_is_contiguous(up) && ggml_is_contiguous(gate) && ggml_is_contiguous(src) && ggml_is_contiguous(dst);
#else
    GGML_UNUSED_VARS(up, gate, src, dst);
    return false;
#endif
}

#if defined(GGML_USE_HIP)
template <ggml_type type, int n_tokens, int nwarps>
static __device__ __forceinline__ void mixed_mmvq_partial(
        const void * x, const block_q8_1 * y, int row, int ncols, int stride_y, float (&sum)[n_tokens]) {
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr auto dot = get_vec_dot_q_cuda<true>(type);
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int nb = ncols / qk;
    for (int b = tid / (qi / vdr); b < nb; b += vdr * nwarps * 32 / qi) {
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            sum[t] += dot(x, y + t * stride_y + b * (qk / QK8_1), row * nb + b, vdr * (tid % (qi / vdr)));
        }
    }
}

template <ggml_type up_type, ggml_type gate_type, int n_tokens>
static __global__ void __launch_bounds__(n_tokens == 1 ? 256 : 32)
mul_mat_vec_q_mixed_rdna4(const void * up, const void * gate, const block_q8_1 * y,
                        float * dst, int ncols, int nrows, int stride_y,
                        void * q8_out = nullptr, unsigned int * q8_counters = nullptr) {
    constexpr int nwarps = n_tokens == 1 ? 8 : 1;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    float u[n_tokens] = {}, g[n_tokens] = {};
    constexpr bool shared_q8 = up_type == GGML_TYPE_Q8_0 && gate_type == GGML_TYPE_Q8_0 && n_tokens > 1;
    if constexpr (shared_q8) {
        // ggml_cuda_can_fuse_shared_q8 checks the 2048 x 512 weights.
        ncols = 2048;
        stride_y = GGML_PAD(2048, MATRIX_ROW_PADDING)/QK8_1;
    }
    mixed_mmvq_partial<up_type, n_tokens, nwarps>(up, y, blockIdx.x, ncols, stride_y, u);
    mixed_mmvq_partial<gate_type, n_tokens, nwarps>(gate, y, blockIdx.x, ncols, stride_y, g);
    if constexpr (nwarps > 1) {
        __shared__ float partial_up[nwarps - 1][n_tokens][32];
        __shared__ float partial_gate[nwarps - 1][n_tokens][32];
        if (warp > 0) {
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                partial_up[warp - 1][t][lane] = u[t];
                partial_gate[warp - 1][t][lane] = g[t];
            }
        }
        __syncthreads();
        if (warp > 0) {
            return;
        }
#pragma unroll
        for (int i = 0; i < nwarps - 1; ++i) {
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                u[t] += partial_up[i][t][lane];
                g[t] += partial_gate[i][t][lane];
            }
        }
    }
    if constexpr (shared_q8) {
        float up_value = 0.0f, gate_value = 0.0f;
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            const float ur = warp_reduce_sum<32>(u[t]);
            const float gr = warp_reduce_sum<32>(g[t]);
            const float uv = ggml_cuda_shfl(ur, 0, 32);
            const float gv = ggml_cuda_shfl(gr, 0, 32);
            if (lane == t) { up_value = uv; gate_value = gv; }
        }
        if (lane < n_tokens) {
            dst[lane * nrows + blockIdx.x] = up_value * ggml_cuda_op_silu_single(gate_value);
        }
    } else {
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        u[t] = warp_reduce_sum<32>(u[t]);
        g[t] = warp_reduce_sum<32>(g[t]);
        if (lane == 0) {
            dst[t * nrows + blockIdx.x] = u[t] * ggml_cuda_op_silu_single(g[t]);
        }
    }
    }
    if constexpr (shared_q8) {
        if (q8_out) {
            mmvq_q8_out_group<n_tokens>(dst, q8_out, q8_counters, blockIdx.x, 1, nrows);
        }
    } else if (q8_out) {
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            mmvq_q8_out_group(dst, q8_out, q8_counters, t*nrows + blockIdx.x, 1);
        }
    }
}
#endif

#if defined(GGML_USE_HIP)
// Reuse activations across rows and unroll weight loads, as in the Vulkan matvec shaders.
template <int n_tokens, int rows_per_wave, int vdr = n_tokens == 1 ? 4 : VDR_Q8_0_Q8_1_MMVQ, int unroll_factor = 4,
          bool scale_hc = false, bool shared_add = false>
static __device__ __forceinline__ void mul_mat_vec_q8_0_q8_1_rdna4_rows(const block_q8_0 * __restrict__ x, const block_q8_1 * __restrict__ y,
                          float * dst, int ncols, int nrows, int stride_y, int block,
                          float scale = 1.0f, float bias = 0.0f,
                          const float * gate = nullptr, const float * routed = nullptr) {
    const int row = block * (4 * rows_per_wave) + threadIdx.y * rows_per_wave;
    if (row >= nrows) {
        return;
    }
    const int lane = threadIdx.x;
    const int blocks_per_row = ncols / QK8_0;
    constexpr int lanes_per_block = QI8_0 / vdr;
    float sum[n_tokens][rows_per_wave] = {{0.0f}};
#pragma unroll unroll_factor
    for (int b = lane / lanes_per_block; b < blocks_per_row; b += 32 / lanes_per_block) {
#pragma unroll
        for (int r = 0; r < rows_per_wave; ++r) {
            if (row + r < nrows) {
                #pragma unroll
                for (int t = 0; t < n_tokens; ++t) {
                    const block_q8_0 & xb = x[(row + r) * blocks_per_row + b];
                    const block_q8_1 & yb = y[t * stride_y + b];
                    const int iqs = vdr * (lane % lanes_per_block);
                    int vx[vdr], vy[vdr];
#pragma unroll
                    for (int i = 0; i < vdr; ++i) {
                        vx[i] = get_int_b2(xb.qs, iqs + i);
                        vy[i] = get_int_b4(yb.qs, iqs + i);
                    }
                    sum[t][r] += vec_dot_q8_0_q8_1_impl<float, vdr>(vx, vy, xb.d, __low2half(yb.ds));
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < rows_per_wave; ++r) {
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            sum[t][r] = warp_reduce_sum<32>(sum[t][r]);
            if (lane == 0 && row + r < nrows) {
                const int idx = t * nrows + row + r;
                if constexpr (shared_add) {
                    // Match shared_expert_add, including the rounding before the residual add.
#pragma clang fp contract(off)
                    const float weight = 1.0f / (1.0f + expf(-gate[t]));
                    const float value = sum[t][r] * weight;
                    dst[idx] = routed[idx] + value;
                } else {
                    dst[idx] = scale_hc ? scale * sum[t][r] + bias : sum[t][r];
                }
            }
        }
    }
}

template <int n_tokens, int rows_per_wave = 2, int vdr = n_tokens == 1 ? 4 : VDR_Q8_0_Q8_1_MMVQ, int unroll_factor = 4>
static __global__ void __launch_bounds__(128)
mul_mat_vec_q8_0_q8_1_rdna4(const block_q8_0 * __restrict__ x, const block_q8_1 * __restrict__ y,
                          float * __restrict__ dst, int ncols, int nrows, int stride_y) {
    mul_mat_vec_q8_0_q8_1_rdna4_rows<n_tokens, rows_per_wave, vdr, unroll_factor>(x, y, dst, ncols, nrows, stride_y, blockIdx.x);
}

// Fix both dimensions for the small Qwen4 verification projections. This
// removes row guards and stride arithmetic without changing the reduction.
template <int ncols, int nrows>
static __global__ void __launch_bounds__(128)
qwen4_verify_rdna4(const block_q8_0 * __restrict__ x, const block_q8_1 * __restrict__ y,
                   float * __restrict__ dst, int, int, int) {
    mul_mat_vec_q8_0_q8_1_rdna4_rows<4, 1>(x, y, dst, ncols, nrows,
        GGML_PAD(ncols, MATRIX_ROW_PADDING)/QK8_1, blockIdx.x);
}

static __global__ void __launch_bounds__(128)
hc_down_scale_rdna4(const block_q8_0 * __restrict__ x, const block_q8_1 * __restrict__ y,
                    float * __restrict__ dst, float scale, float bias) {
    mul_mat_vec_q8_0_q8_1_rdna4_rows<4, 1, VDR_Q8_0_Q8_1_MMVQ, 4, true>(x, y, dst, 8192, 260,
        GGML_PAD(8192, MATRIX_ROW_PADDING)/QK8_1, blockIdx.x, scale, bias);
}

// Two projections of the same activation in one launch: the first blocks compute a, the others b.
template <int n_tokens, int rows_per_wave>
static __global__ void __launch_bounds__(128)
mul_mat_vec_q8_0_q8_1_rdna4_pair(const block_q8_0 * __restrict__ xa, const block_q8_0 * __restrict__ xb,
                          const block_q8_1 * __restrict__ y, float * __restrict__ da, float * __restrict__ db,
                          int ncols, int nrows_a, int nrows_b, int blocks_a, int stride_y) {
    if (int(blockIdx.x) < blocks_a) {
        mul_mat_vec_q8_0_q8_1_rdna4_rows<n_tokens, rows_per_wave>(xa, y, da, ncols, nrows_a, stride_y, blockIdx.x);
    } else {
        mul_mat_vec_q8_0_q8_1_rdna4_rows<n_tokens, rows_per_wave>(xb, y, db, ncols, nrows_b, stride_y, blockIdx.x - blocks_a);
    }
}
#endif

#if defined(GGML_USE_HIP)
// Same dot products and reduction as dense MMVQ, gathering only the requested rows.
template <ggml_type type>
static __global__ void mul_mat_vec_q_indexed_rows(
        const void * weights, const block_q8_1 * input, const int32_t * ids, float * dst,
        int ncols, int nrows, int count, int stride) {
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nw = calc_nwarps(type, 1, get_device_table_id());
    constexpr int nr = calc_rows_per_block(type, 1, get_device_table_id(), false, nw);
    constexpr int step = vdr*nw*warp_size/qi;
    constexpr auto dot = get_vec_dot_q_cuda(type);
    const int tid = threadIdx.y*warp_size + threadIdx.x;
    const int row0 = blockIdx.x*nr;
    int offsets[nr];
    bool valid[nr];
#pragma unroll
    for (int i = 0; i < nr; ++i) {
        const int id = row0 + i < count ? ids[row0 + i] : -1;
        valid[i] = id >= 0 && id < nrows;
        offsets[i] = valid[i] ? id*stride : 0;
    }
    float sums[nr] = {};
#pragma unroll 2
    for (int k = tid/(qi/vdr); k < ncols/qk; k += step) {
        const int qs = vdr*(tid%(qi/vdr));
#pragma unroll
        for (int i = 0; i < nr; ++i) {
            sums[i] += dot(weights, input + k*(qk/QK8_1), offsets[i] + k, qs);
        }
    }
    __shared__ float partial[nw > 1 ? nw - 1 : 1][nr][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < nr; ++i) {
            partial[threadIdx.y - 1][i][threadIdx.x] = sums[i];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int i = 0; i < nr; ++i) {
#pragma unroll
        for (int w = 0; w < nw - 1; ++w) {
            sums[i] += partial[w][i][threadIdx.x];
        }
        sums[i] = warp_reduce_sum<warp_size>(sums[i]);
        if (threadIdx.x == i && row0 + i < count) {
            dst[row0 + i] = valid[i] ? sums[i] : 0.0f;
        }
    }
}
#endif

// [TAG_CONVERT_SCRATCH] the q8_1 rows of src1 for MMVQ: the ones its producer wrote, else src1 quantized into src1_q8_1
static const void * mmvq_get_src1_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_cuda_pool_alloc<char> & src1_q8_1, cudaStream_t stream) {
    if (const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1)) {
        return src1_q8_1_d;
    }
    const size_t  ts_src1     = ggml_type_size(src1->type);
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    const size_t  q8_size     = src1->ne[3]*src1->ne[2] * src1->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
    char * data = nullptr;
#if defined(GGML_USE_HIP)
    auto & cache = ctx.mmvq_cache;
    if (cache.enabled && ctx.curr_stream_no == 0 && src1->ne[1]*src1->ne[2]*src1->ne[3] <= 64 && q8_size <= cache.capacity) {
        bool reuse_q8 = false;
        data = cache.acquire(src1, reuse_q8);
        if (reuse_q8) {
            return data;
        }
    }
#endif
    if (!data) {
        data = src1_q8_1.alloc(q8_size);
    }
    quantize_row_q8_1_cuda(src1->data, src1->type, data, src1->ne[0], src1->nb[1] / ts_src1, src1->nb[2] / ts_src1, src1->nb[3] / ts_src1,
        ne10_padded, src1->ne[1], src1->ne[2], src1->ne[3], stream);
    return data;
}

#if defined(GGML_USE_HIP)
// Fuse Q6_K projection + gather. Match the four-column RDNA4 MMVQ
// kernel's two rows per wave, Q8_1 input and reduction order.
static __global__ void __launch_bounds__(32) mmvq_q6_k_rows_rdna4(
        const block_q6_K * __restrict__ w, const block_q8_1 * __restrict__ y,
        const int32_t * __restrict__ ids, float * __restrict__ dst, int n, int vocab) {
    constexpr int vdr = VDR_Q6_K_Q8_1_MMVQ;
    constexpr int lanes = ggml_cuda_type_traits<GGML_TYPE_Q6_K>::qi / vdr;
    constexpr int blocks = 2048 / QK_K;
    const int lane = threadIdx.x;
    const int row = blockIdx.x * 2;
    const int first = ids[row];
    const int last = row + 1 < n ? ids[row + 1] : first;
    const int rows[] = { first, last };
    if (unsigned(first) >= unsigned(vocab) || unsigned(last) >= unsigned(vocab)) {
        __trap();
    }
    float sum[4][2] = {};
#pragma unroll 2
    for (int k = lane / lanes; k < blocks; k += 32 / lanes) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                sum[j][i] += vec_dot_q6_K_q8_1(w, y + j*(2048/QK8_1) + k*(QK_K/QK8_1),
                                              rows[i]*blocks + k, vdr*(lane % lanes));
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = warp_reduce_sum<32, true>(sum[j][0]);
        const float b = warp_reduce_sum<32>(sum[j][1]);
        if (lane == 0) {
            dst[j*n + row] = a;
        }
        if (lane == 1 && row + 1 < n) {
            dst[j*n + row + 1] = b;
        }
    }
}

void ggml_cuda_mmvq_q6_k_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
                              const ggml_tensor * ids, ggml_tensor * dst) {
    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    const auto * y = (const block_q8_1 *) mmvq_get_src1_q8_1(ctx, x, tmp, ctx.stream());
    const int n = ids->ne[0];
    mmvq_q6_k_rows_rdna4<<<(n + 1)/2, 32, 0, ctx.stream()>>>(
        (const block_q6_K *) w->data, y, (const int32_t *) ids->data, (float *) dst->data, n, w->ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

// One group of 16 lanes computes one 256-wide gate. The original Q8_0
// matvec uses only its first 16 lanes for this width, so the remaining
// reductions can be performed in the same XOR order.
template <bool fuse_silu>
static __global__ void __launch_bounds__(512) hc_up_q8_rdna4(
        const block_q8_0 * __restrict__ w, const block_q8_1 * __restrict__ y,
        const float * __restrict__ x, float * __restrict__ dst, block_q8_1 * __restrict__ q, float scale,
        const float * __restrict__ scaled) {
    const int tid = threadIdx.x;
    // In verification, all four 256-wide SiLU rows fit in LDS. Recreate
    // them per block to avoid launching a separate global pack kernel.
    // Q8_0 uses only the scale of each Q8_1 block, never its sum.
    constexpr int stride = 256 / QK8_1;
    __shared__ block_q8_1 local_y[fuse_silu ? 4*stride : 1];
    if constexpr (fuse_silu) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int pos = tid + j*512;
            const float act  = ggml_cuda_op_silu_single(scaled[(pos/256)*260 + pos%256]);
            const float amax = warp_reduce_max<QK8_1>(fabsf(act));
            const float d    = amax / 127.0f;
            local_y[pos/QK8_1].qs[pos%QK8_1] = amax == 0.0f ? 0 : roundf(act / d);
            if (pos%QK8_1 == 0) {
                local_y[pos/QK8_1].ds = make_half2(d, 0.0f);
            }
        }
        __syncthreads();
    }
    const int lane = tid % 16;
    __shared__ float gates[4][4][32];
    const int channel = tid/16;
    const int row = blockIdx.x*32 + channel;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const block_q8_0 & xb = w[(row + h*2048)*8 + lane/2];
        int vx[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            vx[l] = get_int_b2(xb.qs, 4*(lane%2) + l);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const block_q8_1 & yb = fuse_silu ? local_y[t*stride + lane/2] : y[t*(MATRIX_ROW_PADDING/QK8_1) + lane/2];
            int vy[4];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                vy[l] = get_int_b4(yb.qs, 4*(lane%2) + l);
            }
            float val = vec_dot_q8_0_q8_1_impl<float, 4>(vx, vy, xb.d, __low2half(yb.ds));
            // Round the scaled dot before the shuffle. Otherwise HIP can
            // fuse it into the first addition after removing the zero lanes.
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(val));
#endif
            const float result = warp_reduce_sum<16>(val);
            if (lane == 0) {
                gates[t][h][channel] = result;
            }
        }
    }
    __syncthreads();
    if (tid < 128) {
        const int t = tid/32;
        const int c = tid%32;
        const int r = blockIdx.x*32 + c;
        float sum = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float g = 1.0f / (1.0f + expf(-gates[t][h][c]));
            sum += x[(t*4 + h)*2048 + r] * g;
        }
        const float value = scale * sum;
        const int index = t*2048 + r;
        dst[index] = value;
        const float amax = warp_reduce_max<32>(fabsf(value));
        const float total = warp_reduce_sum<32>(value);
        const float d = amax / 127.0f;
        q[index/32].qs[c] = amax == 0.0f ? 0 : roundf(value / d);
        if (c == 0) {
            q[index/32].ds = make_half2(d, total);
        }
    }
}

// Four-token Qwen4 verification. The routed residual may be updated in place.
static __global__ void __launch_bounds__(128)
qwen4_shared_add_rdna4(const block_q8_0 * __restrict__ w, const block_q8_1 * __restrict__ x,
                       const float * gate, const float * routed, float * dst) {
    mul_mat_vec_q8_0_q8_1_rdna4_rows<4, 2, VDR_Q8_0_Q8_1_MMVQ, 2, false, true>(w, x, dst, 512, 2048,
        GGML_PAD(512, MATRIX_ROW_PADDING)/QK8_1, blockIdx.x, 1.0f, 0.0f, gate, routed);
}

void ggml_cuda_mmvq_shared_add(ggml_backend_cuda_context & ctx, const ggml_tensor * shared,
                               const ggml_tensor * gate, const ggml_tensor * routed, ggml_tensor * dst) {
    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    const auto * y = (const block_q8_1 *) mmvq_get_src1_q8_1(ctx, shared->src[1], tmp, ctx.stream());
    qwen4_shared_add_rdna4<<<256, dim3(32, 4), 0, ctx.stream()>>>(
        (const block_q8_0 *) shared->src[0]->data, y, (const float *) gate->data,
        (const float *) routed->data, (float *) dst->data);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_hc_up_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre,
                        const ggml_tensor * scale) {
    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    const ggml_tensor * proj = scale ? scale->src[0] : mm;
    const auto * y = (const block_q8_1 *) mmvq_get_src1_q8_1(ctx, proj->src[1], tmp, ctx.stream());
    if (scale) {
        hc_down_scale_rdna4<<<65, dim3(32, 4), 0, ctx.stream()>>>(
            (const block_q8_0 *) proj->src[0]->data, y, (float *) scale->data,
            ggml_get_op_params_f32(scale, 0), ggml_get_op_params_f32(scale, 1));
        CUDA_CHECK(cudaGetLastError());
    }
    auto * q = (block_q8_1 *) ctx.mmvq_cache.reserve(pre);
    const auto kernel = scale ? hc_up_q8_rdna4<true> : hc_up_q8_rdna4<false>;
    kernel<<<64, 512, 0, ctx.stream()>>>(
        (const block_q8_0 *) mm->src[0]->data, scale ? nullptr : y, (const float *) pre->src[0]->data,
        (float *) pre->data, q, ggml_get_op_params_f32(pre, 0), scale ? (const float *) scale->data : nullptr);
    CUDA_CHECK(cudaGetLastError());
}
#endif

// Grouped MMVQ is only used on NVIDIA GPUs, see ggml_cuda_mul_mat_vec_q_group_supported.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <ggml_type type, int c_ncols_dst, bool small_k = false>
static void mul_mat_vec_q_group_launch(
        mmvq_group_args args, const void * vy, const int ncols_x, const int stride_col_y,
        const int warp_size, const mmvq_parameter_table_id table_id, cudaStream_t stream) {
    const int nwarps = calc_nwarps(type, c_ncols_dst, table_id, small_k);
    const int rpb    = calc_rows_per_block(type, c_ncols_dst, table_id, small_k, nwarps);
    uint32_t nblocks = 0;
    for (int m = 0; m < args.n; ++m) {
        nblocks += (args.stride_col_dst[m] + rpb - 1) / rpb;
        args.block_end[m] = nblocks;
    }

    const dim3 block_nums(nblocks, 1, 1);
    const dim3 block_dims(warp_size, nwarps);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    // x, dst and their strides come from args, a group has no ids, fusion, channels or samples
    const uint3 one = init_fastdiv_values(1);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, false, false, mmvq_group_args>, launch_params,
        nullptr, vy, nullptr, ggml_cuda_mm_fusion_args_device{}, nullptr, GGML_TYPE_F32, (uint32_t) ncols_x, 0u, one, 0u, (uint32_t) stride_col_y, 0u,
        one, 0u, 0u, 0u, one, 0u, 0u, 0u, 0u, args);
}

template <ggml_type type>
static void mul_mat_vec_q_group_switch_ncols_dst(
        const mmvq_group_args & args, const void * vy, const int ncols_x, const int ncols_dst, const int stride_col_y,
        cudaStream_t stream) {
    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);

    const int                     device    = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int                     warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    static_assert(MMVQ_MAX_GROUP_BATCH_SIZE <= 4, "the switch below handles 1 to 4 src1 columns");
    switch (ncols_dst) {
        case 1:
            // small_k as each MUL_MAT alone gets it, so the outputs match the ungrouped launch; halve_iters needs the cc 12.1 table, which groups never get
            if (mmvq_flags_ncols_dst_1<type>(cc, table_id, warp_size, ncols_x, /*has_ids =*/ false).first) {
                mul_mat_vec_q_group_launch<type, 1, true>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream);
            } else {
                mul_mat_vec_q_group_launch<type, 1>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream);
            }
            break;
        case 2: mul_mat_vec_q_group_launch<type, 2>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        case 3: mul_mat_vec_q_group_launch<type, 3>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        case 4: mul_mat_vec_q_group_launch<type, 4>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

// Calls f with type as an std::integral_constant if MMVQ groups support it, returns whether they do.
template <typename F>
static bool mul_mat_vec_q_group_switch_type(const ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_Q4_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});    return true;
        case GGML_TYPE_Q8_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});    return true;
        case GGML_TYPE_MXFP4:   f(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});   return true;
        case GGML_TYPE_Q2_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});    return true;
        case GGML_TYPE_Q3_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});    return true;
        case GGML_TYPE_Q4_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});    return true;
        case GGML_TYPE_Q5_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});    return true;
        case GGML_TYPE_Q6_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});    return true;
        case GGML_TYPE_IQ2_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ2_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  return true;
        case GGML_TYPE_IQ3_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ4_NL:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{});  return true;
        case GGML_TYPE_IQ4_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});  return true;
        case GGML_TYPE_IQ3_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        // a subset of weight types to limit compile time, the others run each MUL_MAT alone; not NVFP4: its MUL_MATs always carry a scale in src[2], which groups do not take
        default:                return false;
    }
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    return mul_mat_vec_q_group_switch_type(type, [](auto) {});
}

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_ASSERT(n >= 1 && n <= MMVQ_MAX_GROUP_SIZE);

    const ggml_tensor * src1 = dsts[0]->src[1];
    const int64_t       ne10 = src1->ne[0];
    const int64_t       ne11 = src1->ne[1];
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1));
    GGML_ASSERT(ne11 <= MMVQ_MAX_GROUP_BATCH_SIZE && src1->ne[2] == 1 && src1->ne[3] == 1);

    for (int i = 0; i < n; ++i) {
        const ggml_tensor * src0 = dsts[i]->src[0];
        GGML_ASSERT(dsts[i]->src[1] == src1 && ggml_is_matrix(src0) && src0->nb[0] == ggml_type_size(src0->type));
        // the weight padding is not cleared here, see ggml_cuda_mul_mat_vec_q
        GGML_ASSERT(ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        GGML_ASSERT(dsts[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(dsts[i]) && dsts[i]->ne[0] == src0->ne[1]);
    }

    cudaStream_t stream = ctx.stream();

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

    // one launch per weight type, in the order of first appearance
    bool done[MMVQ_MAX_GROUP_SIZE] = {};
    for (int i = 0; i < n; ++i) {
        if (done[i]) {
            continue;
        }
        const ggml_type type = dsts[i]->src[0]->type;

        mmvq_group_args args = {};
        for (int j = i; j < n; ++j) {
            const ggml_tensor * src0 = dsts[j]->src[0];
            if (done[j] || src0->type != type) {
                continue;
            }
            args.x[args.n]              = src0->data;
            args.dst[args.n]            = (float *) dsts[j]->data;
            args.stride_row_x[args.n]   = src0->nb[1] / ggml_type_size(type);
            args.stride_col_dst[args.n] = dsts[j]->ne[0];
            args.n++;
            done[j] = true;
        }

        const bool supported = mul_mat_vec_q_group_switch_type(type, [&](auto type_tag) {
            mul_mat_vec_q_group_switch_ncols_dst<decltype(type_tag)::value>(args, src1_q8_1_d, ne10, ne11, ne10_padded/QK8_1, stream);
        });
        GGML_ASSERT(supported);
    }
}

#else // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_UNUSED_VARS(ctx, dsts, n);
    GGML_ABORT("MMVQ groups are not supported on HIP and MUSA");
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    GGML_UNUSED(type);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(ids || dst->ne[1] == 1 || (fusion->gate &&
            (ggml_cuda_can_fuse_mixed_mmvq(src0, fusion->gate, src1, dst) || ggml_cuda_can_fuse_shared_q8(src0, fusion->gate, src1, dst))));
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT((fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0)) ||
                        ggml_cuda_can_fuse_mixed_mmvq(src0, fusion->gate, src1, dst));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

#if defined(GGML_USE_HIP)
    auto & cache = ctx.mmvq_cache;
    // GLU projections (e.g. MoE gate/up) can also write the Q8_1 copy of their output for the down projection.
    // Only kernels with the Q8_1 epilogue may reserve the cache slot, right before they are launched.
    static const bool q8_out_env = [] {
        const char * value = getenv("GGML_HIP_MMVQ_Q8_OUT");
        return !value || std::atoi(value) != 0;
    }();
    const bool q8_out_ok = dst->type == GGML_TYPE_F32 && q8_out_env && fusion && fusion->gate && cache.enabled && ctx.curr_stream_no == 0 &&
        GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) && dst->ne[3] == 1 && ggml_is_contiguous(dst) &&
        dst->ne[0] % MATRIX_ROW_PADDING == 0 && ggml_nelements(dst)/QK8_1 <= cache.ncounters &&
        size_t(ggml_nelements(dst)/QK8_1)*sizeof(block_q8_1) <= cache.capacity;
#endif

#if defined(GGML_USE_HIP)
    if (dst->type == GGML_TYPE_F32 && fusion && fusion->gate && !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale &&
            ggml_cuda_can_fuse_shared_q8(src0, fusion->gate, src1, dst)) {
        const ggml_cuda_kernel_launch_params params(dim3(ne01), dim3(32), 0, stream);
        const auto launch = [&](auto tokens) {
            ggml_cuda_kernel_launch(mul_mat_vec_q_mixed_rdna4<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, decltype(tokens)::value>, params,
                src0->data, fusion->gate->data, reinterpret_cast<const block_q8_1 *>(src1_q8_1_d), static_cast<float *>(dst_d),
                int(ne00), int(ne01), int(ne10_padded / QK8_1),
                q8_out_ok ? static_cast<void *>(cache.reserve(dst)) : nullptr, cache.counters());
        };
        switch (ne11) {
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            default: GGML_ABORT("unsupported shared Q8 batch");
        }
        return;
    }
#endif

#if defined(GGML_USE_HIP)
    if (dst->type == GGML_TYPE_F32 && fusion && fusion->gate && !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale &&
            ggml_cuda_can_fuse_mixed_mmvq(src0, fusion->gate, src1, dst)) {
        GGML_ASSERT(!ids && !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
        GGML_ASSERT(ggml_cuda_can_fuse_mixed_mmvq(src0, fusion->gate, src1, dst));
        const ggml_cuda_kernel_launch_params params(dim3(ne01), dim3(32, ne11 == 1 ? 8 : 1), 0, stream);
        const auto launch = [&](auto up_type, auto gate_type) {
            const auto launch_tokens = [&](auto tokens) {
                ggml_cuda_kernel_launch(mul_mat_vec_q_mixed_rdna4<decltype(up_type)::value, decltype(gate_type)::value, decltype(tokens)::value>, params,
                    src0->data, fusion->gate->data, reinterpret_cast<const block_q8_1 *>(src1_q8_1_d), static_cast<float *>(dst_d),
                    int(ne00), int(ne01), int(ne10_padded / QK8_1),
                    // With several tokens, the fences of every block outweigh the saved launch for large outputs.
                    q8_out_ok && (ne11 == 1 || ne01 <= 4096) ? static_cast<void *>(cache.reserve(dst)) : nullptr, cache.counters());
            };
            switch (ne11) {
                case 1: launch_tokens(std::integral_constant<int, 1>{}); break;
                case 2: launch_tokens(std::integral_constant<int, 2>{}); break;
                case 3: launch_tokens(std::integral_constant<int, 3>{}); break;
                case 4: launch_tokens(std::integral_constant<int, 4>{}); break;
            }
        };
        const auto dispatch_gate = [&](auto up_type) {
            switch (fusion->gate->type) {
                case GGML_TYPE_Q4_K:   launch(up_type, std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}); break;
                case GGML_TYPE_Q5_K:   launch(up_type, std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{}); break;
                case GGML_TYPE_IQ4_XS: launch(up_type, std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{}); break;
                default: GGML_ABORT("unsupported mixed gate type");
            }
        };
        switch (src0->type) {
            case GGML_TYPE_Q4_K:   dispatch_gate(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}); break;
            case GGML_TYPE_Q5_K:   dispatch_gate(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{}); break;
            case GGML_TYPE_IQ4_XS: dispatch_gate(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{}); break;
            default: GGML_ABORT("unsupported mixed up type");
        }
        return;
    }
    // Eight rows per block need enough rows to keep the 64 CUs on R9700 occupied.
    // Qwen4 HC down + injection: use one row per wave for these 260 long rows.
    const bool hc_down = ne00 == 8192 && ne01 == 260 && ne11 == 4;
    // DFlash2 processes eight positions together. Use the same two packed
    // dots per lane and reduction order as the generic one-wave Q8_0 path.
    const bool dflash_mlp = ne11 == 8 && ((ne00 == 6656 && ne01 == 19968) || (ne00 == 19968 && ne01 == 6656));
    const bool dflash_attn = ne11 == 8 && ((ne00 == 6656 && (ne01 == 4096 || ne01 == 1024 || ne01 == 1664)) ||
                                              (ne00 == 4096 && ne01 == 6656));
    if (dst->type == GGML_TYPE_F32 && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) && src0->type == GGML_TYPE_Q8_0 &&
            !ids && !fusion && ne11 >= 1 && ne11 <= 8 && ne12 == 1 && ne13 == 1 && ne02 == 1 && ne03 == 1 &&
            (dflash_mlp || ne00 <= (ne11 == 1 ? 2048 : 8192)) && (ne01 >= 512 || hc_down) && ne01 <= 32768 && ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        static const bool batch_row1 = [] {
            const char * value = std::getenv("GGML_HIP_Q8_BATCH_ROW1");
            return !value || std::atoi(value) != 0;
        }();
        // A four-token Qwen4 verification block benefits from more waves on these
        // projections. Keep the same dot width and reduction order within a row.
        const bool verify_row1 = ne11 == 4 && ((ne00 == 256 && ne01 == 8192) ||
                                               (ne00 == 2048 && (ne01 == 512 || ne01 == 12288)));
        const bool single_row = hc_down || (batch_row1 && (verify_row1 || dflash_attn ||
                (ne11 >= 2 && ne00 == 2048 && ne01 >= 4096 && ne01 <= 8192)));
        const auto launch = [&](auto tokens) {
            const auto launch_rows = [&](auto rows) {
                constexpr int rows_per_block = 4 * decltype(rows)::value;
                const ggml_cuda_kernel_launch_params params(dim3((ne01 + rows_per_block - 1) / rows_per_block), dim3(32, 4), 0, stream);
                auto kernel = mul_mat_vec_q8_0_q8_1_rdna4<decltype(tokens)::value, decltype(rows)::value>;
                if constexpr (decltype(tokens)::value == 8) {
                    if (dflash_mlp || dflash_attn) {
                        kernel = mul_mat_vec_q8_0_q8_1_rdna4<8, decltype(rows)::value, VDR_Q8_0_Q8_1_MMVQ, 2>;
                    }
                }
                if constexpr (decltype(tokens)::value == 3 || decltype(tokens)::value == 4) {
                    // Four packed dot products per lane shorten these Qwen4 projections on RDNA4.
                    if ((ne00 == 256 && ne01 == 8192) || (ne00 == 2048 && ne01 == 12288)) {
                        kernel = mul_mat_vec_q8_0_q8_1_rdna4<decltype(tokens)::value, decltype(rows)::value, 4>;
                    }
                }
                if constexpr (decltype(tokens)::value == 4 && decltype(rows)::value == 1) {
                    if (ne00 == 8192 && ne01 == 260) {
                        kernel = qwen4_verify_rdna4<8192, 260>;
                    } else if (ne00 == 2048 && ne01 == 512) {
                        kernel = qwen4_verify_rdna4<2048, 512>;
                    }
                }
                ggml_cuda_kernel_launch(kernel, params,
                    static_cast<const block_q8_0 *>(src0->data), reinterpret_cast<const block_q8_1 *>(src1_q8_1_d),
                    static_cast<float *>(dst->data), int(ne00), int(ne01), int(ne10_padded / QK8_1));
            };
            if (single_row) {
                launch_rows(std::integral_constant<int, 1>{});
            } else {
                launch_rows(std::integral_constant<int, 2>{});
            }
        };
        switch (ne11) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            case 5: launch(std::integral_constant<int, 5>{}); break;
            case 6: launch(std::integral_constant<int, 6>{}); break;
            case 7: launch(std::integral_constant<int, 7>{}); break;
            case 8: launch(std::integral_constant<int, 8>{}); break;
        }
        return;
    }
#endif

#if defined(GGML_USE_HIP)
    // Generic kernel: epilogue for one token; MUL_MAT_ID with several tokens uses mul_mat_vec_q_moe, which has it too.
    if (q8_out_ok && (ids || dst->ne[1] == 1)) {
        fusion_local.q8_out      = cache.reserve(dst);
        fusion_local.q8_counters = cache.counters();
    }
#endif

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

#if defined(GGML_USE_HIP)
    static const bool indexed_rows = [] {
        const char * value = getenv("GGML_HIP_MMVQ_INDEXED_ROWS");
        return !value || std::atoi(value) != 0;
    }();
    const int cc_indexed = ggml_cuda_info().devices[ctx.device].cc;
    if (dst->type == GGML_TYPE_F32 && indexed_rows && ids && !fusion &&
            (src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q8_0) &&
            GGML_CUDA_CC_IS_RDNA4(cc_indexed) && ne01 == 1 && ne03 == 1 &&
            ne11 == 1 && ne12 == 1 && ne13 == 1 && ggml_is_contiguous(ids) && ggml_is_contiguous(dst) &&
            ne00 <= INT32_MAX && s02 > 0 && ne02 <= INT32_MAX/s02 && ne1 <= INT32_MAX) {
        const auto launch = [&](auto tag) {
            constexpr auto type = decltype(tag)::value;
            const int nw = calc_nwarps(type, 1, MMVQ_PARAMETERS_RDNA4);
            const int nr = calc_rows_per_block(type, 1, MMVQ_PARAMETERS_RDNA4, false, nw);
            mul_mat_vec_q_indexed_rows<type><<<dim3((ne1 + nr - 1)/nr), dim3(32, nw), 0, stream>>>(
                src0->data, reinterpret_cast<const block_q8_1 *>(src1_q8_1_d), ids_d, static_cast<float *>(dst_d),
                int(ne00), int(ne02), int(ne1), int(s02));
        };
        if (src0->type == GGML_TYPE_Q8_0) {
            launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
        } else {
            launch(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
        }
        return;
    }
#endif

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

#if defined(GGML_USE_HIP)
template<int tokens>
static __global__ void gdn_gates_q8(const block_q8_0 * alpha, const block_q8_0 * beta,
        const block_q8_1 * input, const float * bias, const float * scale, float * output, float * beta_output, int heads) {
    constexpr int nwarps = tokens == 1 ? 8 : 1;
    constexpr int qi = QI8_0, vdr = VDR_Q8_0_Q8_1_MMVQ;
    constexpr auto dot = get_vec_dot_q_cuda<false>(GGML_TYPE_Q8_0);
    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp*32+lane;
    const int row = blockIdx.x;
    const bool is_alpha = blockIdx.y == 0;
    const block_q8_0 * weights = is_alpha ? alpha : beta;
    float sums[tokens] = {};
    for (int b = tid/(qi/vdr); b < 160; b += vdr*nwarps*32/qi) {
#pragma unroll
        for (int t = 0; t < tokens; ++t) {
            sums[t] += dot(weights, input+t*160+b, row*160+b, vdr*(tid%(qi/vdr)));
        }
    }
    if constexpr (nwarps > 1) {
        __shared__ float partial[nwarps-1][tokens][32];
        if (warp > 0) {
#pragma unroll
            for (int t = 0; t < tokens; ++t) { partial[warp-1][t][lane] = sums[t]; }
        }
        __syncthreads();
        if (warp > 0) { return; }
#pragma unroll
        for (int w = 0; w < nwarps-1; ++w) {
#pragma unroll
            for (int t = 0; t < tokens; ++t) { sums[t] += partial[w][t][lane]; }
        }
    }
    float value = 0.0f;
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
        const float sum = warp_reduce_sum<32>(sums[t]);
        // The original MMVQ writes lane0 for every token.
        const float original = ggml_cuda_shfl(sum, 0, 32);
        if (lane == t) { value = original; }
    }
    if (lane < tokens) {
        if (is_alpha) {
            value += bias[row];
            value = value > 20.0f ? value : log1pf(expf(value)); // same as the SOFTPLUS op
            value *= scale[row];
        } else { value = 1.0f / (1.0f + expf(-value)); }
        (is_alpha ? output : beta_output)[lane*heads + row] = value;
    }
}

void ggml_cuda_gdn_gates_q8(ggml_backend_cuda_context & ctx,
        const ggml_tensor * alpha, const ggml_tensor * beta, const ggml_tensor * input,
        const ggml_tensor * bias, const ggml_tensor * scale, float * output, float * beta_output) {
    const int tokens = input->ne[1];
    GGML_ASSERT(input->ne[0] == 5120 && tokens >= 1 && tokens <= 8);
    const size_t bytes = size_t(tokens)*160*sizeof(block_q8_1);
    ggml_cuda_pool_alloc<char> temporary(ctx.pool());
    auto & cache = ctx.mmvq_cache;
    const bool cached = cache.enabled && ctx.curr_stream_no == 0 && bytes <= cache.capacity;
    bool reuse = false;
    char * quantized = cached ? cache.acquire(input, reuse) : temporary.alloc(bytes);
    if (!reuse) {
        quantize_row_q8_1_cuda(input->data,input->type, quantized,
            5120, input->nb[1]/sizeof(float), input->nb[2]/sizeof(float), input->nb[3]/sizeof(float),
            5120, tokens, 1, 1, ctx.stream());
    }
    const auto launch = [&](auto n) {
        constexpr int count = decltype(n)::value;
        const ggml_cuda_kernel_launch_params params(dim3(alpha->ne[1],2), dim3(32,count == 1 ? 8 : 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(gdn_gates_q8<count>, params,
            static_cast<const block_q8_0 *>(alpha->data), static_cast<const block_q8_0 *>(beta->data),
            reinterpret_cast<const block_q8_1 *>(quantized), static_cast<const float *>(bias->data),
            static_cast<const float *>(scale->data), output, beta_output, int(alpha->ne[1]));
    };
    switch (tokens) {
        case 1: launch(std::integral_constant<int,1>{}); break;
        case 2: launch(std::integral_constant<int,2>{}); break;
        case 3: launch(std::integral_constant<int,3>{}); break;
        case 4: launch(std::integral_constant<int,4>{}); break;
        case 5: launch(std::integral_constant<int,5>{}); break;
        case 6: launch(std::integral_constant<int,6>{}); break;
        case 7: launch(std::integral_constant<int,7>{}); break;
        case 8: launch(std::integral_constant<int,8>{}); break;
        default: GGML_ABORT("unsupported Q8 GDN gate batch");
    }
}
#endif

#if defined(GGML_USE_HIP)
template<ggml_type type, int warps>
static __global__ void __launch_bounds__(32*warps)
moe_down_reduce_parallel(const void * weights, const block_q8_1 * input, const int32_t * ids,
                         const float * routing, float * output) {
    const int row=blockIdx.x,lane=threadIdx.x,warp=threadIdx.y;
    constexpr int qi=ggml_cuda_type_traits<type>::qi,vdr=get_vdr_mmvq(type);
    constexpr auto dot=get_vec_dot_q_cuda<false>(type);
    __shared__ float partial[8];
#pragma unroll
    for(int e=warp;e<8;e+=warps) {
        const int expert=__builtin_amdgcn_readfirstlane(ids[e]);
        float sum=0.0f;
        for(int b=lane/(qi/vdr);expert >= 0 && b<2;b+=vdr*32/qi) {
            sum+=dot(weights,input+e*16+b*8,(expert*2048+row)*2+b,vdr*(lane%(qi/vdr)));
        }
        sum=warp_reduce_sum<32>(sum);
        if(lane==0) { partial[e]=sum; }
    }
    __syncthreads();
    if(lane==0 && warp==0) {
#pragma clang fp contract(off)
        float result=partial[0]*routing[0];
        for(int e=1;e<8;++e) { result=fmaf(partial[e],routing[e],result); }
        output[row]=result;
    }
}

void ggml_cuda_moe_down_reduce(ggml_backend_cuda_context & ctx, const ggml_tensor * down,
                              const ggml_tensor * routing, ggml_tensor * output) {
    const auto * weights = down->src[0];
    const auto * input = down->src[1];
    const auto * ids = down->src[2];
    constexpr size_t bytes = 8*16*sizeof(block_q8_1);
    auto & cache = ctx.mmvq_cache;
    bool reuse = false;
    char * q = cache.acquire(input, reuse);
    if (!reuse) {
        quantize_row_q8_1_cuda(input->data,input->type, q,
            512, 512, 4096, 4096, 512, 8, 1, 1, ctx.stream());
    }
    GGML_ASSERT(bytes <= cache.capacity);
    const ggml_cuda_kernel_launch_params params(dim3(2048),dim3(32,4),0,ctx.stream());
    const auto launch = [&](auto type) {
        ggml_cuda_kernel_launch(moe_down_reduce_parallel<decltype(type)::value,4>,params,
            weights->data,reinterpret_cast<const block_q8_1 *>(q),static_cast<const int32_t *>(ids->data),
            static_cast<const float *>(routing->data),static_cast<float *>(output->data));
    };
    if (weights->type == GGML_TYPE_Q5_K) { launch(std::integral_constant<ggml_type,GGML_TYPE_Q5_K>{}); }
    else { launch(std::integral_constant<ggml_type,GGML_TYPE_Q6_K>{}); }
}
#endif
#if defined(GGML_USE_HIP)
static __global__ void __launch_bounds__(128)
q8_pair_exact(const block_q8_0 * a, const block_q8_0 * b, const block_q8_1 * y,
              float * da, float * db, int ma, int mb) {
    const int combined_row = blockIdx.x*8 + threadIdx.y*2;
    const int row = combined_row < ma ? combined_row : combined_row-ma;
    const int rows = combined_row < ma ? ma : mb;
    const block_q8_0 * x = combined_row < ma ? a : b;
    float * dst = combined_row < ma ? da : db;
    if (row >= rows) { return; }
    const int lane = threadIdx.x;
    float sum[2] = {};
#pragma unroll 4
    for (int block = lane/2; block < 64; block += 16) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const auto & xb = x[(row+r)*64+block];
            const auto & yb = y[block];
            int vx[4],vy[4];
#pragma unroll
            for (int j=0;j<4;++j) {
                vx[j]=get_int_b2(xb.qs,4*(lane%2)+j);
                vy[j]=get_int_b4(yb.qs,4*(lane%2)+j);
            }
            sum[r]+=vec_dot_q8_0_q8_1_impl<float,4>(vx,vy,xb.d,__low2half(yb.ds));
        }
    }
#pragma unroll
    for (int r=0;r<2;++r) {
        sum[r]=warp_reduce_sum<32>(sum[r]);
        if(lane==0) { dst[row+r]=sum[r]; }
    }
}

void ggml_cuda_q8_pair(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b) {
    const auto * input=a->src[1];
    bool reuse=false;
    char * q=ctx.mmvq_cache.acquire(input,reuse);
    const int n_tokens=int(input->ne[1]);
    if(n_tokens>1) {
        // Same kernel and geometry as two separate matrix-vector products of the batch.
        if(!reuse) {
            quantize_row_q8_1_cuda(input->data,input->type,q,
                2048,2048,2048*n_tokens,2048*n_tokens,2048,n_tokens,1,1,ctx.stream());
        }
        static const bool batch_row1=[] { const char * v=std::getenv("GGML_HIP_Q8_BATCH_ROW1"); return !v || std::atoi(v)!=0; }();
        const auto launch=[&](auto tokens,auto rows) {
            constexpr int rows_per_block=4*decltype(rows)::value;
            const int blocks_a=int((a->ne[0]+rows_per_block-1)/rows_per_block);
            const int blocks_b=int((b->ne[0]+rows_per_block-1)/rows_per_block);
            const ggml_cuda_kernel_launch_params params(dim3(blocks_a+blocks_b),dim3(32,4),0,ctx.stream());
            ggml_cuda_kernel_launch(mul_mat_vec_q8_0_q8_1_rdna4_pair<decltype(tokens)::value,decltype(rows)::value>,params,
                static_cast<const block_q8_0 *>(a->src[0]->data),static_cast<const block_q8_0 *>(b->src[0]->data),
                reinterpret_cast<const block_q8_1 *>(q),static_cast<float *>(a->data),static_cast<float *>(b->data),
                2048,int(a->ne[0]),int(b->ne[0]),blocks_a,2048/QK8_1);
        };
        const auto dispatch=[&](auto tokens) {
            if(batch_row1) { launch(tokens,std::integral_constant<int,1>{}); } else { launch(tokens,std::integral_constant<int,2>{}); }
        };
        switch(n_tokens) {
            case 2: dispatch(std::integral_constant<int,2>{}); break;
            case 3: dispatch(std::integral_constant<int,3>{}); break;
            case 4: dispatch(std::integral_constant<int,4>{}); break;
            default: GGML_ABORT("unsupported Q8 pair batch");
        }
        return;
    }
    if(!reuse) {
        quantize_row_q8_1_cuda(input->data,input->type,q,
            2048,2048,2048,2048,2048,1,1,1,ctx.stream());
    }
    const ggml_cuda_kernel_launch_params params(dim3((a->ne[0]+b->ne[0])/8),dim3(32,4),0,ctx.stream());
    ggml_cuda_kernel_launch(q8_pair_exact,params,static_cast<const block_q8_0 *>(a->src[0]->data),
        static_cast<const block_q8_0 *>(b->src[0]->data),reinterpret_cast<const block_q8_1 *>(q),
        static_cast<float *>(a->data),static_cast<float *>(b->data),int(a->ne[0]),int(b->ne[0]));
}
#endif
