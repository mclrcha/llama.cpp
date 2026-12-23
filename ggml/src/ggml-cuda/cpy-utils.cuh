#pragma once

#include "ggml-common.h"
#include "convert.cuh"
#include "common-reduce.cuh"

static __device__ __forceinline__ int best_index_int8(int n, const int8_t * val, float x) {
    if (x <= val[0]) return 0;
    if (x >= val[n-1]) return n-1;
    int ml = 0, mu = n-1;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < val[mav]) mu = mav; else ml = mav;
    }
    return x - val[mu-1] < val[mu] - x ? mu-1 : mu;
}

static __device__ void quantize_f32_q4_0_block(const float * __restrict__ x, block_q4_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -8;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK4_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK4_0/2 + j]*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 8.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 8.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q4_1_block(const float * __restrict__ x, block_q4_1 * __restrict__ y) {
    float vmin = FLT_MAX;
    float vmax = -FLT_MAX;

    for (int j = 0; j < QK4_1; ++j) {
        const float v = x[j];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const float d  = (vmax - vmin) / ((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = vmin;

    for (int j = 0; j < QK4_1/2; ++j) {
        const float x0 = (x[0       + j] - vmin)*id;
        const float x1 = (x[QK4_1/2 + j] - vmin)*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 0.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q5_0_block(const float * __restrict__ x, block_q5_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK5_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -16;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK5_0/2 + j]*id;

        const uint8_t xi0 = min(31, (int8_t)(x0 + 16.5f));
        const uint8_t xi1 = min(31, (int8_t)(x1 + 16.5f));

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q5_1_block(const float * __restrict__ x, block_q5_1 * __restrict__ y) {
    float min = x[0];
    float max = x[0];

    for (int j = 1; j < QK5_1; ++j) {
        const float v = x[j];
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d  = (max - min) / 31;
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = min;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float x0 = (x[0       + j] - min)*id;
        const float x1 = (x[QK5_1/2 + j] - min)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q8_0_block(const float * __restrict__ x, block_q8_0 * __restrict__ y) {
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK8_0; j++) {
        const float v = x[j];
        amax = fmaxf(amax, fabsf(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK8_0; ++j) {
        const float x0 = x[j]*id;
        y->qs[j] = roundf(x0);
    }
}

// SET_ROWS and CPY store persistent NVFP4 blocks, without the per-tensor
// activation scale used by MMQ. Match ggml_fp32_to_ue4m3 in ggml-impl.h:
// half-way values round up, subnormal carry is clamped, exponent 15 saturates.
static __device__ __forceinline__ uint8_t nvfp4_block_scale(float amax) {
#if defined(__CUDA_ARCH__)
    const float x = __fdiv_rn(amax, 6.0f);
#else
    const float x = amax / 6.0f;
#endif
    if (x < 0x1p-6f) {
        return min(7, int(x*512.0f + 0.5f));
    }
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    const uint32_t rounded = ((bits + (1u << 19)) >> 20) - (120u << 3);
    return rounded >= (15u << 3) ? 0x7e : rounded;
}

// Search magnitudes in ascending order, preserving the first index at
// ties (including the positive code for zero) like best_index_mxfp4.
static __device__ __forceinline__ uint8_t nvfp4_block_index(float x, float d) {
    const float ax = fabsf(x);
    float best = ax;
    int index = 0;
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        const float err = fabsf(kvalues_mxfp4[j]*d - ax);
        if (err < best) {
            best = err;
            index = j;
        }
    }
    return index | ((x < 0.0f && index != 0) ? 8 : 0);
}

// A group of 32 threads writes a block. Each group of 8 lanes quantizes
// one sub-block, pairing positions j and j + 8 into a byte.
static constexpr int NVFP4_BLOCK_THREADS = QK_NVFP4/2;

// Independent midpoint comparisons for the eight
// magnitudes of E2M1. Strict > keeps the first entry at exact ties.
static __device__ __forceinline__ uint8_t nvfp4_midpoint_count(float x, float d) {
    const float a = fabsf(x);
    const int index = (a > 0.5f*d) + (a > 1.5f*d) + (a > 2.5f*d) + (a > 3.5f*d) +
                      (a > 5.0f*d) + (a > 7.0f*d) + (a > 10.0f*d);
    return index && d > 0.0f ? index | (x < 0.0f ? 8 : 0) : 0;
}

static __device__ __forceinline__ uint8_t nvfp4_block_pair(float lo, float hi, float d) {
    // At |x| <= 4096 each positive UE4M3 half-scale is at least two
    // FP32 ulps at x. Fall back as a pair for more extreme inputs,
    // where equal rounded distances may change the first match.
    if (fmaxf(fabsf(lo), fabsf(hi)) > 4096.0f) {
        return nvfp4_block_index(lo, d) | (nvfp4_block_index(hi, d) << 4);
    }
    return nvfp4_midpoint_count(lo, d) | (nvfp4_midpoint_count(hi, d) << 4);
}

static __device__ void quantize_f32_nvfp4_block(const float * __restrict__ x, block_nvfp4 * __restrict__ y) {
    constexpr int half_sub = QK_NVFP4_SUB/2;
    const int lane = threadIdx.x % NVFP4_BLOCK_THREADS;
    const int sub = lane / half_sub;
    const int j = lane % half_sub;
    const float lo = x[sub*QK_NVFP4_SUB + j];
    const float hi = x[sub*QK_NVFP4_SUB + j + half_sub];
    const float amax = warp_reduce_max<half_sub>(fmaxf(0.0f, fmaxf(fabsf(lo), fabsf(hi))));
    const uint8_t scale = nvfp4_block_scale(amax);
    const float d = ggml_cuda_ue4m3_to_fp32(scale);
    if (j == 0) {
        y->d[sub] = scale;
    }
    y->qs[lane] = nvfp4_block_pair(lo, hi, d);
}

static __device__ void quantize_f32_iq4_nl_block(const float * __restrict__ x, block_iq4_nl * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_NL; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    float d = vmax / kvalues_iq4nl[0];
    const float id = d ? 1.0f/d : 0.0f;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_NL/2; ++j) {
        const float x0 = x[0        + j]*id;
        const float x1 = x[QK4_NL/2 + j]*id;
        const uint8_t xi0 = best_index_int8(16, kvalues_iq4nl, x0);
        const uint8_t xi1 = best_index_int8(16, kvalues_iq4nl, x1);
        y->qs[j] = xi0 | (xi1 << 4);
        const float v0 = kvalues_iq4nl[xi0];
        const float v1 = kvalues_iq4nl[xi1];
        const float w0 = x[0        + j]*x[0        + j];
        const float w1 = x[QK4_NL/2 + j]*x[QK4_NL/2 + j];
        sumqx += w0*v0*x[j] + w1*v1*x[QK4_NL/2 + j];
        sumq2 += w0*v0*v0 + w1*v1*v1;
    }

    y->d = sumq2 > 0 ? sumqx/sumq2 : d;
}

// Wrapper functions for cpy.cu compatibility
static __device__ void cpy_blck_f32_q4_0(const char * cxi, char * cdsti) {
    quantize_f32_q4_0_block((const float *)cxi, (block_q4_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q4_1(const char * cxi, char * cdsti) {
    quantize_f32_q4_1_block((const float *)cxi, (block_q4_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_0(const char * cxi, char * cdsti) {
    quantize_f32_q5_0_block((const float *)cxi, (block_q5_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_1(const char * cxi, char * cdsti) {
    quantize_f32_q5_1_block((const float *)cxi, (block_q5_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q8_0(const char * cxi, char * cdsti) {
    quantize_f32_q8_0_block((const float *)cxi, (block_q8_0 *)cdsti);
}

static __device__ void cpy_blck_f32_iq4_nl(const char * cxi, char * cdsti) {
    quantize_f32_iq4_nl_block((const float *)cxi, (block_iq4_nl *)cdsti);
}

template<typename src_t, typename dst_t>
static __device__ void cpy_1_scalar(const char * cxi, char * cdsti) {
    *(dst_t *) cdsti = ggml_cuda_cast<dst_t>(*(const src_t *) cxi);
}
