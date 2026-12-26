#pragma once

#include "mma.cuh"
#include "mmid.cuh"
#include "mmq-config.cuh"
#include "quantize-unpack.cuh"

// Routed Qwen4 projections on RDNA4. Four waves cover 64 weight rows. Multiplying
// Y by X^T puts a single weight row in each lane, including its quantization
// scales. Adjacent lanes then write adjacent rows of the same output token.
// As in the generic MMQ path, the last activation tile may read into the
// J-column padding. Only the valid columns index ids_dst or reach the output.
#if defined(RDNA4)
template <typename Q, int K, int rows, int groups>
static __device__ __forceinline__ void moe_q45_tile_rdna4(
        const Q * __restrict__ x, const int * __restrict__ y, const int * __restrict__ dst_ids,
        const ggml_cuda_mm_id_tile_spec t, float * __restrict__ dst, int columns) {
    using namespace ggml_cuda_mma;
    using AB = tile<16,  8, int,   DATA_LAYOUT_I_MAJOR>;
    using C  = tile<16, 16, int,   DATA_LAYOUT_J_MAJOR>;
    using M  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR>;
    using F  = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;

    constexpr int stride = MMQ_TILE_Y_K;
    constexpr int nb = K/QK_K;
    static_assert(QK_K == 256 && stride == 36 && rows % 64 == 0);
    static_assert(std::is_same_v<Q, block_q4_K> || std::is_same_v<Q, block_q5_K>);

    __shared__ int ids[32];
    const int count = t.col_high - t.col_low;
    const int tid = threadIdx.y*32 + threadIdx.x;
    const int row = blockIdx.x*64 + threadIdx.y*16 + threadIdx.x%16;
    if (tid < count) {
        ids[tid] = dst_ids[t.col_low + tid];
    }
    __syncthreads();

    float sum[groups][8] = {};
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const Q & q = x[(t.expert*rows + row)*nb + b];
        const int * scales = (const int *) q.scales;
        const half2 dm = q.dm * make_half2(1.0f, -1.0f);
        half2 sc[8];
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int d = unpack_scales_q45_K(scales, v);
            const int m = unpack_scales_q45_K(scales, v + 2);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[4*v + i] = dm * make_half2((d >> (8*i)) & 255, (m >> (8*i)) & 255);
            }
        }

        // The eight minima contribute once per super-block, after all scaled
        // integer dots, matching ggml_cuda_mmq_vec_dot_q8_1_q8_1.
        M ma;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ma.x[i] = threadIdx.x < 16 ? __highs2half2(sc[2*i], sc[2*i + 1]) : make_half2(0.0f, 0.0f);
        }
        M mb[groups];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            AB a;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int u = 4*(threadIdx.x/16) + l;
                const int ql = get_int_b4(q.qs, k/2*8 + u);
                a.x[l] = (ql >> (4*(k%2))) & 0x0F0F0F0F;
                if constexpr (std::is_same_v<Q, block_q5_K>) {
                    a.x[l] |= ((uint32_t(get_int_b4(q.qh, u)) >> k) << 4) & 0x10101010;
                }
            }

            const int * yk = y + ((2*b + k/4)*columns + t.col_low)*stride;
            const float ds = __low2float(((const half2 *) yk)[threadIdx.x*stride + k%4]);
            const float dA = __low2float(sc[k]);
#pragma unroll
            for (int j = 0; j < groups; ++j) {
                AB bq;
                load_ldmatrix(bq, yk + j*16*stride + 4 + (k%4)*8, stride);
                C acc;
                mma(acc, bq, a);
                if (k%2 == 0) {
                    const half2 * dy = (const half2 *) yk + (j*16 + threadIdx.x%16)*stride + k%4;
                    mb[j].x[k/2] = __highs2half2(dy[0], dy[1]);
                }
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const float dB = __shfl(ds, j*16 + C::get_i(l), 32);
                    sum[j][l] += dA*dB*acc.x[l];
                }
            }
            // Bound the live fragments to one half of the 256-value block.
            if (k == 3) {
                __builtin_amdgcn_sched_barrier(0x1ff);
            }
        }
#pragma unroll
        for (int j = 0; j < groups; ++j) {
            F acc;
            mma(acc, mb[j], ma);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                sum[j][l] += acc.x[l];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < groups; ++j) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int col = j*16 + C::get_i(l);
            if (col < count) {
                dst[ids[col]*rows + row] = sum[j][l];
            }
        }
    }
}
#endif // RDNA4

template <typename Q, int K, int rows>
static __global__ void __launch_bounds__(128) moe_q45_rdna4(
        const char * __restrict__ x, const int * __restrict__ y, const int * __restrict__ dst_ids,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tiles, float * __restrict__ dst, int columns) {
#if defined(RDNA4)
    const auto t = tiles[blockIdx.y];
    const int count = t.col_high - t.col_low;
    if (count == 0) {
        return;
    }
    // A branch inside the K loop would inhibit unrolling. Specialize the
    // short expert tails once per block instead.
    if (count <= 16) {
        moe_q45_tile_rdna4<Q, K, rows, 1>((const Q *) x, y, dst_ids, t, dst, columns);
    } else {
        moe_q45_tile_rdna4<Q, K, rows, 2>((const Q *) x, y, dst_ids, t, dst, columns);
    }
#else
    GGML_UNUSED_VARS(x, y, dst_ids, tiles, dst, columns);
    NO_DEVICE_CODE;
#endif
}

// Q6_K down projection, K=512. Stage only the two activation tiles in LDS.
// Each 32-element activation block shares its scale across two integer dots.
static __global__ void __launch_bounds__(128) moe_q6_rdna4(
        const char * __restrict__ x, const int * __restrict__ y, const int * __restrict__ dst_ids,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tiles, float * __restrict__ dst, int columns) {
#if defined(RDNA4)
    using namespace ggml_cuda_mma;
    using AB = tile<16,  4, int, DATA_LAYOUT_I_MAJOR>;
    using C  = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;

    constexpr int stride = MMQ_TILE_Y_K;
    static_assert(QK_K == 256 && stride == 36);
    __shared__ int sy[2][32*stride];
    __shared__ int ids[32];
    const auto t = tiles[blockIdx.y];
    const int count = t.col_high - t.col_low;
    if (count == 0) {
        return;
    }
    const int tid = threadIdx.y*32 + threadIdx.x;
    const int row = blockIdx.x*64 + threadIdx.y*16 + threadIdx.x%16;
    if (tid < count) {
        ids[tid] = dst_ids[t.col_low + tid];
    }
    float sum[2][8] = {};
#pragma unroll 1
    for (int b = 0; b < 2; ++b) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int * src = y + ((2*b + h)*columns + t.col_low)*stride;
#pragma unroll
            for (int v = 0; v < 32*stride/4; v += 128) {
                if (v + tid < 32*stride/4) {
                    ggml_cuda_memcpy_1<16>(sy[h] + (v + tid)*4, src + (v + tid)*4);
                }
            }
        }
        __syncthreads();
        const block_q6_K & q = ((const block_q6_K *) x)[(t.expert*2048 + row)*2 + b];
        const float dA = float(q.d);
#pragma unroll 4
        for (int k = 0; k < 8; ++k) {
            AB a[2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int u = 2*(threadIdx.x/16) + i%2 + 4*(i/2);
                const int ql = get_int_b2(q.ql, k/4*16 + k%2*8 + u);
                const int qh = get_int_b2(q.qh, k/4*8 + u);
                const int lo = (ql >> (k%4/2*4)) & 0x0F0F0F0F;
                const int hi = (qh >> (2*(k%4))) & 0x03030303;
                a[i/2].x[i%2] = __vsub4(lo | (hi << 4), 0x20202020);
            }
            const int * yk = sy[k/4];
            const int sc0 = q.scales[2*k], sc1 = q.scales[2*k + 1];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int * ptr = yk + j*16*stride + 4 + (k%4)*8;
                AB b0, b1;
                load_ldmatrix(b0, ptr,     stride);
                load_ldmatrix(b1, ptr + 4, stride);
                C c0, c1;
                mma(c0, b0, a[0]);
                mma(c1, b1, a[1]);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const float dB = ((const float *) yk)[(j*16 + C::get_i(l))*stride + k%4];
                    const int c = __mul24(c0.x[l], sc0) + __mul24(c1.x[l], sc1);
                    sum[j][l] += float(c) * (dA*dB);
                }
                __builtin_amdgcn_sched_barrier(0x106);
            }
        }
        if (b == 0) {
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int col = j*16 + C::get_i(l);
            if (col < count) {
                dst[ids[col]*2048 + row] = sum[j][l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, dst_ids, tiles, dst, columns);
    NO_DEVICE_CODE;
#endif
}
