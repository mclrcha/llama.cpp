#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#if defined(GGML_USE_HIP)
#include "quantize.cuh"
#include "mma.cuh"
#include "quantize-unpack.cuh"
#include "unary.cuh"
#endif


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

#if defined(GGML_USE_HIP)
// Qwen4 HC_UP [256, 8192]. All four gates of a channel are consumed
// together. Stage 16 rows from each stream once for the block, then
// reduce the four sigmoid products in registers, keeping the MMQ order.
template<int nw, bool compact>
static __global__ void __launch_bounds__(nw*32) hc_up_mmq_rdna4(
        const block_q8_0 * __restrict__ w, const block_q8_1_mmq * __restrict__ y,
        const float * __restrict__ x, float * __restrict__ dst, float scale, int nt,
        const float * __restrict__ rms, const float * __restrict__ weight) {
#if defined(RDNA4)
    using namespace ggml_cuda_mma;
    using in = tile<16, 8, int, DATA_LAYOUT_I_MAJOR>;
    using acc = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;
    __shared__ int qs[64][68];
    __shared__ float ds[8][64];
    const int base = blockIdx.x * 16;
    const int lane = threadIdx.x;
#pragma unroll
    for (int j = 0; j < 64; j += nw) {
        const int row = j + threadIdx.y;
        const int offset = (row/16*2048 + base + row%16)*8;
        qs[row][lane]      = get_int_b2(w[offset + lane/8].qs, lane%8);
        qs[row][lane + 32] = get_int_b2(w[offset + lane/8 + 4].qs, lane%8);
    }
#pragma unroll
    for (int j = 0; j < 64; j += 4*nw) {
        const int row = j + 4*threadIdx.y + lane/8;
        ds[lane%8][row] = w[(row/16*2048 + base + row%16)*8 + lane%8].d;
    }
    __syncthreads();
    const int t0 = (blockIdx.y*nw + threadIdx.y)*16;
    if (t0 >= nt) {
        return;
    }
    const int t = t0 + lane%16;
    // Every lane must participate in the final WMMA tile. Duplicate the last
    // valid column for inactive lanes and discard it before reading x.
    const int token = min(t, nt - 1);
    float sum[4][8] = {};
#pragma unroll 2
    for (int k = 0; k < 8; ++k) {
        const auto & yb = y[(k/4)*nt + token];
        in b;
        ggml_cuda_memcpy_1<16>(b.x, yb.qs + (k%4)*32 + 16*(lane/16));
        const float d = yb.d4[k%4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            in a;
            load_ldmatrix(a, &qs[h*16][k*8], 68);
            acc c;
            mma(c, a, b);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                sum[h][l] += c.x[l]*ds[k][h*16 + acc::get_i(l)]*d;
            }
        }
    }
    if (t >= nt) {
        return;
    }
    const int col = base + acc::get_i(0);
    float out[8] = {};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float v[8];
        ggml_cuda_memcpy_1<16>(v,     x + (t*4 + h)*2048 + col);
        ggml_cuda_memcpy_1<16>(v + 4, x + (t*4 + h)*2048 + col + 4);
        if constexpr (compact) {
            // Recover the exact FP32 values only when HC_PRE consumes them.
            const float factor = rms[t*4 + h];
            float gamma[8];
            ggml_cuda_memcpy_1<16>(gamma,     weight + h*2048 + col);
            ggml_cuda_memcpy_1<16>(gamma + 4, weight + h*2048 + col + 4);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                v[l] = factor * v[l] * gamma[l];
            }
        }
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            out[l] += v[l] * (1.0f / (1.0f + expf(-sum[h][l])));
        }
    }
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        out[l] *= scale;
    }
    ggml_cuda_memcpy_1<16>(dst + t*2048 + col,     out);
    ggml_cuda_memcpy_1<16>(dst + t*2048 + col + 4, out + 4);
#else
    GGML_UNUSED_VARS(w, y, x, dst, scale, nt, rms, weight);
    NO_DEVICE_CODE;
#endif
}

// MMQ D4 uses FP32 scales and transposed blocks of 128 values.
static __device__ __forceinline__ void hc_store_mmq(block_q8_1_mmq * out, int nt, int row, int i, float value) {
    const float amax = warp_reduce_max<32>(fabsf(value));
    const float inv = 127.0f / amax;
    auto & block = out[(i/128)*nt + row];
    block.qs[i%128] = amax == 0.0f ? 0 : roundf(value * inv);
    if (i%32 == 0) {
        block.d4[i%128/32] = 1.0f / inv;
    }
}

// Keep all 260 scaled values for the injection view. The up projection
// consumes only the first 256 after SiLU.
static __device__ __forceinline__ float hc_scale_silu(const float * x, float * scaled, float scale, float bias) {
    const int row = blockIdx.x;
    const int i = threadIdx.x;
    const int j = row*260 + i;
    const float s = scale * x[j] + bias;
    scaled[j] = s;
    if (i < 4) {
        scaled[j + 256] = scale * x[j + 256] + bias;
    }
    return ggml_cuda_op_silu_single(s);
}

static __global__ void hc_silu_mmq_rdna4(const float * x, float * scaled, block_q8_1_mmq * out,
                                         float scale, float bias) {
    hc_store_mmq(out, gridDim.x, blockIdx.x, threadIdx.x, hc_scale_silu(x, scaled, scale, bias));
}

void ggml_cuda_hc_up_mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre,
                         const ggml_tensor * scale, const ggml_tensor * norm) {
    const auto * a = mm->src[1];
    const int nt = a->ne[1];
    ggml_cuda_pool_alloc<block_q8_1_mmq> temp(ctx.pool(), size_t(nt)*MATRIX_ROW_PADDING/QK8_1_MMQ);
    if (scale) {
        hc_silu_mmq_rdna4<<<nt, 256, 0, ctx.stream()>>>((const float *) scale->src[0]->data,
            (float *) scale->data, temp.get(), ggml_get_op_params_f32(scale, 0), ggml_get_op_params_f32(scale, 1));
    } else {
        quantize_mmq_q8_1_cuda(a->data, a->type, nullptr, temp.get(), GGML_TYPE_Q8_0, 256, 256, 256*nt, 256*nt,
                               MATRIX_ROW_PADDING, nt, 1, 1, ctx.stream());
    }
    CUDA_CHECK(cudaGetLastError());
    constexpr int nw = 8;
    const auto kernel = norm ? hc_up_mmq_rdna4<nw, true> : hc_up_mmq_rdna4<nw, false>;
    const auto * residual = norm ? norm->src[0]->src[0] : pre->src[0];
    kernel<<<dim3(128, (nt + 16*nw - 1)/(16*nw)), dim3(32, nw), 0, ctx.stream()>>>(
        (const block_q8_0 *) mm->src[0]->data, temp.get(), (const float *) residual->data,
        (float *) pre->data, ggml_get_op_params_f32(pre, 0), nt, norm ? (const float *) norm->data + nt*(8192 - 4) : nullptr,
        norm ? (const float *) norm->src[1]->data : nullptr);
    CUDA_CHECK(cudaGetLastError());
}

// Qwen4 uses four contiguous streams. Issue all four pairs of loads together and
// keep the accumulation order of dsv4_hc_pre, including the final scale.
static __global__ void hc_pre_gated_rdna4(const float * x, const float * gate, float * dst, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = (i / 2048) * (4 * 2048) + i % 2048;
    float sum = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int offset = base + h * 2048;
        const float w = 1.0f / (1.0f + expf(-gate[offset]));
        sum += x[offset] * w;
    }
    dst[i] = scale * sum;
}

// Match quantize_q8_1, including the sum of the unquantized inputs.
static __device__ __forceinline__ void hc_store_mmvq(block_q8_1 * out, int i, float value) {
    const float amax = warp_reduce_max<QK8_1>(fabsf(value));
    const float sum  = warp_reduce_sum<QK8_1>(value);
    const float d = amax / 127.0f;
    out[i / QK8_1].qs[i % QK8_1] = amax == 0.0f ? 0 : roundf(value / d);
    if (i % QK8_1 == 0) {
        out[i / QK8_1].ds = make_half2(d, sum);
    }
}

// Keep the compact SiLU output and pad its MMVQ copy to the row stride.
static __global__ void hc_silu_rdna4(const float * x, float * scaled, float * act, block_q8_1 * out,
                                     float scale, float bias) {
    const int row = blockIdx.x;
    const int i = threadIdx.x;
    const float value = hc_scale_silu(x, scaled, scale, bias);
    act[row*256 + i] = value;
    hc_store_mmvq(out, row*MATRIX_ROW_PADDING + i, value);
    for (int k = 256; k < MATRIX_ROW_PADDING; k += 256) {
        hc_store_mmvq(out, row*MATRIX_ROW_PADDING + k + i, 0.0f);
    }
}

void ggml_cuda_op_hc_silu(ggml_backend_cuda_context & ctx, ggml_tensor * scale, ggml_tensor * silu, void * mmvq) {
    const ggml_cuda_kernel_launch_params params(dim3(scale->ne[1]), dim3(256), 0, ctx.stream());
    ggml_cuda_kernel_launch(hc_silu_rdna4, params, (const float *) scale->src[0]->data,
        (float *) scale->data, (float *) silu->data, (block_q8_1 *) mmvq,
        ggml_get_op_params_f32(scale, 0), ggml_get_op_params_f32(scale, 1));
}

// Four contiguous streams, one block per stream and token. Keep the 1024-thread RMS reduction order
// while writing both the residual (used again by HC_POST) and the input to the down projection.
template<typename T, bool compact = false>
static __global__ void hc_post_rms_rdna4(
        const float * x, const float * residual, const float * post, const float * weight, float * dst, float * norm,
        const int64_t sp1, const float gate_out, const float eps, T * out) {
    const int row = blockIdx.x;
    const int it = row/4;
    const int i = threadIdx.x;
    const int64_t base = int64_t(row)*2048 + i;
    const int col = (row%4)*2048 + i;
    const float p = gate_out * (1.0f / (1.0f + expf(-post[it*sp1 + row%4])));
    float a = x[int64_t(it)*2048 + i] * p;
    float b = x[int64_t(it)*2048 + i + 1024] * p;
    a += residual[base];
    b += residual[base + 1024];
    dst[base] = a;
    dst[base + 1024] = b;
    __shared__ float sums[32];
    // The scalar norm loop rounds the first square before adding the second one.
    const float squares = fmaf(b, b, a*a);
    const float sum = block_reduce<block_reduce_method::SUM, 1024>(squares, sums);
    const float scale = rsqrtf(sum / 2048.0f + eps);
    if constexpr (compact) {
        // Reserve the tail of the norm allocation for four factors per token.
        if (i == 0) {
            norm[gridDim.x*(2048 - 1) + row] = scale;
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int offset = col + j*1024;
        float value;
        {
#pragma clang fp contract(off)
            value = scale * (j == 0 ? a : b) * weight[offset];
        }
        if constexpr (!compact) {
            norm[base + j*1024] = value;
        }
        if constexpr (std::is_same_v<T, block_q8_1>) {
            hc_store_mmvq(out, it*8192 + offset, value);
        } else if constexpr (std::is_same_v<T, block_q8_1_mmq>) {
            hc_store_mmq(out, gridDim.x/4, it, offset, value);
        }
    }
}

void ggml_cuda_op_hc_post_rms(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul,
                              void * mmvq, void * mmq, bool compact) {
    const ggml_tensor * post = dst->src[2]->src[0]->src[0];
    const ggml_tensor * norm = mul->src[0];
    const ggml_cuda_kernel_launch_params params(dim3(dst->ne[2]*4), dim3(1024), 0, ctx.stream());
    auto launch = [&](auto * out, auto mode) {
        const auto kernel = hc_post_rms_rdna4<std::remove_pointer_t<decltype(out)>, decltype(mode)::value>;
        ggml_cuda_kernel_launch(kernel, params,
            (const float *) dst->src[0]->data, (const float *) dst->src[1]->data, (const float *) post->data,
            (const float *) mul->src[1]->data, (float *) dst->data, (float *) mul->data,
            int64_t(post->nb[1]/sizeof(float)), ggml_get_op_params_f32(dst->src[2], 0), ggml_get_op_params_f32(norm, 0), out);
    };
    if (mmvq) {
        launch((block_q8_1 *) mmvq, std::false_type{});
    } else if (mmq) {
        if (compact) {
            launch((block_q8_1_mmq *) mmq, std::true_type{});
        } else {
            launch((block_q8_1_mmq *) mmq, std::false_type{});
        }
    } else {
        launch((void *) nullptr, std::false_type{});
    }
}
#endif

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else if constexpr (affine) {
            const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

#if defined(GGML_USE_HIP)
    if (gated && x->type == GGML_TYPE_F32 && n_embd == 2048 && hc == 4 && n_tokens <= INT_MAX/(4*2048) &&
            ggml_is_contiguous(x) && ggml_is_contiguous(weights) && ggml_is_contiguous(dst) &&
            GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) {
        ggml_cuda_kernel_launch(hc_pre_gated_rdna4, launch_params,
                (const float *) x->data, (const float *) weights->data, (float *) dst->data, scale);
        return;
    }
#endif

    auto kernel = gated ? dsv4_hc_pre<true, false, T> : (affine ? dsv4_hc_pre<false, true, T> : dsv4_hc_pre<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}
