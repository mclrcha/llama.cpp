#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmq-config.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

#if defined(GGML_USE_HIP)
#include "mmq-rdna4.cuh"
#endif

#include <climits>
#include <cstdint>

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_q_case<GGML_TYPE_TQ1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_q_case<GGML_TYPE_TQ2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

size_t ggml_cuda_mul_mat_q_src1_nbytes(const ggml_tensor * src0, const ggml_tensor * src1) {
    GGML_UNUSED(src0);
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    // Worst case of the padding in ggml_cuda_mul_mat_q (J <= 128, nthreads <= 512): the tile is picked later.
    const size_t padding = GGML_PAD(128*sizeof(block_q8_1_mmq), 512*sizeof(int));
    return src1->ne[3]*src1->ne[2] * src1->ne[1]*ne10_padded * sizeof(block_q8_1_mmq)/QK8_1_MMQ + padding;
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    return prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

#if defined(GGML_USE_HIP)
// The tile_spec list of mm_ids_helper keeps the tiles that contain a multiple of J in column order and puts the partial
// last tile of each expert in an extra section at the end (no prefix sum over the experts). With the row tiles innermost
// the blocks run in list order, so those extra tiles would run long after the other tiles of their expert, whose
// weights are then no longer in the cache. This rebuilds the list with the tiles of each expert consecutive, as the
// fork's earlier MoE tile list did (same tiles, so the same results); empty tiles pad the end. The extra tile of
// expert e always ends at the last column of e, which gives the expert bounds.
static __global__ void mmq_ids_sort_tiles(
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, const int nseams, const int n_experts, const int J,
        ggml_cuda_mm_id_tile_spec * __restrict__ sorted, const int ntj) {
    __shared__ int ends[1024];
    __shared__ int scan[1024];

    const int e = threadIdx.x;

    const int hi = e < n_experts ? tile_spec[nseams + e].col_high : 0;
    ends[e] = hi;
    __syncthreads();
    const int lo  = e == 0 ? 0 : ends[e - 1];
    const int cnt = e < n_experts ? (hi - lo + J - 1) / J : 0;

    scan[e] = cnt;
    __syncthreads();
    for (int off = 1; off < (int) blockDim.x; off <<= 1) {
        const int v = e >= off ? scan[e - off] : 0;
        __syncthreads();
        scan[e] += v;
        __syncthreads();
    }

    const int beg = scan[e] - cnt;
    for (int k = 0; k < cnt; ++k) {
        sorted[beg + k] = {e, lo + k*J, min(lo + (k + 1)*J, hi), /*padding =*/ 0};
    }

    const int total = scan[blockDim.x - 1];
    for (int i = total + e; i < ntj; i += blockDim.x) {
        sorted[i] = {0, 0, 0, /*padding =*/ 0};
    }
}
#endif

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const ggml_tensor * silu_gate, const ggml_tensor * silu_up,
        const void * src1_q8_1_pre) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    void        *  dst_d =                  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            if (cc == GGML_CUDA_CC_BLACKWELL && !fallback && ncols_opt <= 16 &&
                    (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K)) {
                ncols_opt = ncols_opt <= 8 ? 16 : 32;
            }
        }

#if defined(GGML_USE_HIP)
        // The narrow HC projections either have only 260 rows or a 256-value
        // reduction. Use 64x64 tiles to spread them across more RDNA4 CUs.
        if (!ids && !fusion && src0->type == GGML_TYPE_Q8_0 && ne11 >= 128 && GGML_CUDA_CC_IS_RDNA4(cc) &&
                ((ne00 == 8192 && ne01 == 260) || (ne00 == 256 && ne01 == 8192))) {
            ncols_opt = 64;
        }
#endif
        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        GGML_ASSERT(!src1_q8_1_pre || !use_native_fp4);
#if defined(GGML_USE_HIP)
        // Prefill: reuse the quantized input of a previous projection of the same activation.
        static const bool cache_enabled = [] {
            const char * value = getenv("GGML_HIP_MMQ_CACHE");
            return !value || std::atoi(value) != 0;
        }();
        if (cache_enabled && !src1_q8_1_pre && !silu_gate && !use_native_fp4 && ctx.mmvq_cache.enabled && ctx.curr_stream_no == 0 &&
                ne11 >= 64 && GGML_CUDA_CC_IS_RDNA4(cc)) {
            bool reused = false;
            // Worst-case padding so that projections with different tile sizes can share the slot.
            const size_t nbytes_cache = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1_mmq)/QK8_1_MMQ +
                GGML_PAD(128*sizeof(block_q8_1_mmq), 512*sizeof(int));
            GGML_ASSERT(nbytes_cache >= nbytes_src1_q8_1);
            char * cached = ctx.mmq_cache.acquire(src1, mmq_get_q8_1_ds_layout(src0->type), nbytes_cache, stream, reused);
            if (cached && !reused) {
                const int64_t s11 = src1->nb[1] / ts_src1;
                const int64_t s12 = src1->nb[2] / ts_src1;
                const int64_t s13 = src1->nb[3] / ts_src1;
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, cached, src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
                CUDA_CHECK(cudaGetLastError());
            }
            src1_q8_1_pre = cached;
        }
#endif
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
        if (!src1_q8_1_pre) {
            src1_q8_1.alloc(nbytes_src1_q8_1);
        }
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        if (!src1_q8_1_pre) {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
#if defined(GGML_USE_HIP)
                if (silu_gate) {
                    quantize_mmq_silu_cuda((const float *)silu_gate->data,(const float *)silu_up->data,
                        src1_q8_1.get(),src0->type,ne10,ne11,stream);
                } else
#endif
                {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
                }
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) (src1_q8_1_pre ? src1_q8_1_pre : src1_q8_1.ptr), nullptr, nullptr, dst_d, dst->type,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
    const int si1  = ids->nb[1] / ggml_element_size(ids);
    const int sis1 = nb12 / nb11;

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;

    // tile_spec: one tile per J_best seam of the compact columns, then at most one extra tile per expert, see mmid.cu
    const int ntj = ggml_cuda_mm_ids_n_tiles(ne02, ne_get_rows, J_best);

    ggml_cuda_pool_alloc<int32_t>                   ids_src1(ctx.pool());
    ggml_cuda_pool_alloc<int32_t>                   ids_dst(ctx.pool());
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool());
    ggml_cuda_pool_alloc<char>                      src1_q8_1(ctx.pool());

    int32_t                   * ids_src1_d  = nullptr;
    int32_t                   * ids_dst_d   = nullptr;
    ggml_cuda_mm_id_tile_spec * tile_spec_d = nullptr;
    char                      * src1_q8_1_d = nullptr;
    bool ids_cached = false; // expert maps (and tile_spec for this J_best) come from the previous projection
    bool q8_cached  = false; // quantized activations come from the previous projection

#if defined(GGML_USE_HIP)
    static const bool ids_cache_enabled = [] {
        const char * value = getenv("GGML_HIP_MMQ_IDS_CACHE");
        return !value || std::atoi(value) != 0;
    }();
    const bool nonnegative_ids = ggml_cuda_mm_ids_nonnegative(ids);
    if (nonnegative_ids && ids_cache_enabled && !use_native_fp4 && ctx.mmvq_cache.enabled && ctx.curr_stream_no == 0) {
        auto & cache = ctx.mmq_ids_cache;
        // Size for the largest tile (ids_dst padding) and smallest tile (tile_spec count).
        const size_t n_src1 = GGML_PAD(ne_get_rows*sizeof(int32_t), 256);
        const size_t n_dst  = GGML_PAD((ne_get_rows + 128)*sizeof(int32_t), 256);
        if (dedup_bcast) {
            const int64_t key[8] = { ne02, ne12, n_expert_used, ne11, si1, sis1, (int64_t) mmq_get_q8_1_ds_layout(src0->type), ne10_padded };
            const size_t n_tspec = GGML_PAD(((ne_get_rows + 8 - 1)/8 + ne02)*sizeof(ggml_cuda_mm_id_tile_spec), 256);
            const size_t n_q8    = ne12*n_expert_used*ne10_padded * sizeof(block_q8_1_mmq)/QK8_1_MMQ +
                GGML_PAD(128*sizeof(block_q8_1_mmq), 512*sizeof(int));
            GGML_ASSERT(n_q8 >= nbytes_src1_q8_1);
            GGML_ASSERT(J_best >= 8 && J_best <= 128);
            const size_t size = n_src1 + n_dst + n_tspec + n_q8;
            const bool hit = cache.hit(ids, src1, key) && cache.size >= size;
            char * buf = hit ? static_cast<char *>(cache.data) : cache.get(size, stream);
            if (buf) {
                ids_src1_d  = (int32_t *) buf;
                ids_dst_d   = (int32_t *) (buf + n_src1);
                tile_spec_d = (ggml_cuda_mm_id_tile_spec *) (buf + n_src1 + n_dst);
                src1_q8_1_d = buf + n_src1 + n_dst + n_tspec;
                ids_cached  = hit && cache.J == J_best;
                q8_cached   = hit;
                if (!hit) {
                    cache.set(ids, src1, key);
                }
                cache.J = J_best;
            }
        } else if (GGML_CUDA_CC_IS_RDNA4(cc) && ne11 == n_expert_used && sis1 == n_expert_used &&
                cache.valid && cache.J == J_best && cache.key[0] == ne02 && cache.key[1] == ne12 &&
                cache.key[2] == n_expert_used && cache.key[4] == si1 &&
                ggml_hip_mmvq_cache::same_data(cache.ids, ids)) {
            // The input row of a dense down projection is token*experts_used + slot,
            // exactly the cached destination row. Requantize the new activations.
            char * buf  = static_cast<char *>(cache.data);
            ids_dst_d   = (int32_t *) (buf + n_src1);
            ids_src1_d  = ids_dst_d;
            tile_spec_d = (ggml_cuda_mm_id_tile_spec *) (buf + n_src1 + n_dst);
            src1_q8_1_d = src1_q8_1.alloc(nbytes_src1_q8_1);
            ids_cached  = true;
        }
    }
#endif
    if (!ids_src1_d) {
        ids_src1_d  = ids_src1.alloc(ne_get_rows);
        ids_dst_d   = ids_dst.alloc(ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.
        tile_spec_d = tile_spec.alloc(ntj);
        src1_q8_1_d = src1_q8_1.alloc(nbytes_src1_q8_1);
    }

    if (!ids_cached) {
        ggml_cuda_launch_mm_ids_helper(ids, ids_src1_d, ids_dst_d, tile_spec_d,
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, dst->type, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    if (!q8_cached) {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1_d, src1_q8_1_d, src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1_d, src1_q8_1_d, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1_d, src1_q8_1_d, src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
#if defined(GGML_USE_HIP)
        } else if (silu_gate) {
            quantize_mmq_silu_cuda((const float *) silu_gate->data, (const float *) silu_up->data,
                src1_q8_1_d, src0->type, ne10, ne11_flat, stream, ids_src1_d);
#endif
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1_d, src1_q8_1_d, src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1_d, ids_dst_d, tile_spec_d, dst_d, dst->type,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device};

#if defined(GGML_USE_HIP)
    // Row tiles innermost with the tile_spec list in grid y: the order validated on RDNA4 for the fork's earlier MoE tile
    // list (GGML_HIP_MMQ_IDS_TILES=0: column tiles innermost).
    static const bool rows_inner = [] {
        const char * value = getenv("GGML_HIP_MMQ_IDS_TILES");
        return !value || std::atoi(value) != 0;
    }();
    args.rows_inner = rows_inner && GGML_CUDA_CC_IS_RDNA4(cc);

    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec_sorted(ctx.pool());
    if (nonnegative_ids && args.rows_inner && ne02 <= 1024 && !ggml_cuda_mm_ids_tiles_by_col(ne02, ne_get_rows, J_best) &&
            !ggml_cuda_mmq_get_stream_k(src0->type, J_best, fallback, cc, prec_src1)) {
        const int nseams = (ne_get_rows + J_best - 1) / J_best;
        mmq_ids_sort_tiles<<<1, 1024, 0, stream>>>(tile_spec_d, nseams, (int) ne02, J_best, tile_spec_sorted.alloc(ntj), ntj);
        CUDA_CHECK(cudaGetLastError());
        args.tile_spec = tile_spec_sorted.get();
    }

    // This path consumes the existing compact Q8_1 columns and tile list.
    // Keep layouts with holes, non-contiguous strides and fused epilogues on MMQ.
    if (args.rows_inner && nonnegative_ids && !fusion && ne02 == 256 && n_expert_used == 8 &&
            ne12 <= 1024 && ne03 == 1 && J_best == 32 && prec_src1 == GGML_PREC_Q8 &&
            dst->type == GGML_TYPE_F32 && ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        const dim3 block(32, 4);
        const dim3 grid(ne01/64, ntj);
        float * out = static_cast<float *>(args.dst);
        if (ne00 == 2048 && ne01 == 512 && src0->type == GGML_TYPE_Q4_K) {
            moe_q45_rdna4<block_q4_K, 2048, 512><<<grid, block, 0, stream>>>(
                args.x, args.y, args.ids_dst, args.tile_spec, out, ne_get_rows);
        } else if (ne00 == 2048 && ne01 == 512 && src0->type == GGML_TYPE_Q5_K) {
            moe_q45_rdna4<block_q5_K, 2048, 512><<<grid, block, 0, stream>>>(
                args.x, args.y, args.ids_dst, args.tile_spec, out, ne_get_rows);
        } else if (ne00 == 512 && ne01 == 2048 && src0->type == GGML_TYPE_Q5_K) {
            moe_q45_rdna4<block_q5_K, 512, 2048><<<grid, block, 0, stream>>>(
                args.x, args.y, args.ids_dst, args.tile_spec, out, ne_get_rows);
        } else if (ne00 == 512 && ne01 == 2048 && src0->type == GGML_TYPE_Q6_K) {
            moe_q6_rdna4<<<grid, block, 0, stream>>>(args.x, args.y, args.ids_dst, args.tile_spec, out, ne_get_rows);
        } else {
            ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
            return;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

bool ggml_cuda_should_use_mmq(const ggml_tensor * src0, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    const ggml_type type = src0->type;
    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            // MMQ configs exist for NVIDIA only.
            mmq_supported = !GGML_CUDA_CC_IS_AMD(cc);
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    // sm_80: MMQ saturates earlier than cuBLAS.
    if (cc == GGML_CUDA_CC_AMPERE && n_experts == 0) {
        switch (type) {
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_TQ1_0:
                return ne11 < 192;
            case GGML_TYPE_Q1_0:
                return ne11 < 512;
            case GGML_TYPE_Q2_0:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_TQ2_0:
                return ne11 < 384;
            default:
                return ne11 < 256;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // Dense K-quant / IQ4_XS matrices with at least GGML_HIP_BLAS_MIN_BATCH (1024) columns are dequantized to f16 and multiplied with
        // f32 accumulation (mmdq-rdna4.cu, or hipBLAS for shapes it does not cover): the per-sub-block scale epilogue keeps
        // their MMQ well below the f16 WMMA rate, and f16 activations are more precise than q8_1.
        // GGML_HIP_BLAS_TYPES overrides the type list (comma separated, "none" = always MMQ).
        static const std::array<bool, GGML_TYPE_COUNT> blas_types = [] {
            std::array<bool, GGML_TYPE_COUNT> sel{};
            const char * e = getenv("GGML_HIP_BLAS_TYPES");
            const std::string s = e ? e : "q4_K,q5_K,q6_K,iq4_xs";
            for (size_t p = 0; p < s.size();) {
                size_t q = s.find(',', p);
                q = q == std::string::npos ? s.size() : q;
                const std::string name = s.substr(p, q - p);
                for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
                    const char * tn = ggml_type_name((ggml_type) t);
                    if (tn && name == tn) {
                        sel[t] = true;
                    }
                }
                p = q + 1;
            }
            const char * iq4_xs = getenv("GGML_HIP_MMDQ_IQ4_XS");
            if (iq4_xs && std::atoi(iq4_xs) == 0) {
                sel[GGML_TYPE_IQ4_XS] = false;
            }
            return sel;
        }();
        static const int64_t blas_min_batch = [] {
            const char * e = getenv("GGML_HIP_BLAS_MIN_BATCH");
            return e ? (int64_t) atoll(e) : (int64_t) 1024;
        }();
        if (blas_types[type] && n_experts == 0) {
            if (ne11 >= blas_min_batch) {
                return false;
            }
#if defined(GGML_USE_HIP)
            // A 1024-token microbatch can end in a 1023-token projection. Use the
            // 256-column MMDQ tiles for smaller dense batches when more than 75%
            // of their columns are useful. Explicit tuning still takes precedence.
            static const bool auto_tiles = [] {
                const char * enabled = getenv("GGML_HIP_MMDQ");
                return (!enabled || std::atoi(enabled) != 0) && !getenv("GGML_HIP_BLAS_MIN_BATCH") &&
                    !getenv("GGML_HIP_MMDQ_CFG");
            }();
            if (auto_tiles && GGML_CUDA_CC_IS_RDNA4(cc) && ne11 >= 208 && ggml_cuda_is_muse_projection(src0) &&
                    ggml_is_contiguous(src0) && ne11 > 192*((ne11 + 255)/256)) {
                return false;
            }
#endif
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
