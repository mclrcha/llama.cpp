#include "common-arch.cuh"
#include "common-context.cuh"
#include "fusion.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "dsv4-hc.cuh"
#include "fp8.cuh"
#include "fattn-rdna4.cuh"
#include "quantize.cuh"
#include "cpy.cuh"
#include "mmdq-rdna4.cuh"
#include "gated_delta_net.cuh"
#include "getrows.cuh"
#include "inkling2.cuh"
#include "lightning-indexer.cuh"
#include "mm.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "rope.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"

#include <atomic>
#include <algorithm>
#include <cfloat>
#include <cstring>
#include <initializer_list>
#include <unordered_map>

static bool ggml_cuda_mm_has_scales(const ggml_tensor * mm) {
    return ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1);
}

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    const bool mixed_mmvq = is_mul_mat && !has_bias && !ggml_cuda_mm_has_scales(ffn_up) && !ggml_cuda_mm_has_scales(ffn_gate) &&
        ggml_cuda_can_fuse_mixed_mmvq(ffn_up->src[0], ffn_gate->src[0], ffn_up->src[1], glu);
    if (!mixed_mmvq && (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0]))) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f &&
        ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, dst->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) &&
                             (dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_cuda_mm_has_scales(up) || ggml_cuda_mm_has_scales(gate) ||
            ggml_cuda_mm_has_scales(shared_up) || ggml_cuda_mm_has_scales(shared_gate) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE || routed->type != shared->type ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

#if defined(GGML_USE_HIP)
// Prefill f32 projections with few output rows (GDN alpha and beta: 32 each) leave most of the GPU idle in BLAS (16
// workgroups). Two sibling projections of the same activations run as one strided batched GEMM at the first node; the
// second result waits in a context buffer until its own node, so no compute buffer memory is written early.
// GGML_HIP_F32_PAIR=0 off.
static bool ggml_cuda_f32_pair_ok(const ggml_tensor * t) {
    const ggml_tensor * w = t->src[0];
    const ggml_tensor * x = t->src[1];
    return t->op == GGML_OP_MUL_MAT && !ggml_cuda_mm_has_scales(t) && (t->flags & GGML_TENSOR_FLAG_COMPUTE) && w->type == GGML_TYPE_F32 &&
        x->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_is_contiguous(x) &&
        ggml_is_contiguous(t) && w->ne[2] == 1 && w->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1 &&
        w->ne[1] <= 64 && x->ne[1] >= 32 && w->buffer && !ggml_backend_buffer_is_host(w->buffer);
}

bool ggml_cuda_mul_mat_f32_pair(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = [] {
        const char * value = getenv("GGML_HIP_F32_PAIR");
        return !value || std::atoi(value) != 0;
    }();
    ggml_tensor * node = cgraph->nodes[i];
    auto & pair = ctx.f32_pair;
    cudaStream_t stream = ctx.stream();

    if (pair.partner == node) {
        CUDA_CHECK(cudaMemcpyAsync(node->data, (char *) pair.data + pair.offset, ggml_nbytes(node), cudaMemcpyDeviceToDevice, stream));
        pair.partner = nullptr;
        return true;
    }
    if (!enabled || ctx.curr_stream_no != 0 || !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) ||
            !ggml_cuda_f32_pair_ok(node)) {
        return false;
    }

    const ggml_tensor * w0 = node->src[0];
    const ggml_tensor * x  = node->src[1];
    ggml_tensor * other = nullptr;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 16; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_f32_pair_ok(t) && t->src[1] == x && ggml_are_same_shape(t->src[0], w0) && t->src[0]->nb[1] == w0->nb[1]) {
            other = t;
            break;
        }
    }
    if (!other) {
        return false;
    }

    const int64_t K = w0->ne[0];
    const int64_t N = w0->ne[1];
    const int64_t M = x->ne[1];
    const size_t  nbytes = 2*ggml_nbytes(node);
    if (pair.size < nbytes) {
        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        CUDA_CHECK(hipStreamIsCapturing(stream, &status));
        if (status != hipStreamCaptureStatusNone) {
            return false;
        }
        if (pair.data) {
            CUDA_CHECK(cudaFree(pair.data));
        }
        CUDA_CHECK(cudaMalloc(&pair.data, nbytes));
        pair.size = nbytes;
    }

    // batch 0 is the lower weight address so that the A stride is positive
    const bool node_first = w0->data < other->src[0]->data;
    const float * wa = (const float *) (node_first ? w0->data : other->src[0]->data);
    const float * wb = (const float *) (node_first ? other->src[0]->data : w0->data);
    const long long stride_a = wb - wa;
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    cublasHandle_t h = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(h, stream));
    CUBLAS_CHECK(cublasSgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
        &alpha, wa, w0->nb[1]/sizeof(float), stride_a,
        (const float *) x->data, x->nb[1]/sizeof(float), 0,
        &beta, (float *) pair.data, N, N*M, 2));

    const size_t off_node  = node_first ? 0 : ggml_nbytes(node);
    const size_t off_other = node_first ? ggml_nbytes(node) : 0;
    CUDA_CHECK(cudaMemcpyAsync(node->data, (char *) pair.data + off_node, ggml_nbytes(node), cudaMemcpyDeviceToDevice, stream));
    pair.partner = other;
    pair.offset  = off_other;
    return true;
}
#endif
// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // norm/neox/M-RoPE shaders have the fusion code (not vision)
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
            mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

// a BF16 rope written as F32 (flash attention reads Q as F32)
static bool ggml_cuda_should_fuse_rope_cpy(const ggml_tensor * rope, const ggml_tensor * cpy) {
    if (rope->op != GGML_OP_ROPE || cpy->op != GGML_OP_CPY || cpy->src[0] != rope) {
        return false;
    }

    if (rope->src[0]->type != GGML_TYPE_BF16 || rope->type != GGML_TYPE_BF16 || cpy->type != GGML_TYPE_F32) {
        return false;
    }

    // the kernel writes cpy with the strides of rope
    if (!ggml_is_contiguous(rope) || !ggml_is_contiguous(cpy)) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    return mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX ||
           mode == GGML_ROPE_TYPE_MROPE  || mode == GGML_ROPE_TYPE_IMROPE;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    // x is F32 or BF16, the norm weight is F32
    const ggml_type     type    = rms_norm->src[0]->type;
    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->type != type ||
        mul_src->type != GGML_TYPE_F32 || mul->type != type || rope->type != type) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (node_idx < n_nodes && nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP && ggml_get_op_params_f32(denom, 1) >= FLT_MAX;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (node_idx < n_nodes && nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1] &&
            ggml_get_op_params_f32(nodes[node_idx], 1) == 0.0f) {
        args.scale = true;
    }

    return true;
}

// the fused mat-vec kernels read a bias with the element strides of the result
static bool ggml_cuda_bias_has_dst_strides(const ggml_tensor * bias, const ggml_tensor * dst) {
    const size_t ts_bias = ggml_type_size(bias->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    if (bias->nb[0] != ts_bias || dst->nb[0] != ts_dst) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (bias->nb[i] / ts_bias != dst->nb[i] / ts_dst) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const ggml_tensor * may_alias,
                                          const bool          check_inputs) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                // src[1] of a CPY is the tensor it writes to, not an input
                if (!src || (src->op == GGML_OP_NONE && (!check_inputs || !src->buffer)) || src == may_alias ||
                    (may_alias && src->data == may_alias->data && src->type == may_alias->type &&
                     ggml_nbytes(src) == ggml_nbytes(may_alias) && ggml_is_contiguous(src) && ggml_is_contiguous(may_alias)) ||
                    (cgraph->nodes[j]->op == GGML_OP_CPY && src_idx == 1)) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    // the experts, the products, the views and the sums are all F32 or all BF16, the router weights F32
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || (first->type != GGML_TYPE_F32 && first->type != GGML_TYPE_BF16) || !ggml_is_contiguous(first)) {
        return false;
    }
    const ggml_type act_type = first->type;

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == mul->type && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == act_type && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != act_type || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != act_type) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            // mmvq quantizes src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up, ffn_gate) && ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, src1_quantized ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_cpy_ops      = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CPY };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_cpy_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * cpy      = cgraph->nodes[node_idx + 3];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) && ggml_cuda_should_fuse_rope_cpy(rope, cpy)) {
            // the cpy is allocated after the rope, it may reuse an input that only the fused nodes read (e.g. pos)
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, nullptr, true);
        }
        return false;
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, x_in_place ? x : nullptr);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rope_cpy_ops = { GGML_OP_ROPE, GGML_OP_CPY };

    if (is_equal(rope_cpy_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rope = cgraph->nodes[node_idx];
        const ggml_tensor * cpy  = cgraph->nodes[node_idx + 1];

        // normal rope stores a pair of F32 values with one 8-byte store
        const bool aligned = ((const int32_t *) rope->op_params)[2] != GGML_ROPE_TYPE_NORMAL || ggml_cuda_is_aligned(cpy, 2*sizeof(float));

        if (ggml_cuda_should_fuse_rope_cpy(rope, cpy) && aligned) {
            // the cpy is allocated after the rope, it may reuse an input that only the rope reads (e.g. pos)
            int out_nodes[] = { node_idx + 1 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, nullptr, true);
        }
        return false;
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == scale_out->type &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == scale_out->type &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if ((ssm_conv->type != GGML_TYPE_F32 && ssm_conv->type != GGML_TYPE_BF16) || silu->type != ssm_conv->type) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if ((ssm_conv->type != GGML_TYPE_F32 && ssm_conv->type != GGML_TYPE_BF16) || add->type != ssm_conv->type ||
            silu->type != ssm_conv->type) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

#if defined(GGML_USE_HIP)
// The concat is complete before these copies, so snapshot destinations may alias its original inputs.
static int ggml_cuda_try_concat_copy_batch(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int first) {
    const ggml_tensor * initial = graph->nodes[first]->src[0];
    const ggml_tensor * concat = initial ? initial->view_src : nullptr;
    if (ggml_cuda_info().device_count != 1 || !concat || concat->op != GGML_OP_CONCAT || concat->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(concat) || concat->ne[2] != 1 || concat->ne[3] != 1) {
        return 0;
    }
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t ap = reinterpret_cast<uintptr_t>(a->data);
        const uintptr_t bp = reinterpret_cast<uintptr_t>(b->data);
        return ap <= bp ? bp - ap < ggml_nbytes(a) : ap - bp < ggml_nbytes(b);
    };
    const ggml_tensor * sources[4]{};
    const ggml_tensor * destinations[4]{};
    int count = 0;
    int skip = 0;
    for (int j = first; j < graph->n_nodes && count < 4; ++j) {
        const ggml_tensor * node = graph->nodes[j];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (node->op != GGML_OP_CPY) {
            break;
        }
        const ggml_tensor * src = node->src[0];
        const ggml_tensor * dst = node->src[1];
        if (!src || !dst || src->view_src != concat || src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                !src->data || !dst->data || node->data != dst->data || src->ne[0] < 1 || src->ne[0] > 32 ||
                src->ne[2] != 1 || src->ne[3] != 1 || src->nb[0] != sizeof(float) ||
                ggml_nelements(src) <= 0 || ggml_nelements(src) > INT32_MAX ||
                !ggml_is_contiguous(dst) || ggml_nelements(src) != ggml_nelements(dst) || overlaps(concat, dst)) {
            break;
        }
        ggml_backend_buffer_t src_buffer = concat->view_src ? concat->view_src->buffer : concat->buffer;
        ggml_backend_buffer_t dst_buffer = dst->view_src ? dst->view_src->buffer : dst->buffer;
        if (!src_buffer || !dst_buffer || src_buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
                dst_buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) {
            break;
        }
        if (count && !ggml_are_same_shape(src, sources[0])) {
            break;
        }
        bool disjoint = true;
        for (int k = 0; k < count; ++k) {
            disjoint = disjoint && !overlaps(dst, destinations[k]);
        }
        if (!disjoint) {
            break;
        }
        sources[count] = src;
        destinations[count] = dst;
        ++count;
        skip = j - first;
    }
    if (count < 2) {
        return 0;
    }
    ggml_cuda_cpy_f32_batch(ctx, sources, destinations, count);
    return skip;
}
#endif

#if defined(GGML_USE_HIP)
// Structure of the GDN gate nodes fused by ggml_cuda_try_gdn_gates (both node orders): returns the shared input and the
// two outputs. graph_optimize keeps the input alive until the outputs are written so that the kernel writes them directly.
static bool ggml_cuda_gdn_gates_nodes(const ggml_cgraph * graph, int i, const ggml_tensor *& x, const ggml_tensor *& gate_out,
        const ggml_tensor *& beta_out) {
    static const ggml_op patterns[2][9] = {
        {GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
         GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY},
        {GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_MUL_MAT,
         GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_NONE},
    };
    static const int positions[2][10] = {{0,6,1,7,2,3,4,5,8,9}, {3,0,4,1,5,6,7,7,2,8}};
    for (int p = 0; p < 2; ++p) {
        const auto & pos = positions[p];
        if (i + pos[9] > graph->n_nodes) { continue; }
        bool match = true;
        for (int j = 0; j < pos[9] && match; ++j) { match = graph->nodes[i+j]->op == patterns[p][j]; }
        if (!match) { continue; }
        const ggml_tensor * alpha = graph->nodes[i+pos[0]];
        const ggml_tensor * beta  = graph->nodes[i+pos[1]];
        if (ggml_cuda_mm_has_scales(alpha) || ggml_cuda_mm_has_scales(beta) || alpha->src[1] != beta->src[1]) { continue; }
        x = alpha->src[1];
        gate_out = graph->nodes[i+pos[7]];
        beta_out = graph->nodes[i+pos[8]];
        return true;
    }
    return false;
}

// A single projection supplies strided beta and alpha views in Qwen4.
static int ggml_cuda_try_packed_gates(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    const auto * add = graph->nodes[i];
    if (add->ne[0] != 32 || !ggml_is_matrix(add) || add->ne[1] > INT_MAX/64 || i+4 >= graph->n_nodes) { return 0; }
    const ggml_op ops[] = {GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY};
    const int outputs[] = {i+2, i+3, i+4};
    if (!ggml_can_fuse_subgraph(graph, i, 5, ops, outputs, 3)) { return 0; }
    const auto * softplus = graph->nodes[i+1];
    auto * gate = graph->nodes[i+2];
    auto * beta = graph->nodes[i+4];
    if (softplus->src[0] != add || ggml_get_unary_op(softplus) != GGML_UNARY_OP_SOFTPLUS ||
            gate->src[0] != softplus || graph->nodes[i+3]->src[0] != gate ||
            ggml_get_unary_op(beta) != GGML_UNARY_OP_SIGMOID) { return 0; }
    const auto * a = add->src[0];
    const auto * b = beta->src[0];
    if (a->op != GGML_OP_VIEW || b->op != GGML_OP_VIEW || a->src[0] != b->src[0] ||
            a->nb[0] != sizeof(float) || a->nb[1] != 64*sizeof(float) ||
            b->ne[0] != 1 || b->ne[1] != 32 || b->ne[2] != add->ne[1] || b->ne[3] != 1 ||
            b->nb[1] != sizeof(float) || b->nb[2] != 64*sizeof(float) ||
            !ggml_are_same_shape(a, gate) || !ggml_are_same_shape(b, beta) ||
            add->src[1]->ne[0] != 32 || !ggml_is_vector(add->src[1]) ||
            gate->src[1]->ne[0] != 32 || !ggml_is_vector(gate->src[1])) { return 0; }
    for (const ggml_tensor * t : {add->src[0], beta->src[0], add->src[1], gate->src[1], gate, beta}) {
        if (t->type != GGML_TYPE_F32 || !t->buffer || t->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
                (t != a && t != b && !ggml_is_contiguous(t))) { return 0; }
    }
    const int writes[] = {i+2, i+4};
    const uintptr_t g = reinterpret_cast<uintptr_t>(gate->data);
    const uintptr_t b_out = reinterpret_cast<uintptr_t>(beta->data);
    if ((g < b_out + ggml_nbytes(beta) && b_out < g + ggml_nbytes(gate)) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i, 5, writes, 2, nullptr, true)) { return 0; }
    ggml_cuda_gdn_packed_gates(ctx, add, gate, beta);
    return 4;
}

static int ggml_cuda_try_gdn_gates(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    static const int mode = [] {
        const char * value = getenv("GGML_HIP_GDN_GATES");
        return value ? std::atoi(value) : 2;
    }();
    if (!mode || ctx.curr_stream_no != 0 || !ctx.mmvq_cache.enabled ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) { return 0; }
    const auto * first = graph->nodes[i];
    if (first->op == GGML_OP_ADD) { return ggml_cuda_try_packed_gates(ctx, graph, i); }
    if (first->op != GGML_OP_MUL_MAT) { return 0; }
    const bool q8 = mode >= 2 && first->src[0]->type == GGML_TYPE_Q8_0 &&
        first->src[0]->ne[0] == 5120 && first->ne[0] == 48;
    const bool f32 = first->src[0]->type == GGML_TYPE_F32 && first->src[0]->ne[0] == 2048;
    if ((!q8 && !f32) || first->ne[0] < 16 || first->ne[0] > 128 ||
            first->ne[1] < 1 || first->ne[1] > (q8 ? 8 : 4) || first->ne[2] != 1 || first->ne[3] != 1) { return 0; }
    const ggml_op patterns[2][9] = {
        {GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
         GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY},
        {GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_MUL_MAT,
         GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_NONE},
    };
    // alpha, beta, alpha view, beta view, bias add, softplus, scale, gate output, beta output, count
    const int positions[2][10] = {{0,6,1,7,2,3,4,5,8,9}, {3,0,4,1,5,6,7,7,2,8}};
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t x = reinterpret_cast<uintptr_t>(a->data), y = reinterpret_cast<uintptr_t>(b->data);
        return x < y + ggml_nbytes(b) && y < x + ggml_nbytes(a);
    };
    auto local = [&](const ggml_tensor * t) {
        return t && t->buffer && t->buffer->buft == ggml_backend_cuda_buffer_type(ctx.device) &&
               t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
    };
    auto local_weight = [&](const ggml_tensor * t) {
        return t && t->buffer && t->buffer->buft == ggml_backend_cuda_buffer_type(ctx.device) &&
               t->type == first->src[0]->type && ggml_is_contiguous(t);
    };
    for (int p = 0; p < 2; ++p) {
        const auto & pos = positions[p];
        const int count = pos[9];
        if (i + count > graph->n_nodes) { continue; }
        bool match = true;
        for (int j = 0; j < count; ++j) {
            auto * t = graph->nodes[i+j];
            if (t->op != patterns[p][j] || !local(t) ||
                    (t->op != GGML_OP_RESHAPE && !(t->flags & GGML_TENSOR_FLAG_COMPUTE))) { match = false; break; }
        }
        if (!match) { continue; }
        auto at = [&](int n) { return graph->nodes[i+pos[n]]; };
        auto * alpha = at(0); auto * beta = at(1);
        if (ggml_cuda_mm_has_scales(alpha) || ggml_cuda_mm_has_scales(beta)) { continue; }
        auto * av = at(2); auto * bv = at(3);
        auto * add = at(4); auto * soft = at(5); auto * mul = at(6);
        auto * gate_out = at(7); auto * beta_out = at(8);
        const auto * x = alpha->src[1];
        const auto * bias = add->src[1]; const auto * scale = mul->src[1];
        const int64_t heads = alpha->ne[0], tokens = alpha->ne[1];
        if (beta->src[1] != x || !ggml_are_same_shape(alpha, beta) ||
                !ggml_are_same_shape(alpha->src[0], beta->src[0]) ||
                av->src[0] != alpha || bv->src[0] != beta || add->src[0] != av ||
                soft->src[0] != add || ggml_get_unary_op(soft) != GGML_UNARY_OP_SOFTPLUS ||
                mul->src[0] != soft || beta_out->src[0] != bv ||
                ggml_get_unary_op(beta_out) != GGML_UNARY_OP_SIGMOID ||
                (gate_out != mul && gate_out->src[0] != mul) ||
                av->ne[0] != heads || av->ne[1] != tokens || av->ne[2] != 1 || av->ne[3] != 1 ||
                bv->ne[0] != 1 || bv->ne[1] != heads || bv->ne[2] != tokens || bv->ne[3] != 1 ||
                !local_weight(alpha->src[0]) || !local_weight(beta->src[0]) || !local(x) || !local(bias) || !local(scale) ||
                alpha->src[0]->ne[2] != 1 || alpha->src[0]->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
                ggml_nelements(bias) != heads || bias->ne[0] != heads ||
                ggml_nelements(scale) != heads || scale->ne[0] != heads || overlaps(gate_out, beta_out)) { continue; }
        const int outputs[] = {i+pos[7], i+pos[8]};
        if (!ggml_can_fuse_subgraph(graph, i, count, patterns[p], outputs, 2)) { continue; }
        // Staging permits final output aliases. Earlier writes must not change a later input.
        const ggml_tensor * inputs[] = {alpha->src[0], beta->src[0], x, bias, scale};
        const int reads[] = {pos[0], pos[1], std::max(pos[0], pos[1]), pos[4], pos[6]};
        for (int j = 0; j < count && match; ++j) {
            auto * t = graph->nodes[i+j];
            if (t->op == GGML_OP_RESHAPE) { continue; }
            for (int n = 0; n < 5; ++n) {
                if (j < reads[n] && overlaps(t, inputs[n])) { match = false; break; }
            }
        }
        if (!match) { continue; }
        static const bool direct_enabled = [] {
            const char * value = getenv("GGML_HIP_GDN_DIRECT_GATES");
            return !value || std::atoi(value) != 0;
        }();
        bool direct = direct_enabled;
        for (const auto * source : inputs) {
            if (overlaps(gate_out, source) || overlaps(beta_out, source)) { direct = false; }
        }
        ggml_cuda_pool_alloc<float> staged(ctx.pool());
        float * gate_data = direct ? static_cast<float *>(gate_out->data) : staged.alloc(2 * heads * tokens);
        float * beta_data = direct ? static_cast<float *>(beta_out->data) : gate_data + heads * tokens;
        if (q8) { ggml_cuda_gdn_gates_q8(ctx, alpha->src[0], beta->src[0], x, bias, scale, gate_data, beta_data); }
        else { ggml_cuda_gdn_gates_f32(ctx, alpha->src[0], beta->src[0], x, bias, scale, gate_data, beta_data); }
        if (!direct) {
            ggml_tensor gate_tmp = *gate_out, beta_tmp = *beta_out;
            gate_tmp.data = gate_data; beta_tmp.data = beta_data;
            for (ggml_tensor * t : {&gate_tmp, &beta_tmp}) {
                t->ne[0] = heads * tokens;
                t->ne[1] = t->ne[2] = t->ne[3] = 1;
                t->nb[0] = sizeof(float);
                t->nb[1] = t->nb[2] = t->nb[3] = heads * tokens * sizeof(float);
            }
            const ggml_tensor * sources[] = {&gate_tmp, &beta_tmp};
            const ggml_tensor * destinations[] = {gate_out, beta_out};
            ggml_cuda_cpy_f32_batch(ctx, sources, destinations, 2);
        }
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true)) { GGML_LOG_INFO("HIP GDN gates fused: heads=%lld tokens=%lld\n", (long long)heads, (long long)tokens); }
        return count - 1;
    }
    return 0;
}
#endif

#if defined(GGML_USE_HIP)
static int ggml_cuda_try_rms_scale(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    static const bool enabled = [] {
        const char * value = getenv("GGML_HIP_RMS_SCALE");
        return !value || std::atoi(value) != 0;
    }();
    if (!enabled || ctx.curr_stream_no != 0 || !ctx.mmvq_cache.enabled || i+2 > graph->n_nodes ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) { return 0; }
    auto * norm = graph->nodes[i];
    auto * scale = graph->nodes[i+1];
    if (norm->op != GGML_OP_RMS_NORM || scale->op != GGML_OP_SCALE || scale->src[0] != norm ||
            !(norm->flags & GGML_TENSOR_FLAG_COMPUTE) || !(scale->flags & GGML_TENSOR_FLAG_COMPUTE)) { return 0; }
    const auto * x = norm->src[0];
    if (x->ne[0] != 128 || x->ne[1] > 64 || x->ne[2] > 8 || x->ne[3] != 1 || x->nb[0] != sizeof(float) ||
            !ggml_is_contiguous(norm) || !ggml_is_contiguous(scale) || !ggml_are_same_shape(norm, scale)) { return 0; }
    for (const ggml_tensor * t : {x, static_cast<const ggml_tensor *>(norm), static_cast<const ggml_tensor *>(scale)}) {
        if (t->type != GGML_TYPE_F32 || !t->buffer || t->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) { return 0; }
    }
    const ggml_op ops[] = {GGML_OP_RMS_NORM, GGML_OP_SCALE};
    const int output = i+1;
    if (!ggml_can_fuse_subgraph(graph, i, 2, ops, &output, 1)) { return 0; }
    const uintptr_t a = reinterpret_cast<uintptr_t>(x->data), b = reinterpret_cast<uintptr_t>(scale->data);
    if (a < b + ggml_nbytes(scale) && b < a + ggml_nbytes(x) && (a != b || !ggml_is_contiguous(x))) { return 0; }
    ggml_cuda_op_rms_norm_scale_128(ctx, norm, scale);
    return 1;
}
#endif

#if defined(GGML_USE_HIP)
static int ggml_cuda_try_rms_pair(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    static const bool enabled = [] {
        const char * value = getenv("GGML_HIP_RMS_SCALE");
        return !value || std::atoi(value) >= 2;
    }();
    if (!enabled || ctx.curr_stream_no != 0 || !ctx.mmvq_cache.enabled || i+4 > graph->n_nodes ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) { return 0; }
    const bool view = graph->nodes[i+2]->op == GGML_OP_VIEW;
    const int second = i + 2 + int(view), count = 4 + int(view);
    if (i+count > graph->n_nodes) { return 0; }
    // Prefill (GDN q/k L2 norms of 2048 tokens) uses the same kernel; GGML_HIP_PREFILL_RMS_PAIR=0 limits it to decode.
    static const bool prefill = [] {
        const char * value = getenv("GGML_HIP_PREFILL_RMS_PAIR");
        return !value || std::atoi(value) != 0;
    }();
    const int64_t max_tokens = prefill ? 65535 : 4;
    auto valid = [&](const ggml_tensor * norm, const ggml_tensor * scale) {
        if (norm->op != GGML_OP_RMS_NORM || scale->op != GGML_OP_SCALE || scale->src[0] != norm ||
                !(norm->flags & GGML_TENSOR_FLAG_COMPUTE) || !(scale->flags & GGML_TENSOR_FLAG_COMPUTE)) { return false; }
        const auto * x = norm->src[0];
        if (x->ne[0] != 128 || x->ne[1] > 64 || x->ne[2] > max_tokens || x->ne[3] != 1 || x->nb[0] != sizeof(float) ||
                !ggml_is_contiguous(norm) || !ggml_is_contiguous(scale) || !ggml_are_same_shape(norm, scale)) { return false; }
        for (const auto * t : {x, norm, scale}) {
            if (t->type != GGML_TYPE_F32 || !t->buffer || t->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) { return false; }
        }
        return true;
    };
    auto * a = graph->nodes[i]; auto * sa = graph->nodes[i+1];
    auto * b = graph->nodes[second]; auto * sb = graph->nodes[second+1];
    if (!valid(a, sa) || !valid(b, sb) || !ggml_are_same_shape(a, b)) { return 0; }
    const ggml_op ops[] = {GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE};
    const int nodes[] = {i, i+1, second, second+1};
    const int outputs[] = {i+1, second+1};
    // A view only describes the second input; no tensor storage is removed for it.
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 4, ops, outputs, 2)) { return 0; }
    auto overlaps = [](const ggml_tensor * x, const ggml_tensor * y) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(x->data), b = reinterpret_cast<uintptr_t>(y->data);
        return a < b + ggml_nbytes(y) && b < a + ggml_nbytes(x);
    };
    if (overlaps(sa, sb) || overlaps(a, b->src[0]) || overlaps(sa, b->src[0]) || overlaps(sb, a->src[0])) { return 0; }
    for (int j = 0; j < 2; ++j) {
        const auto * src = j ? b->src[0] : a->src[0];
        const auto * dst = j ? sb : sa;
        if (overlaps(src, dst) && (src->data != dst->data || !ggml_is_contiguous(src))) { return 0; }
    }
    ggml_cuda_op_rms_norm_scale_pair_128(ctx, a, sa, b, sb);
    return count-1;
}
#endif

#if defined(GGML_USE_HIP)
// moe: the MoE weighted reduction that produces the first addend; its output is then computed inside the fused kernel.
static int ggml_cuda_try_residual_rms(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i,
        const ggml_cuda_moe_weighted_reduction_match * moe = nullptr) {
    static const int mode = [] {
        const char * value = getenv("GGML_HIP_RESIDUAL_RMS");
        return value ? std::atoi(value) : 3;
    }();
    if (!mode || ctx.curr_stream_no != 0 || !ctx.mmvq_cache.enabled || i+3 > graph->n_nodes ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) { return 0; }
    const bool gated = mode >= 3 && i+6 <= graph->n_nodes &&
        graph->nodes[i]->op == GGML_OP_UNARY && ggml_get_unary_op(graph->nodes[i]) == GGML_UNARY_OP_SIGMOID &&
        graph->nodes[i+1]->op == GGML_OP_MUL && graph->nodes[i+1]->src[1] == graph->nodes[i] &&
        graph->nodes[i+2]->op == GGML_OP_ADD && graph->nodes[i+2]->src[1] == graph->nodes[i+1];
    const int prefix = gated ? 2 : 0;
    const bool chain = mode >= 2 && i+prefix+4 <= graph->n_nodes &&
        graph->nodes[i+prefix]->op == GGML_OP_ADD && graph->nodes[i+prefix+1]->op == GGML_OP_ADD &&
        graph->nodes[i+prefix+1]->src[0] == graph->nodes[i+prefix];
    if (gated && !chain) { return 0; }
    if (moe && !gated) { return 0; }
    auto * gated_mul = gated ? graph->nodes[i+1] : nullptr;
    auto * first = chain ? graph->nodes[i+prefix] : nullptr;
    if (moe) {
        // the reduction output is not written: the chain's first addition must be its only consumer
        if (first->src[0] != moe->dst || moe->expert_scale || moe->dst->ne[0] != first->ne[0] ||
                moe->dst->ne[1] != first->ne[1] || !ggml_is_contiguous(moe->experts) || !ggml_is_contiguous(moe->weights)) {
            return 0;
        }
        for (int k = i; k < graph->n_nodes; ++k) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (graph->nodes[k]->src[s] == moe->dst && graph->nodes[k] != first) { return 0; }
            }
        }
        if (moe->dst->flags & GGML_TENSOR_FLAG_OUTPUT) { return 0; }
    }
    const int offset = prefix + (chain ? 1 : 0);
    auto * add = graph->nodes[i+offset]; auto * norm = graph->nodes[i+offset+1]; auto * mul = graph->nodes[i+offset+2];
    // Prefill rows use the same kernel (one block per token); GGML_HIP_PREFILL_RESIDUAL_RMS=0 limits it to decode.
    static const bool prefill = [] {
        const char * value = getenv("GGML_HIP_PREFILL_RESIDUAL_RMS");
        return !value || std::atoi(value) != 0;
    }();
    if (add->op != GGML_OP_ADD || norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL ||
            norm->src[0] != add || mul->src[0] != norm ||
            (add->ne[0] != 2048 && add->ne[0] != 5120) || add->ne[1] < 1 || add->ne[1] > (prefill ? 65535 : 4) ||
            add->ne[2] != 1 || add->ne[3] != 1) { return 0; }
    const auto * weight = mul->src[1];
    if (!ggml_are_same_shape(add, add->src[0]) || !ggml_are_same_shape(add, add->src[1]) ||
            !ggml_are_same_shape(add, mul) || weight->ne[0] != add->ne[0] || ggml_nelements(weight) != add->ne[0]) { return 0; }
    for (const ggml_tensor * t : {static_cast<const ggml_tensor *>(add), static_cast<const ggml_tensor *>(norm),
            static_cast<const ggml_tensor *>(mul), static_cast<const ggml_tensor *>(add->src[0]),
            static_cast<const ggml_tensor *>(add->src[1]), weight}) {
        if (!t->buffer || t->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
                t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) { return 0; }
    }
    if (first) {
        for (const ggml_tensor * t : {static_cast<const ggml_tensor *>(first),
                static_cast<const ggml_tensor *>(first->src[0]), static_cast<const ggml_tensor *>(first->src[1])}) {
            if (!t->buffer || t->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
                    t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_are_same_shape(add, t)) { return 0; }
        }
    }
    if (gated_mul) {
        if (!ggml_are_same_shape(add, gated_mul) || !ggml_are_same_shape(add, gated_mul->src[0])) { return 0; }
        for (const ggml_tensor * t : {static_cast<const ggml_tensor *>(gated_mul),
                static_cast<const ggml_tensor *>(gated_mul->src[0]), static_cast<const ggml_tensor *>(gated_mul->src[1]),
                static_cast<const ggml_tensor *>(gated_mul->src[1]->src[0])}) {
            if (!t->buffer || t->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
                    t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) { return 0; }
        }
        const auto * gate = gated_mul->src[1];
        if (gate->ne[0] != 1 || gate->ne[1] != add->ne[1] || gate->ne[2] != 1 || gate->ne[3] != 1) { return 0; }
    }
    const ggml_op ops[] = {GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL};
    const int outputs[] = {i+offset, i+offset+2};
    if (!ggml_can_fuse_subgraph(graph, i, 3+offset, ops+3-offset, outputs, 2)) { return 0; }
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t x = reinterpret_cast<uintptr_t>(a->data), y = reinterpret_cast<uintptr_t>(b->data);
        return x < y + ggml_nbytes(b) && y < x + ggml_nbytes(a);
    };
    if (overlaps(add, mul) || overlaps(add, norm) || overlaps(add, weight) || overlaps(mul, weight)) { return 0; }
    if (first && (overlaps(first, add->src[1]) || overlaps(first, weight))) { return 0; }
    const auto * input = first ? first : add;
    for (const auto * dst : {add, mul}) {
        for (const auto * src : {input->src[0], input->src[1], add->src[1]}) {
            if (overlaps(dst, src) && dst->data != src->data) { return 0; }
        }
    }
    if (gated_mul) {
        const auto * gate = gated_mul->src[1];
        const auto * raw_gate = gate->src[0];
        for (const auto * t : {first->src[0], gated_mul->src[0], add->src[1], const_cast<ggml_tensor *>(weight)}) {
            if (overlaps(gate, t)) { return 0; }
        }
        for (const auto * t : {first->src[0], add->src[1], const_cast<ggml_tensor *>(weight)}) {
            if (overlaps(gated_mul, t)) { return 0; }
        }
        for (const auto * dst : {add, mul}) {
            if (overlaps(dst, raw_gate) ||
                (overlaps(dst, gated_mul->src[0]) && dst->data != gated_mul->src[0]->data)) { return 0; }
        }
    }
    // Decode: write the Q8_1 copy of the normalized output for the following matrix-vector products.
    static const bool quantize = [] {
        const char * value = getenv("GGML_HIP_RESIDUAL_RMS_Q8");
        return !value || std::atoi(value) != 0;
    }();
    void * quantized = nullptr;
    if (quantize && size_t(add->ne[1])*(add->ne[0]/QK8_1)*sizeof(block_q8_1) <= ctx.mmvq_cache.capacity) {
        quantized = ctx.mmvq_cache.reserve(mul);
    }
    // Prefill: also write the MMQ inputs of the following projections (both scale layouts) into the MMQ cache.
    static const bool mmq_out = [] {
        const char * value = getenv("GGML_HIP_PREFILL_RESIDUAL_MMQ");
        return !value || std::atoi(value) != 0;
    }();
    void * f16 = nullptr;
    static const bool f16_out = [] { const char * e = getenv("GGML_HIP_RESIDUAL_F16"); return !e || atoi(e) != 0; }();
    static const bool f16_cache = [] { const char * e = getenv("GGML_HIP_MMDQ_F16_CACHE"); return !e || atoi(e) != 0; }();
    if (f16_out && f16_cache && !moe && !quantized && add->ne[1] >= 64 && ctx.stream_context().concurrent_events.empty() &&
            ggml_cuda_mmdq_layout(mul) == 0) {
        int j = i+offset+3;
        while (j < graph->n_nodes && ggml_cuda_is_view_or_noop(graph->nodes[j])) { ++j; }
        const auto * next = j < graph->n_nodes ? graph->nodes[j] : nullptr;
        if (next && next->op == GGML_OP_MUL_MAT && next->src[1] == mul &&
                !ggml_cuda_should_use_mmq(next->src[0], ggml_cuda_info().devices[ctx.device].cc, mul->ne[1], 0) &&
                ggml_cuda_mmdq_rdna4_supported(next->src[0], mul, next)) {
            hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
            CUDA_CHECK(hipStreamIsCapturing(ctx.stream(), &status));
            if (status == hipStreamCaptureStatusNone) {
                const int slot = (ctx.mmdq_cache.last + 1) % ggml_hip_mmq_cache::nslots;
                f16 = ctx.mmdq_cache.reserve(slot, mul, 0, ggml_nbytes(mul)/2, ctx.stream());
            }
        }
    }
    void * mmq_d4 = nullptr, * mmq_ds4 = nullptr;
    if (mmq_out && !f16 && !moe && !quantized && add->ne[1] >= 64 && ctx.mmvq_cache.enabled) {
        const size_t nbytes = size_t(add->ne[1])*(add->ne[0]/128)*144 + 128*144;
        mmq_d4  = ctx.mmq_cache.reserve(0, mul, MMQ_Q8_1_DS_LAYOUT_D4,  nbytes, ctx.stream());
        mmq_ds4 = mmq_d4 ? ctx.mmq_cache.reserve(1, mul, MMQ_Q8_1_DS_LAYOUT_DS4, nbytes, ctx.stream()) : nullptr;
        if (!mmq_ds4) {
            ctx.mmq_cache.reset();
            mmq_d4 = nullptr;
        }
    }
    ggml_cuda_op_residual_rms(ctx, add, norm, weight, mul, first, gated_mul, quantized, mmq_d4, mmq_ds4,
        moe ? moe->experts : nullptr, moe ? moe->weights : nullptr, f16);
    return 2+offset;
}
#endif

#if defined(GGML_USE_HIP)
static bool ggml_cuda_hc_rms_enabled(const ggml_backend_cuda_context & ctx) {
    static const bool enabled = [] {
        const char * v = getenv("GGML_HIP_HC_RMS");
        return !v || std::atoi(v) != 0;
    }();
    return enabled && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc);
}

static bool ggml_cuda_try_compact_hc(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i);

// HC normalization writes [2048,4,T]. Cache its projection input as [8192,T]
// so that MMVQ/MMQ can use the copy directly after the two reshapes.
static int ggml_cuda_hc_post_rms(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto * post = graph->nodes[i + 2];
    auto * mul  = graph->nodes[i + 4];
    void * mmvq = nullptr;
    void * mmq  = nullptr;
    static const bool mmq_enabled = [] {
        const char * value = getenv("GGML_HIP_MMQ_CACHE");
        return !value || std::atoi(value) != 0;
    }();
    if (ctx.mmvq_cache.enabled && ctx.curr_stream_no == 0 && ctx.stream_context().concurrent_events.empty()) {
        int j = i + 5;
        while (j < graph->n_nodes && ggml_cuda_is_view_or_noop(graph->nodes[j])) {
            ++j;
        }
        const auto * next = j < graph->n_nodes ? graph->nodes[j] : nullptr;
        if (next && next->op == GGML_OP_MUL_MAT && next->src[0]->type == GGML_TYPE_Q8_0) {
            const auto * flat = next->src[1];
            if (flat->view_src == mul && flat->view_offs == 0 && ggml_is_contiguous(flat) &&
                    flat->type == GGML_TYPE_F32 && ggml_is_matrix(flat) && flat->ne[0] == 8192 &&
                    flat->ne[1] == mul->ne[2]) {
                if (flat->ne[1] <= 4) {
                    mmvq = ctx.mmvq_cache.reserve(flat);
                } else if (mmq_enabled && flat->ne[1] >= 64) {
                    if (ggml_cuda_try_compact_hc(ctx, graph, i)) {
                        return 13;
                    }
                    const size_t bytes = ggml_cuda_mul_mat_q_src1_nbytes(next->src[0], flat);
                    const int slot = (ctx.mmq_cache.last + 1) % ggml_hip_mmq_cache::nslots;
                    mmq = ctx.mmq_cache.reserve(slot, flat, MMQ_Q8_1_DS_LAYOUT_D4, bytes, ctx.stream());
                }
            }
        }
    }
    ggml_cuda_op_hc_post_rms(ctx, post, mul, mmvq, mmq);
    return 4;
}

// Qwen4 Z can be a strided slice of QKVZ. Each token still holds a contiguous set of 32 heads.
static bool ggml_cuda_qwen4_gate(const ggml_tensor * gate) {
    return gate->ne[0] == 128 && gate->ne[1] == 32 && gate->ne[3] == 1 &&
           gate->nb[0] == sizeof(float) && gate->nb[1] == 128*sizeof(float) &&
           gate->nb[2] >= 4096*sizeof(float) && gate->nb[2] % sizeof(float4) == 0 &&
           ggml_cuda_is_aligned(gate, sizeof(float4));
}

static int ggml_cuda_try_norm_gate(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    static const bool enabled = [] {
        const char * value = getenv("GGML_HIP_GDN_NORM_GATE");
        return !value || std::atoi(value) != 0;
    }();
    if (!enabled || ctx.curr_stream_no != 0 || !ctx.mmvq_cache.enabled || i+4 > graph->n_nodes ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) { return 0; }
    auto * norm = graph->nodes[i];
    auto * mul = graph->nodes[i+1];
    if (norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || mul->src[0] != norm) { return 0; }
    int u = i+2;
    while (u < graph->n_nodes && ggml_cuda_is_view_or_noop(graph->nodes[u]) && u-i <= 4) { ++u; }
    if (u+1 >= graph->n_nodes || u-i > 4) { return 0; }
    auto * activation = graph->nodes[u];
    auto * dst = graph->nodes[u+1];
    const bool sigmoid = activation->op == GGML_OP_UNARY && ggml_get_unary_op(activation) == GGML_UNARY_OP_SIGMOID;
    if (activation->op != GGML_OP_UNARY || (!sigmoid && ggml_get_unary_op(activation) != GGML_UNARY_OP_SILU) ||
            dst->op != GGML_OP_MUL || dst->src[0] != mul || dst->src[1] != activation) { return 0; }
    const auto * x = norm->src[0];
    const auto * weight = mul->src[1];
    const auto * gate = activation->src[0];
    if (x->ne[0] != 128 || x->ne[1] < 1 || x->ne[1] > 64 || x->ne[2] < 1 || x->ne[2] > 8 || x->ne[3] != 1 ||
            ggml_nelements(weight) != 128 || weight->ne[0] != 128 || !ggml_are_same_shape(x, gate) ||
            !ggml_are_same_shape(x, dst)) { return 0; }
    for (const ggml_tensor * t : {x, weight, gate, static_cast<const ggml_tensor *>(norm),
            static_cast<const ggml_tensor *>(mul), static_cast<const ggml_tensor *>(activation), static_cast<const ggml_tensor *>(dst)}) {
        if (!t->buffer || t->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
                t->type != GGML_TYPE_F32 || !(sigmoid && t == gate ? ggml_cuda_qwen4_gate(gate) : ggml_is_contiguous(t))) { return 0; }
    }
    const int nodes[] = {i,i+1,u,u+1}, output = u+1;
    const ggml_op ops[] = {GGML_OP_RMS_NORM,GGML_OP_MUL,GGML_OP_UNARY,GGML_OP_MUL};
    if (!ggml_can_fuse_subgraph_ext(graph,nodes,4,ops,&output,1)) { return 0; }
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t ap = reinterpret_cast<uintptr_t>(a->data), bp = reinterpret_cast<uintptr_t>(b->data);
        return ap < bp+ggml_nbytes(b) && bp < ap+ggml_nbytes(a);
    };
    if (overlaps(norm,gate) || overlaps(mul,gate) || overlaps(norm,weight) || overlaps(dst,weight) ||
            (overlaps(dst,x) && dst->data != x->data) || (overlaps(dst,gate) && (dst->data != gate->data || !ggml_is_contiguous(gate)))) { return 0; }
    static const bool quantize = [] {
        const char * v = getenv("GGML_HIP_GDN_NORM_QUANT"); return !v || std::atoi(v) != 0;
    }();
    int next = u+2;
    while (next < graph->n_nodes && next-u <= 4 && ggml_cuda_is_view_or_noop(graph->nodes[next])) { ++next; }
    if (quantize && next < graph->n_nodes && next-u <= 4) {
        auto * mm = graph->nodes[next];
        // the Q8_1 layout does not depend on the weight type: any mat-vec consumer reads the cached copy
        const ggml_type wt = mm->op == GGML_OP_MUL_MAT ? mm->src[0]->type : GGML_TYPE_COUNT;
        const bool mmvq_consumer = wt == GGML_TYPE_Q8_0 ||
            ((wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q5_K || wt == GGML_TYPE_Q6_K || wt == GGML_TYPE_IQ4_XS) &&
             ggml_cuda_should_use_mmvq(wt, ggml_cuda_info().devices[ctx.device].cc, mm->src[1]->ne[1]));
        if (mm->op == GGML_OP_MUL_MAT && mmvq_consumer &&
                mm->src[1]->op == GGML_OP_RESHAPE && mm->src[1]->src[0] == dst &&
                mm->src[1]->data == dst->data && ggml_nelements(mm->src[1]) == ggml_nelements(dst) &&
                mm->src[1]->ne[0] == 128*x->ne[1] && mm->src[1]->ne[0]%512 == 0 &&
                mm->src[1]->ne[1] == x->ne[2] && mm->src[1]->ne[2] == 1 && mm->src[1]->ne[3] == 1 &&
                mm->src[0]->ne[2] == 1 && mm->src[0]->ne[3] == 1 &&
                ggml_is_contiguous(mm->src[0]) && ggml_is_contiguous(mm->src[1]) && ggml_is_contiguous(mm) &&
                mm->src[0]->buffer && mm->src[0]->buffer->buft == ggml_backend_cuda_buffer_type(ctx.device) &&
                mm->buffer && mm->buffer->buft == ggml_backend_cuda_buffer_type(ctx.device)) {
            const int outputs[] = {u+1,next};
            std::vector<int> selected = {i,i+1,u,u+1};
            for (int j=u+2;j<=next;++j) { selected.push_back(j); }
            std::vector<ggml_op> operations;
            for (int j:selected) { operations.push_back(graph->nodes[j]->op); }
            // The projection reads the quantized copy after the normalization kernel completes.
            if (ggml_can_fuse_subgraph_ext(graph,selected.data(),int(selected.size()),operations.data(),outputs,2) &&
                    !overlaps(dst,mm->src[0]) && !overlaps(mm,mm->src[0])) {
                bool reused = false;
                void * q = ctx.mmvq_cache.acquire(mm->src[1],reused);
                ggml_cuda_op_rms_norm_gate_128(ctx,norm,weight,gate,dst,q);
                ggml_cuda_mul_mat_vec_q(ctx,mm->src[0],mm->src[1],nullptr,mm,nullptr);
                return next-i;
            }
        }
    }
    ggml_cuda_op_rms_norm_gate_128(ctx,norm,weight,gate,dst);
    return u+1-i;
}
#endif

#if defined(GGML_USE_HIP)
// Prefill GDN output: rms_norm(x)*w * activation(z) -> reshape -> matmul. One kernel writes the q8_1 or f16 input directly,
// bit identical to the unfused norm, gated op and quantization. GGML_HIP_PREFILL_NORM_GATE=0 disables it.
static int ggml_cuda_try_prefill_norm_gate(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    static const bool enabled = [] {
        const char * value = getenv("GGML_HIP_PREFILL_NORM_GATE");
        return !value || std::atoi(value) != 0;
    }();
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!enabled || ctx.curr_stream_no != 0 || i+5 > graph->n_nodes || !GGML_CUDA_CC_IS_RDNA4(cc)) { return 0; }
    auto * norm = graph->nodes[i];
    auto * mul  = graph->nodes[i+1];
    if (norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || mul->src[0] != norm) { return 0; }
    // The gate projection may be computed between the norm and the SiLU (graph order of the dense model).
    ggml_tensor * gate_mm = nullptr;
    int u = i+2;
    while (u < graph->n_nodes && u-i <= 6) {
        if (ggml_cuda_is_view_or_noop(graph->nodes[u])) { ++u; continue; }
        if (!gate_mm && graph->nodes[u]->op == GGML_OP_MUL_MAT) { gate_mm = graph->nodes[u]; ++u; continue; }
        break;
    }
    if (u+1 >= graph->n_nodes || u-i > 6) { return 0; }
    auto * activation = graph->nodes[u];
    auto * dst  = graph->nodes[u+1];
    const bool sigmoid = activation->op == GGML_OP_UNARY && ggml_get_unary_op(activation) == GGML_UNARY_OP_SIGMOID;
    if (activation->op != GGML_OP_UNARY || (!sigmoid && ggml_get_unary_op(activation) != GGML_UNARY_OP_SILU) ||
            dst->op != GGML_OP_MUL || dst->src[0] != mul || dst->src[1] != activation) { return 0; }
    const auto * x      = norm->src[0];
    const auto * weight = mul->src[1];
    const auto * gate   = activation->src[0];
    // z reaches the SiLU as a reshape or (upstream #32102) an offset 0 view of the gate projection; contiguity is checked below
    if (sigmoid && gate_mm) { return 0; }
    if (gate_mm && gate != gate_mm && !((gate->op == GGML_OP_RESHAPE || (gate->op == GGML_OP_VIEW && gate->view_offs == 0)) &&
            gate->src[0] == gate_mm && gate->data == gate_mm->data)) { return 0; }
    if (x->ne[0] != 128 || x->ne[1] < 1 || x->ne[2] < 64 || x->ne[3] != 1 || weight->ne[0] != 128 || ggml_nelements(weight) != 128 ||
            !ggml_are_same_shape(x, gate) || !ggml_are_same_shape(x, dst)) { return 0; }
    for (const ggml_tensor * t : {x, weight, gate, static_cast<const ggml_tensor *>(norm), static_cast<const ggml_tensor *>(mul),
            static_cast<const ggml_tensor *>(activation), static_cast<const ggml_tensor *>(dst)}) {
        if (!t->buffer || t->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
                t->type != GGML_TYPE_F32 || !(sigmoid && t == gate ? ggml_cuda_qwen4_gate(gate) : ggml_is_contiguous(t))) { return 0; }
    }
    int next = u+2;
    while (next < graph->n_nodes && next-u <= 4 && ggml_cuda_is_view_or_noop(graph->nodes[next])) { ++next; }
    if (next >= graph->n_nodes || next-u > 4) { return 0; }
    auto * mm = graph->nodes[next];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[1]->op != GGML_OP_RESHAPE || mm->src[1]->src[0] != dst || mm->src[1]->data != dst->data) { return 0; }
    const auto * w    = mm->src[0];
    const auto * src1 = mm->src[1];
    if (src1->ne[0] != 128*x->ne[1] || src1->ne[1] != x->ne[2] || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->ne[0] % MATRIX_ROW_PADDING != 0 || w->ne[0] != src1->ne[0] || w->ne[2] != 1 || w->ne[3] != 1 ||
            !ggml_is_contiguous(w) || !w->buffer || w->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
            mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) || !ggml_is_contiguous(src1) ||
            !ggml_is_quantized(w->type)) { return 0; }
    const bool mmq = ggml_cuda_should_use_mmq(w, cc, src1->ne[1], 0);
    if (sigmoid && (!mmq || w->type != GGML_TYPE_Q8_0)) { return 0; }
    if (mmq) {
        if (!quantize_mmq_norm_gate_supported(w->type)) { return 0; }
    } else {
        static const bool f16_enabled = [] {
            const char * value = getenv("GGML_HIP_PREFILL_NORM_F16");
            const char * cache = getenv("GGML_HIP_MMDQ_F16_CACHE");
            return (!value || std::atoi(value) != 0) && (!cache || std::atoi(cache) != 0);
        }();
        if (!f16_enabled || !ctx.mmvq_cache.enabled || !ctx.stream_context().concurrent_events.empty() ||
                !ggml_cuda_mmdq_rdna4_supported(w, src1, mm) ||
                ggml_nbytes(src1)/2 > ctx.mmdq_cache.max_size) { return 0; }
        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        CUDA_CHECK(hipStreamIsCapturing(ctx.stream(), &status));
        if (status != hipStreamCaptureStatusNone) { return 0; }
    }
    std::vector<int> selected;
    std::vector<ggml_op> operations;
    for (int j = i; j <= next; ++j) {
        // QKVZ is an external input. Its Z views need no computation and must remain external
        // to the subgraph, just like the strided input of the decode fusion.
        if (sigmoid && j > i+1 && j < u && graph->nodes[j]->op == GGML_OP_VIEW) { continue; }
        selected.push_back(j);
        operations.push_back(graph->nodes[j]->op);
    }
    if (!ggml_can_fuse_subgraph_ext(graph, selected.data(), int(selected.size()), operations.data(), &next, 1)) { return 0; }
    if (gate_mm) {
        // The gate projection cannot read an intermediate that this fusion omits.
        for (const ggml_tensor * input : gate_mm->src) {
            for (const ggml_tensor * source = input; source; source = source->view_src) {
                for (int j = i; j < u && graph->nodes[j] != gate_mm; ++j) {
                    if (!ggml_cuda_is_view_or_noop(graph->nodes[j]) && source == graph->nodes[j]) { return 0; }
                }
            }
        }
        const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
            const uintptr_t ap = reinterpret_cast<uintptr_t>(a->data), bp = reinterpret_cast<uintptr_t>(b->data);
            return ap < bp+ggml_nbytes(b) && bp < ap+ggml_nbytes(a);
        };
        // The gate projection runs first and must not overwrite the normalization input.
        if (overlaps(gate_mm, x) || overlaps(gate_mm, weight)) { return 0; }
        if (!ggml_cuda_compute_forward(ctx, gate_mm)) { return 0; }
    }
    if (!mmq) {
        const int slot = (ctx.mmdq_cache.last + 1) % ggml_hip_mmq_cache::nslots;
        const int layout = ggml_cuda_mmdq_layout(src1);
        half * f16 = (half *) ctx.mmdq_cache.reserve(slot, src1, layout, ggml_nbytes(src1)/2, ctx.stream());
        GGML_ASSERT(f16);
        ggml_cuda_norm_gate_f16((const float *) x->data, (const float *) weight->data, (const float *) gate->data,
            ggml_get_op_params_f32(norm, 0), f16, int(x->ne[1]), int(x->ne[2]), ctx.stream(), layout);
        // The graph loop commits the slot after invalidating the skipped F32 writes.
        return u + 1 - i;
    }
    ggml_cuda_pool_alloc<char> quantized(ctx.pool(), ggml_cuda_mul_mat_q_src1_nbytes(w, src1));
    quantize_mmq_norm_gate_cuda(static_cast<const float *>(x->data), static_cast<const float *>(weight->data),
        static_cast<const float *>(gate->data), ggml_get_op_params_f32(norm, 0), quantized.get(), w->type,
        int(x->ne[1]), int(x->ne[2]), ctx.stream(), sigmoid ? gate->nb[2]/sizeof(float) : 0);
    ggml_cuda_mul_mat_q(ctx, w, src1, nullptr, mm, nullptr, nullptr, nullptr, quantized.get());
    return next - i;
}
#endif

#if defined(GGML_USE_HIP)
// A single-sequence Qwen4 replay gathers K, V and gate/beta by the same
// index. Only views and empty state moves may separate the three gathers.
static int ggml_cuda_try_replay_rows(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    const auto * first = graph->nodes[i];
    if (first->ne[0] != 8192 || !ggml_is_vector(first) || first->type != GGML_TYPE_F32 ||
            !ctx.stream_context().concurrent_events.empty() ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) {
        return 0;
    }
    const auto * id = first->src[1];
    if (!ggml_is_scalar(id) || id->type != GGML_TYPE_I32) {
        return 0;
    }
    constexpr int widths[] = {8192, 16384, 256};
    ggml_tensor * rows[3];
    int j = i;
    for (int n = 0; n < 3; ++n) {
        while (j < graph->n_nodes && j - i <= 20 && ggml_cuda_is_view_or_noop(graph->nodes[j])) {
            ++j;
        }
        if (j >= graph->n_nodes || j - i > 20) {
            return 0;
        }
        auto * dst = graph->nodes[j++];
        if (dst->op != GGML_OP_GET_ROWS || !(dst->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                dst->src[1] != id || dst->type != GGML_TYPE_F32 || dst->ne[0] != widths[n] ||
                !ggml_is_vector(dst) || !ggml_is_contiguous(dst) || dst->src[0]->type != GGML_TYPE_F32 ||
                !ggml_is_matrix(dst->src[0]) || !ggml_is_contiguous(dst->src[0])) {
            return 0;
        }
        rows[n] = dst;
    }
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t x = uintptr_t(a->data), y = uintptr_t(b->data);
        return x < y + ggml_nbytes(b) && y < x + ggml_nbytes(a);
    };
    for (auto * dst : rows) {
        if (overlaps(dst, id)) {
            return 0;
        }
        for (auto * other : rows) {
            if (overlaps(dst, other->src[0]) || (dst != other && overlaps(dst, other))) {
                return 0;
            }
        }
    }
    ggml_cuda_get_rows_replay(ctx, rows[0], rows[1], rows[2]);
    return j - i - 1;
}

static bool ggml_cuda_try_indexer_gather(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    static const bool enabled = [] { const char * e = getenv("GGML_HIP_INDEXER_GATHER"); return !e || std::atoi(e) != 0; }();
    const auto * rows = graph->nodes[i];
    if (rows->op != GGML_OP_GET_ROWS || !enabled || rows->type != GGML_TYPE_F32 || rows->ne[0] != 128 ||
            rows->ne[1] > INT_MAX - 16 || rows->ne[2] != 1 || rows->ne[3] != 1 ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) ||
            !ggml_can_fuse_subgraph(graph, i, { GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_FILL, GGML_OP_LIGHTNING_INDEXER }, { i + 3 })) {
        return false;
    }
    const auto * keys = rows->src[0];
    const auto * ids = rows->src[1];
    auto * dst = graph->nodes[i + 3];
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * w = dst->src[2];
    const auto * m = dst->src[3];
    const int output = i + 3;
    if (k != graph->nodes[i + 1] || k->src[0] != rows || w != graph->nodes[i + 2] ||
            keys->type != GGML_TYPE_Q8_0 || keys->nb[0] != sizeof(block_q8_0) || !ggml_cuda_is_aligned(keys, 2) ||
            ids->type != GGML_TYPE_I32 || ids->ne[0] != rows->ne[1] || !ggml_is_contiguous(ids) ||
            q->type != GGML_TYPE_F32 || q->ne[0] != 128 || q->ne[1] != 4 || q->ne[2] >= 8 || q->ne[3] != 1 ||
            !ggml_cuda_is_aligned(q, 16) || q->nb[0] != sizeof(float) || k->ne[2] != rows->ne[1] ||
            w->type != GGML_TYPE_F32 || !m || m->type != GGML_TYPE_F16 || m->nb[0] != sizeof(half) ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[0] != rows->ne[1] ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i, 4, &output, 1, nullptr, true)) {
        return false;
    }
    ggml_cuda_lightning_indexer_gather(ctx, rows, dst);
    return true;
}

static int ggml_cuda_try_gdn_gather(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    static const bool enabled = [] {
        const char * value = getenv("GGML_HIP_GDN_GATHER");
        return !value || std::atoi(value) != 0;
    }();
    if (!enabled || ctx.curr_stream_no != 0 || !ctx.mmvq_cache.enabled ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) { return 0; }
    const auto * rows = graph->nodes[i];
    if (rows->op != GGML_OP_GET_ROWS || rows->type != GGML_TYPE_F32 || rows->ne[1] != 1 || rows->ne[2] != 1 || rows->ne[3] != 1) { return 0; }
    int g = i+1;
    while (g < graph->n_nodes && g-i < 4 && ggml_cuda_is_view_or_noop(graph->nodes[g])) { ++g; }
    if (g >= graph->n_nodes || g-i >= 4) { return 0; }
    auto * gdn = graph->nodes[g];
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
            gdn->src[3]->ne[0] != 1 || gdn->src[2]->ne[0] != 128 || gdn->src[2]->ne[2] != 1 || gdn->src[2]->ne[3] != 1 ||
            gdn->src[5]->view_src != rows || !ggml_is_contiguous(gdn->src[5]) ||
            rows->ne[0] != 128*128*gdn->src[2]->ne[1]) { return 0; }
    const auto * state = rows->src[0];
    const auto * ids = rows->src[1];
    if (state->type != GGML_TYPE_F32 || state->ne[0] != rows->ne[0] || state->ne[2] != 1 || state->ne[3] != 1 ||
            !ggml_is_contiguous(state) || ids->type != GGML_TYPE_I32 || ggml_nelements(ids) != 1 || !ggml_is_contiguous(ids)) { return 0; }
    for (const auto * t : {state,ids,rows,static_cast<const ggml_tensor *>(gdn)}) {
        if (!t->buffer || t->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) { return 0; }
    }
    ggml_op ops[4];
    for (int j=i;j<=g;++j) { ops[j-i]=graph->nodes[j]->op; }
    if (!ggml_can_fuse_subgraph(graph,i,g-i+1,ops,&g,1)) { return 0; }
    const auto overlaps = [](const void * a, size_t na, const void * b, size_t nb) {
        const uintptr_t ap=reinterpret_cast<uintptr_t>(a),bp=reinterpret_cast<uintptr_t>(b);
        return ap < bp+nb && bp < ap+na;
    };
    if (overlaps(gdn->data,ggml_nbytes(gdn),state->data,ggml_nbytes(state)) ||
            overlaps(gdn->data,ggml_nbytes(gdn),ids->data,ggml_nbytes(ids))) { return 0; }
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int cache_skip=ggml_cuda_try_gdn_cache_fusion(graph,g,cache);
    if (cache_skip) {
        const size_t bytes=rows->ne[0]*sizeof(float);
        if (overlaps(cache.data,bytes,ids->data,ggml_nbytes(ids))) { return 0; }
        // One sequence: each workgroup reads and updates its own state columns.
        if (overlaps(cache.data,bytes,state->data,ggml_nbytes(state)) &&
                (reinterpret_cast<uintptr_t>(cache.data)-reinterpret_cast<uintptr_t>(state->data))%bytes != 0) { return 0; }
    }
    ggml_cuda_op_gdn_indexed(ctx,gdn,rows,cache_skip ? &cache : nullptr);
    return g-i+cache_skip;
}
#endif

#if defined(GGML_USE_HIP)
// Multi-token GATED_DELTA_NET whose initial state is a GET_ROWS of the recurrent cache: returns the op when the gathered
// rows feed only it, so the gather can be skipped and the op reads the cache row itself (GGML_HIP_GDN_GATHER=0 off).
const ggml_tensor * ggml_cuda_gdn_gather_consumer(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph,
        const ggml_tensor * rows, int start) {
    static const bool enabled = [] {
        const char * value = getenv("GGML_HIP_GDN_GATHER");
        return !value || std::atoi(value) != 0;
    }();
    // only the RDNA4 recurrent kernel (8 lanes per column, 1..4 tokens) has the indexed state read
    if (!enabled || ctx.curr_stream_no != 0 || !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) ||
            rows->op != GGML_OP_GET_ROWS || rows->type != GGML_TYPE_F32 || rows->ne[1] != 1 || rows->ne[2] != 1 ||
            rows->ne[3] != 1 || (rows->flags & GGML_TENSOR_FLAG_OUTPUT)) { return nullptr; }
    const auto * state = rows->src[0];
    const auto * ids = rows->src[1];
    if (state->type != GGML_TYPE_F32 || state->ne[0] != rows->ne[0] || state->ne[2] != 1 || state->ne[3] != 1 ||
            !ggml_is_contiguous(state) || ids->type != GGML_TYPE_I32 || ggml_nelements(ids) != 1 || !ggml_is_contiguous(ids)) {
        return nullptr;
    }
    const ggml_tensor * gdn = nullptr;
    int gdn_idx = -1;
    for (int j = start; j < graph->n_nodes; ++j) {
        const ggml_tensor * t = graph->nodes[j];
        const bool is_view = ggml_cuda_is_view_or_noop(t) && t->view_src == rows;
        if (t->op == GGML_OP_GATED_DELTA_NET && t->src[5] && t->src[5]->view_src == rows && ggml_is_contiguous(t->src[5])) {
            if (gdn) { return nullptr; }
            // decide on the shape before scanning the rest of the graph (prefill graphs evaluate this every ubatch)
            if (t->type != GGML_TYPE_F32 || t->src[3]->ne[0] != 1 || t->src[2]->ne[0] != 128 || t->src[2]->ne[2] < 1 ||
                    t->src[2]->ne[2] > 8 || t->src[2]->ne[3] != 1 || rows->ne[0] != 128*128*t->src[2]->ne[1]) { return nullptr; }
            gdn = t;
            gdn_idx = j;
            continue;
        }
        if (!gdn && j - start > 256) { return nullptr; }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] == rows && !is_view) { return nullptr; }
            // views of the rows may only feed the op itself
            if (t->src[s] && t->src[s]->view_src == rows && t->op != GGML_OP_GATED_DELTA_NET && !is_view) { return nullptr; }
        }
        // the cache rows must not change before the op reads them
        if (!gdn && !ggml_cuda_is_view_or_noop(t) && !ggml_is_empty(t) && t->data) {
            const uintptr_t x = reinterpret_cast<uintptr_t>(t->data), y = reinterpret_cast<uintptr_t>(state->data);
            if (x < y + ggml_nbytes(state) && y < x + ggml_nbytes(t)) { return nullptr; }
        }
    }
    if (!gdn || gdn->type != GGML_TYPE_F32 || gdn->src[3]->ne[0] != 1 || gdn->src[2]->ne[0] != 128 ||
            gdn->src[2]->ne[2] < 1 || gdn->src[2]->ne[2] > 8 || gdn->src[2]->ne[3] != 1 ||
            rows->ne[0] != 128*128*gdn->src[2]->ne[1]) { return nullptr; }
    for (const auto * t : {state, ids, rows, gdn}) {
        if (!t->buffer || t->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) { return nullptr; }
    }
    const uintptr_t g0 = reinterpret_cast<uintptr_t>(gdn->data), s0 = reinterpret_cast<uintptr_t>(state->data),
                    i0 = reinterpret_cast<uintptr_t>(ids->data);
    if ((g0 < s0 + ggml_nbytes(state) && s0 < g0 + ggml_nbytes(gdn)) || (g0 < i0 + ggml_nbytes(ids) && i0 < g0 + ggml_nbytes(gdn))) {
        return nullptr;
    }
    // snapshots written into the cache: each workgroup reads its state columns before writing them, so a written slot may
    // alias the source row only at a row boundary
    ggml_cuda_gated_delta_net_fused_cache cache{};
    if (ggml_cuda_try_gdn_cache_fusion(graph, gdn_idx, cache)) {
        const size_t bytes = rows->ne[0]*sizeof(float);
        const int64_t n_written = std::min<int64_t>(gdn->src[2]->ne[2], ggml_get_op_params_i32(gdn, 0));
        for (int64_t s = 0; s < std::max<int64_t>(n_written, 1); ++s) {
            const uintptr_t c0 = reinterpret_cast<uintptr_t>(cache.data + s*cache.slot_stride);
            if (c0 < i0 + ggml_nbytes(ids) && i0 < c0 + bytes) { return nullptr; }
            if (c0 < s0 + ggml_nbytes(state) && s0 < c0 + bytes && (c0 - s0) % bytes != 0) { return nullptr; }
        }
    }
    return gdn;
}

// Deferred snapshots are safe only when every recurrent layer uses the indexed cache fusion.
bool ggml_cuda_gdn_journal_preflight(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph) {
    static const bool debug = [] {
        const char * env = getenv("LLAMA_GDN_JOURNAL_DEBUG");
        return env && std::atoi(env) == 1;
    }();
    static thread_local uint32_t reported = 0;
    const auto report = [&](unsigned reason, const char * message, const ggml_tensor * gdn = nullptr,
                            const ggml_tensor * conflict = nullptr, const ggml_tensor * input = nullptr) {
        if (debug && !(reported & (1u << reason))) {
            reported |= 1u << reason;
            GGML_LOG_INFO("gdn_journal_preflight: reason=%s nodes=%d gdn=%s conflict=%s conflict_op=%s input=%s view_src=%s tokens=%lld slots=%d\n",
                message, graph->n_nodes, gdn ? gdn->name : "-", conflict ? conflict->name : "-",
                conflict ? ggml_op_name(conflict->op) : "-", input ? input->name : "-",
                input && input->view_src ? input->view_src->name : "-", (long long) (gdn ? gdn->src[2]->ne[2] : 0),
                gdn ? ggml_get_op_params_i32(gdn, 0) : 0);
        }
        return reason == 0;
    };
    if (ggml_cuda_fusion_disabled() || ctx.curr_stream_no != 0 || !ctx.stream_context().concurrent_events.empty()) {
        return report(1, "fusion_or_stream");
    }
    bool found = false;
    const auto overlaps = [](const ggml_tensor * t, const void * data, size_t bytes) {
        if (!t || !t->data || !data || ggml_is_empty(t)) { return false; }
        const uintptr_t a = reinterpret_cast<uintptr_t>(t->data), b = reinterpret_cast<uintptr_t>(data);
        return a <= b ? b - a < ggml_nbytes(t) : a - b < bytes;
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * gdn = graph->nodes[i];
        if (gdn->op == GGML_OP_SSM_SCAN) { return report(2, "ssm_scan"); }
        if (gdn->op != GGML_OP_GATED_DELTA_NET) { continue; }
        ggml_cuda_gated_delta_net_fused_cache cache{};
        const int skip = ggml_cuda_try_gdn_cache_fusion(graph, i, cache);
        if (!skip || !(gdn->flags & GGML_TENSOR_FLAG_COMPUTE) || !gdn->src[5] || gdn->src[6]) {
            return report(3, "cache_fusion_or_compute", gdn);
        }
        const ggml_tensor * rows = gdn->src[5]->view_src;
        int rows_idx = -1;
        for (int j = 0; j < i; ++j) {
            if (graph->nodes[j] == rows) { rows_idx = j; break; }
        }
        if (rows_idx < 0 || !(rows->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                ggml_cuda_gdn_gather_consumer(ctx, graph, rows, rows_idx + 1) != gdn) {
            return report(4, "indexed_gather", gdn, rows);
        }
        const ggml_tensor * cpy = graph->nodes[i + skip];
        const ggml_tensor * state = rows->src[0];
        const size_t tail_off = ggml_row_size(GGML_TYPE_F32, ggml_nelements(gdn->src[2]));
        const char * tail = static_cast<const char *>(gdn->data) + tail_off;
        const size_t tail_bytes = ggml_nbytes(gdn) - tail_off;
        const auto reads_tail = [&](const ggml_tensor * tensor) {
            if (!overlaps(tensor, tail, tail_bytes)) { return false; }
            // The allocator may reuse this transient scratch after its CPY. Only a declared
            // GDN/view dependency reads this GDN's tail; another producer at the same address does not.
            for (const ggml_tensor * origin = tensor; origin; origin = origin->view_src) {
                if (origin == gdn) { return true; }
            }
            return false;
        };
        for (int j = i + 1; j < graph->n_nodes; ++j) {
            const ggml_tensor * consumer = graph->nodes[j];
            if (consumer == cpy) { continue; }
            const bool view = ggml_cuda_is_view_or_noop(consumer);
            if (view && !(consumer->flags & GGML_TENSOR_FLAG_OUTPUT)) { continue; }
            if (view && reads_tail(consumer)) {
                return report(5, "output_view_tail", gdn, consumer, consumer);
            }
            if (view && overlaps(consumer, state->data, ggml_nbytes(state))) {
                return report(10, "output_view_state", gdn, consumer, consumer);
            }
            if (!view) {
                if (overlaps(consumer, state->data, ggml_nbytes(state))) {
                    return report(6, "state_write_overlap", gdn, consumer);
                }
                for (int k = 0; k < GGML_MAX_SRC; ++k) {
                    if (reads_tail(consumer->src[k])) {
                        return report(7, "input_tail", gdn, consumer, consumer->src[k]);
                    }
                    if (overlaps(consumer->src[k], state->data, ggml_nbytes(state))) {
                        return report(9, "input_state", gdn, consumer, consumer->src[k]);
                    }
                }
            }
        }
        found = true;
    }
    return found ? report(0, "eligible") : report(8, "no_gdn");
}

static int ggml_cuda_try_conv_prepare(ggml_backend_cuda_context & ctx,ggml_cgraph * graph,int i) {
    static const int mode=[] {
        const char *value=getenv("GGML_HIP_CONV_PREPARE");
        return value ? std::atoi(value) : 2;
    }();
    if (!mode || ctx.curr_stream_no!=0 || !ctx.mmvq_cache.enabled ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) { return 0; }
    const int first=i;
    const ggml_tensor *gathered=nullptr;
    std::vector<int> indices;std::vector<ggml_op> ops;
    if(graph->nodes[i]->op==GGML_OP_GET_ROWS) {
        gathered=graph->nodes[i];
        if(gathered->type!=GGML_TYPE_F32 || gathered->src[0]->type!=GGML_TYPE_F32 || gathered->ne[1]!=1 || gathered->ne[2]!=1 || gathered->ne[3]!=1 ||
                gathered->src[1]->type!=GGML_TYPE_I32 || ggml_nelements(gathered->src[1])!=1 ||
                !ggml_is_contiguous(gathered->src[0]) || !ggml_is_contiguous(gathered->src[1]) ||
                gathered->src[0]->ne[2]!=1 || gathered->src[0]->ne[3]!=1) { return 0; }
        indices.push_back(i);ops.push_back(GGML_OP_GET_ROWS);++i;
        while(i<graph->n_nodes && i-first<8 && ggml_cuda_is_view_or_noop(graph->nodes[i])) {
            if(graph->nodes[i]->view_src==gathered) { indices.push_back(i);ops.push_back(graph->nodes[i]->op); }
            ++i;
        }
        if(i>=graph->n_nodes || i-first>=8) { return 0; }
    }
    auto * concat=graph->nodes[i];
    if (concat->op!=GGML_OP_CONCAT || ggml_get_op_params_i32(concat,0)!=0 ||
            concat->ne[0]<4 || concat->ne[0]>11 || concat->ne[1]%128!=0 || concat->ne[2]!=1 || concat->ne[3]!=1) { return 0; }
    const auto * old=concat->src[0];const auto * input=concat->src[1];
    // One token: contiguous column. Up to 8 tokens (speculative verification): transposed view of [C, N] projections.
    const int n_tokens=int(concat->ne[0])-3;
    if (old->ne[0]!=3 || input->ne[0]!=n_tokens || input->nb[1]!=sizeof(float) || !ggml_is_contiguous(old) ||
            (n_tokens==1 ? !ggml_is_contiguous(input) : input->nb[0]!=size_t(concat->ne[1])*sizeof(float))) { return 0; }
    if(gathered && (old->view_src!=gathered || gathered->ne[0]!=3*concat->ne[1])) { return 0; }
    indices.push_back(i);ops.push_back(GGML_OP_CONCAT);
    int conv_idx=-1;
    std::vector<int> copies;                 // conv state writes; speculative decoding keeps one per accepted length
    std::vector<ggml_tensor *> independent;  // nodes between the state copies and the convolution (recurrent state gather)
    for(int j=i+1;j<graph->n_nodes && j<i+48;++j) {
        auto *t=graph->nodes[j];
        if(ggml_cuda_is_view_or_noop(t)) {
            if(t->view_src==concat) { indices.push_back(j);ops.push_back(t->op); }
            continue;
        }
        if(t->op==GGML_OP_CPY && t->src[0]->view_src==concat && independent.empty() &&
                (copies.empty() || n_tokens>1) && copies.size()<8) {
            copies.push_back(j);indices.push_back(j);ops.push_back(t->op);continue;
        }
        if(t->op==GGML_OP_SSM_CONV && !copies.empty() && t->src[0]==concat) { conv_idx=j;break; }
        if(n_tokens>1 && !copies.empty() && independent.size()<4 && (t->op==GGML_OP_GET_ROWS || t->op==GGML_OP_CPY || t->op==GGML_OP_SCALE)) {
            independent.push_back(t);continue;
        }
        break;
    }
    if(conv_idx==-1 || conv_idx+1>=graph->n_nodes) { return 0; }
    auto *conv=graph->nodes[conv_idx];auto *silu=graph->nodes[conv_idx+1];
    const auto *weight=conv->src[1];
    if(silu->op!=GGML_OP_UNARY || ggml_get_unary_op(silu)!=GGML_UNARY_OP_SILU || silu->src[0]!=conv ||
            ggml_nelements(silu)!=n_tokens*concat->ne[1] ||
            weight->ne[0]!=4 || weight->ne[1]!=concat->ne[1] || weight->ne[2]!=1 || weight->ne[3]!=1) { return 0; }
    std::vector<const ggml_tensor *> states;
    for(const int j:copies) {
        const auto *copy=graph->nodes[j];const auto *window=copy->src[0];
        if(window->view_offs%sizeof(float)!=0 || window->view_offs>n_tokens*sizeof(float) ||
                (n_tokens==1 && window->view_offs!=sizeof(float)) || window->ne[0]!=3 ||
                window->ne[1]!=concat->ne[1] || window->ne[2]!=1 || window->ne[3]!=1 ||
                window->nb[0]!=sizeof(float) || window->nb[1]!=size_t(3+n_tokens)*sizeof(float) ||
                ggml_nelements(copy->src[1])!=3*concat->ne[1]) { return 0; }
        states.push_back(copy->src[1]);
    }
    const auto *state=states[0];
    for(const ggml_tensor *t:{old,input,weight,static_cast<const ggml_tensor *>(concat),static_cast<const ggml_tensor *>(conv),static_cast<const ggml_tensor *>(silu)}) {
        if(t->type!=GGML_TYPE_F32 || (t!=input && !ggml_is_contiguous(t)) || !t->buffer ||
                t->buffer->buft!=ggml_backend_cuda_buffer_type(ctx.device)) { return 0; }
    }
    for(const auto *t:states) {
        if(t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) || !t->buffer ||
                t->buffer->buft!=ggml_backend_cuda_buffer_type(ctx.device)) { return 0; }
    }
    indices.push_back(conv_idx);ops.push_back(GGML_OP_SSM_CONV);
    indices.push_back(conv_idx+1);ops.push_back(GGML_OP_UNARY);
    std::vector<int> outputs(copies);outputs.push_back(conv_idx+1);
    if(!ggml_can_fuse_subgraph_ext(graph,indices.data(),indices.size(),ops.data(),outputs.data(),int(outputs.size()))) { return 0; }
    const auto overlaps=[](const ggml_tensor *a,const ggml_tensor *b) {
        const uintptr_t x=reinterpret_cast<uintptr_t>(a->data),y=reinterpret_cast<uintptr_t>(b->data);
        return x<y+ggml_nbytes(b) && y<x+ggml_nbytes(a);
    };
    const auto * source=gathered ? gathered->src[0] : old;
    // An output that partially aliases the old states or the input (the allocation changes with the token count) would
    // race with other channels' reads: the batched kernel writes it to a pool buffer and copies it (same values).
    const bool staged=overlaps(silu,source) || (overlaps(silu,input) && silu->data!=input->data);
    if((staged && n_tokens==1) || overlaps(silu,weight) || overlaps(concat,weight)) { return 0; }
    if(gathered) {
        for(const auto *t:{gathered->src[0],gathered->src[1]}) {
            if(!t->buffer || t->buffer->buft!=ggml_backend_cuda_buffer_type(ctx.device)) { return 0; }
        }
        if(overlaps(silu,gathered->src[1])) { return 0; }
    }
    const size_t state_bytes=3*concat->ne[1]*sizeof(float);
    for(size_t a=0;a<states.size();++a) {
        const auto *st=states[a];
        if(overlaps(st,silu) || overlaps(st,input) || overlaps(st,weight)) { return 0; }
        for(size_t b=a+1;b<states.size();++b) {
            if(overlaps(st,states[b])) { return 0; }
        }
        // Each channel reads its old values before writing: a destination may alias the source row, not straddle it.
        if(gathered) {
            if((overlaps(st,source) && (reinterpret_cast<uintptr_t>(st->data)-reinterpret_cast<uintptr_t>(source->data))%state_bytes!=0) ||
                    overlaps(st,gathered->src[1])) { return 0; }
        } else if(overlaps(st,old) && (states.size()>1 || st->data!=old->data)) { return 0; }
    }
    // Nodes skipped over must not touch the convolution data; they run first, in graph order.
    // Their outputs must not alias anything the fusion reads or writes; their inputs must not alias the fused outputs.
    for(const auto *t:independent) {
        for(const ggml_tensor *v:{source,input,weight,static_cast<const ggml_tensor *>(concat),static_cast<const ggml_tensor *>(silu)}) {
            if(overlaps(t,v)) { return 0; }
        }
        if(gathered && overlaps(t,gathered->src[1])) { return 0; }
        for(const auto *st:states) {
            if(overlaps(t,st)) { return 0; }
        }
        for(const ggml_tensor *u:{t->src[0],t->src[1]}) {
            // concat is never materialized by the fusion
            if(!u) { continue; }
            if(overlaps(u,silu) || overlaps(u,concat) || u->view_src==concat) { return 0; }
            for(const auto *st:states) {
                if(overlaps(u,st)) { return 0; }
            }
        }
    }
    const ggml_tensor *qnorm=nullptr;
    ggml_tensor *qout=nullptr,*kout=nullptr;
    int last=conv_idx+1;
    // Q/K RMS norm + scale in the same kernel. Several tokens: off by default (GGML_HIP_CONV_PREPARE_QK=1 on), the batched
    // kernel is not bit-identical to the unfused norms (KLD 0.0018 at ubatch 4); one token is.
    static const bool qk_batch=[] { const char *v=getenv("GGML_HIP_CONV_PREPARE_QK");return v && std::atoi(v)!=0; }();
    if((n_tokens==1 || qk_batch) && mode>=2 && conv_idx+7<graph->n_nodes) {
        auto *qview=graph->nodes[conv_idx+2];auto *qn=graph->nodes[conv_idx+3];auto *qs=graph->nodes[conv_idx+4];
        auto *kview=graph->nodes[conv_idx+5];auto *kn=graph->nodes[conv_idx+6];auto *ks=graph->nodes[conv_idx+7];
        const size_t q_bytes=qview->op==GGML_OP_VIEW ? size_t(128)*qview->ne[1]*sizeof(float) : 0;
        bool valid=qview->op==GGML_OP_VIEW && qview->view_src==silu && qview->view_offs==0 &&
            kview->op==GGML_OP_VIEW && kview->view_src==silu && kview->view_offs==q_bytes &&
            qn->op==GGML_OP_RMS_NORM && kn->op==GGML_OP_RMS_NORM && qn->src[0]==qview && kn->src[0]==kview &&
            qs->op==GGML_OP_SCALE && ks->op==GGML_OP_SCALE && qs->src[0]==qn && ks->src[0]==kn &&
            qview->ne[0]==128 && qview->ne[1]>0 && qview->ne[2]==n_tokens && qview->ne[3]==1 &&
            ggml_are_same_shape(qview,kview) && ggml_are_same_shape(qview,qs) && ggml_are_same_shape(qview,ks) &&
            2*128*qview->ne[1]<=concat->ne[1] &&
            memcmp(qn->op_params,kn->op_params,sizeof(float))==0 &&
            memcmp(qs->op_params,ks->op_params,2*sizeof(float))==0;
        for(const auto *t:{qview,kview}) {
            // [128, heads, tokens] views of the [channels, tokens] convolution output
            valid=valid && t->nb[0]==sizeof(float) && t->nb[1]==128*sizeof(float) &&
                (n_tokens==1 || t->nb[2]==size_t(concat->ne[1])*sizeof(float));
        }
        for(const auto *t:{qview,qn,qs,kview,kn,ks}) {
            valid=valid && t->type==GGML_TYPE_F32 && (t==qview || t==kview || ggml_is_contiguous(t)) && t->buffer &&
                t->buffer->buft==ggml_backend_cuda_buffer_type(ctx.device);
        }
        for(const auto *out:{qs,ks}) {
            for(const auto *in:{source,input,weight,state,static_cast<const ggml_tensor *>(silu)}) {
                if(overlaps(out,in)) { valid=false; }
            }
            if(gathered && overlaps(out,gathered->src[1])) { valid=false; }
        }
        if(overlaps(qs,ks)) { valid=false; }
        if(valid) {
            auto qk_indices=indices;auto qk_ops=ops;
            for(int j=conv_idx+2;j<=conv_idx+7;++j) { qk_indices.push_back(j);qk_ops.push_back(graph->nodes[j]->op); }
            const int qk_outputs[]={copies[0],conv_idx+1,conv_idx+4,conv_idx+7};
            if(ggml_can_fuse_subgraph_ext(graph,qk_indices.data(),qk_indices.size(),qk_ops.data(),qk_outputs,4)) {
                qnorm=qn;qout=qs;kout=ks;last=conv_idx+7;
            }
        }
    }
    for(auto *t:independent) {
        if(!ggml_is_empty(t) && (t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            // the recurrent state gather feeds only a later GATED_DELTA_NET: that op reads the cache row directly
            if(const ggml_tensor *gdn=ggml_cuda_gdn_gather_consumer(ctx,graph,t,conv_idx)) {
                ctx.gdn_deferred_gather[gdn]=t;
                continue;
            }
            GGML_ASSERT(ggml_cuda_compute_forward(ctx,t));
        }
    }
    ggml_cuda_conv_states conv_states{};
    conv_states.n=int(copies.size());
    for(size_t c=0;c<copies.size();++c) {
        conv_states.dst[c]=static_cast<float *>(graph->nodes[copies[c]]->src[1]->data);
        conv_states.keep[c]=int(graph->nodes[copies[c]]->src[0]->view_offs/sizeof(float));
    }
    ggml_cuda_op_conv_prepare(ctx,concat,weight,state,silu,gathered,qnorm,qout,kout,&conv_states,staged);
    return last-first;
}
#endif

#if defined(GGML_USE_HIP)
static int ggml_cuda_try_router_pair(ggml_backend_cuda_context &ctx,ggml_cgraph *graph,int i) {
    static const bool enabled=[] { const char *v=getenv("GGML_HIP_ROUTER_PAIR");return !v || std::atoi(v)!=0; }();
    if(!enabled || ctx.curr_stream_no!=0 || !ctx.mmvq_cache.enabled || i+1>=graph->n_nodes ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) { return 0; }
    auto *a=graph->nodes[i];auto *b=graph->nodes[i+1];
    if(a->op!=GGML_OP_MUL_MAT || b->op!=GGML_OP_MUL_MAT || ggml_cuda_mm_has_scales(a) || ggml_cuda_mm_has_scales(b) || a->src[1]!=b->src[1]) { return 0; }
    auto *router=a->ne[0]==256 ? a : b;auto *gate=router==a ? b : a;
    const auto *x=a->src[1];
    // One token, or up to 4 (speculative verification).
    const int64_t n_tokens=x->ne[1];
    if(n_tokens<1 || n_tokens>4 || x->ne[2]!=1 || x->ne[3]!=1 ||
            router->ne[0]!=256 || gate->ne[0]!=1 || ggml_nelements(router)!=256*n_tokens || ggml_nelements(gate)!=n_tokens ||
            x->ne[0]!=2048 || ggml_nelements(x)!=2048*n_tokens ||
            router->src[0]->ne[0]!=2048 || ggml_nelements(router->src[0])!=2048*256 ||
            gate->src[0]->ne[0]!=2048 || ggml_nelements(gate->src[0])!=2048) { return 0; }
    const auto *wr=static_cast<const ggml_tensor *>(router->src[0]);
    const auto *wg=static_cast<const ggml_tensor *>(gate->src[0]);
    for(const ggml_tensor *t:{x,wr,wg,static_cast<const ggml_tensor *>(router),static_cast<const ggml_tensor *>(gate)}) {
        if(t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) || !t->buffer ||
                t->buffer->buft!=ggml_backend_cuda_buffer_type(ctx.device)) { return 0; }
    }
    const ggml_op ops[]={GGML_OP_MUL_MAT,GGML_OP_MUL_MAT};const int outputs[]={i,i+1};
    if(!ggml_can_fuse_subgraph(graph,i,2,ops,outputs,2)) { return 0; }
    const auto overlaps=[](const ggml_tensor *a,const ggml_tensor *b) {
        const uintptr_t x=reinterpret_cast<uintptr_t>(a->data),y=reinterpret_cast<uintptr_t>(b->data);
        return x<y+ggml_nbytes(b) && y<x+ggml_nbytes(a);
    };
    if(overlaps(router,gate)) { return 0; }
    for(const auto *out:{router,gate})for(const auto *in:{x,wr,wg})if(overlaps(out,in)) { return 0; }
    // the softmax top-k of the router logits runs in the last block of the router kernel (GGML_HIP_ROUTER_TOPK=0 off)
    static const bool topk_enabled=[] { const char *v=getenv("GGML_HIP_ROUTER_TOPK");return !v || std::atoi(v)!=0; }();
    ggml_cuda_topk_moe_args args;
    if(topk_enabled && i+2<graph->n_nodes && graph->nodes[i+2]->op==GGML_OP_SOFT_MAX && graph->nodes[i+2]->src[0]==router &&
            ggml_cuda_topk_moe_fusion(graph,i+2,args) && !args.delayed_softmax && !args.prob_bias && !args.sigmoid &&
            !args.sqrt_softplus && args.n_groups == 0) {
        const int j=i+2;
        std::vector<ggml_op> tops={GGML_OP_SOFT_MAX,GGML_OP_RESHAPE,GGML_OP_ARGSORT,GGML_OP_VIEW,GGML_OP_GET_ROWS};
        int out_nodes[2]={j+3,0};
        ggml_tensor *ids=graph->nodes[j+3];
        const ggml_tensor *denom=nullptr,*scale=nullptr;
        if(args.norm) {
            tops.insert(tops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                      GGML_OP_DIV, GGML_OP_RESHAPE });
            denom=graph->nodes[j+tops.size()-3];
        }
        if(args.scale) {
            tops.insert(tops.end(),{GGML_OP_SCALE});
            scale=graph->nodes[j+tops.size()-1];
        }
        ggml_tensor *weights=graph->nodes[j+tops.size()-1];
        out_nodes[1]=j+int(tops.size())-1;
        const ggml_tensor * logits_may_alias = ggml_nrows(graph->nodes[j]) <= TOPK_MOE_ROWS_PER_BLOCK ? router : nullptr;
        if(j+int(tops.size())<=graph->n_nodes && ids->nb[1]==256*sizeof(int32_t) && ids->ne[1]==n_tokens &&
                ggml_can_fuse_subgraph(graph,j,tops.size(),tops.data(),out_nodes,2) &&
                ggml_cuda_should_use_topk_moe(graph->nodes[j],router,weights,ids) &&
                ggml_cuda_check_fusion_memory_ranges(graph,j,tops.size(),out_nodes,2,logits_may_alias) &&
                // the gate output must survive the selection writes (ids/weights may alias the logits, as in topk_moe_cuda)
                !overlaps(ids,gate) && !overlaps(weights,gate) && !overlaps(ids,weights)) {
            ggml_cuda_router_topk(ctx,router,gate,weights,ids,denom,scale,args);
            return 1+int(tops.size());
        }
    }
    ggml_cuda_router_pair(ctx,router,gate);
    return 1;
}
#endif

#if defined(GGML_USE_HIP)
static int ggml_cuda_try_moe_down_reduce(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    static const bool enabled = [] { const char * v = getenv("GGML_HIP_MOE_DOWN_REDUCE"); return !v || std::atoi(v) != 0; }();
    if (!enabled || !ctx.mmvq_cache.enabled || ctx.curr_stream_no != 0 || i+1 >= graph->n_nodes ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) { return 0; }
    const auto * down = graph->nodes[i];
    if (down->op != GGML_OP_MUL_MAT_ID || ggml_cuda_mm_has_scales(down) || down->ne[0] != 2048 || down->ne[1] != 8 ||
            ggml_nelements(down) != 2048*8) { return 0; }
    ggml_cuda_moe_weighted_reduction_match match;
    if (!ggml_cuda_match_moe_weighted_reduction(graph, i+1, match) || match.experts != down || match.expert_scale) { return 0; }
    const auto * w = down->src[0]; const auto * x = down->src[1]; const auto * ids = down->src[2];
    if ((w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q6_K) || w->ne[0] != 512 ||
            w->ne[1] != 2048 || w->ne[2] != 256 || w->ne[3] != 1 || x->type != GGML_TYPE_F32 ||
            x->ne[0] != 512 || x->ne[1] != 8 || ggml_nelements(x) != 4096 ||
            ids->type != GGML_TYPE_I32 || ggml_nelements(ids) != 8 || ids->ne[0] != 8) { return 0; }
    for (const auto * t : {w,x,ids,match.weights,static_cast<const ggml_tensor *>(match.dst)}) {
        if (!ggml_is_contiguous(t) || !t->buffer || t->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) { return 0; }
    }
    const int count = match.node_count+1, output = i+count-1;
    std::vector<ggml_op> ops;
    for (int j = i; j < i+count; ++j) { ops.push_back(graph->nodes[j]->op); }
    if (!ggml_can_fuse_subgraph(graph,i,count,ops.data(),&output,1) ||
            !ggml_cuda_check_fusion_memory_ranges(graph,i,count,&output,1)) { return 0; }
    const auto overlaps=[](const ggml_tensor * lhs,const ggml_tensor * rhs) {
        const uintptr_t l=reinterpret_cast<uintptr_t>(lhs->data),r=reinterpret_cast<uintptr_t>(rhs->data);
        return l<r+ggml_nbytes(rhs) && r<l+ggml_nbytes(lhs);
    };
    for(const auto * in:{w,ids,match.weights}) {
        if(overlaps(match.dst,in)) { return 0; }
    }
    ggml_cuda_moe_down_reduce(ctx,down,match.weights,match.dst);
    return count-1;
}
#endif

#if defined(GGML_USE_HIP)
static int ggml_cuda_try_q8_pair(ggml_backend_cuda_context & ctx,ggml_cgraph * graph,int i) {
    static const bool enabled=[] { const char *v=getenv("GGML_HIP_Q8_PAIR");return !v || std::atoi(v)!=0; }();
    if(!enabled || !ctx.mmvq_cache.enabled || ctx.curr_stream_no!=0 || i+1>=graph->n_nodes ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) { return 0; }
    auto *a=graph->nodes[i];auto *b=graph->nodes[i+1];
    if(a->op!=GGML_OP_MUL_MAT || b->op!=GGML_OP_MUL_MAT || ggml_cuda_mm_has_scales(a) || ggml_cuda_mm_has_scales(b) || a->src[1]!=b->src[1]) { return 0; }
    const auto *x=a->src[1];
    // One token, or up to 4 (speculative verification).
    const int64_t n_tokens=x->ne[1];
    if(x->type!=GGML_TYPE_F32 || x->ne[0]!=2048 || n_tokens<1 || n_tokens>4 || ggml_nelements(x)!=2048*n_tokens) { return 0; }
    for(const auto *o:{a,b}) {
        const auto *w=o->src[0];
        if(w->type!=GGML_TYPE_Q8_0 || w->ne[0]!=2048 || w->ne[1]<4096 || w->ne[1]>8192 || w->ne[1]%8 ||
                ggml_nelements(w)!=2048*w->ne[1] || o->type!=GGML_TYPE_F32 || ggml_nelements(o)!=w->ne[1]*n_tokens) { return 0; }
    }
    for(const ggml_tensor *t:{x,static_cast<const ggml_tensor *>(a->src[0]),static_cast<const ggml_tensor *>(b->src[0]),
            static_cast<const ggml_tensor *>(a),static_cast<const ggml_tensor *>(b)}) {
        if(!ggml_is_contiguous(t) || !t->buffer || t->buffer->buft!=ggml_backend_cuda_buffer_type(ctx.device)) { return 0; }
    }
    const ggml_op ops[]={GGML_OP_MUL_MAT,GGML_OP_MUL_MAT};const int outputs[]={i,i+1};
    if(!ggml_can_fuse_subgraph(graph,i,2,ops,outputs,2) || !ggml_cuda_check_fusion_memory_ranges(graph,i,2,outputs,2)) { return 0; }
    const auto overlaps=[](const ggml_tensor * lhs,const ggml_tensor * rhs) {
        const uintptr_t l=reinterpret_cast<uintptr_t>(lhs->data),r=reinterpret_cast<uintptr_t>(rhs->data);
        return l<r+ggml_nbytes(rhs) && r<l+ggml_nbytes(lhs);
    };
    if(overlaps(a,b)) { return 0; }
    for(const auto * out:{a,b})for(const ggml_tensor * in:{x,static_cast<const ggml_tensor *>(a->src[0]),static_cast<const ggml_tensor *>(b->src[0])}) {
        if(overlaps(out,in)) { return 0; }
    }
    ggml_cuda_q8_pair(ctx,a,b);return 1;
}
#endif

#if defined(GGML_USE_HIP)
static int ggml_cuda_try_prefill_gate_up(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    static const int mode = [] { const char * e = getenv("GGML_HIP_MMDQ_GATE_UP"); return e ? int(std::atoi(e) != 0) : -1; }();
    static const bool cache_enabled = [] { const char * e = getenv("GGML_HIP_MMDQ_F16_CACHE"); return !e || std::atoi(e) != 0; }();
    if (mode == 0 || !cache_enabled || i + 3 >= graph->n_nodes || ctx.curr_stream_no != 0 || !ctx.mmvq_cache.enabled ||
            !ctx.stream_context().concurrent_events.empty()) { return 0; }
    auto * a = graph->nodes[i];
    auto * b = graph->nodes[i + 1];
    if (ggml_cuda_mm_has_scales(a) || ggml_cuda_mm_has_scales(b) || !ggml_cuda_mmdq_gate_up_supported(a, b)) { return 0; }
    // Keep the MMQ dispatch check below for each projection. Only combine
    // intermediate batch sizes that already run the F16 MMDQ path.
    if (a->ne[1] < 385) { return 0; }
    if (mode < 0) {
        if (a->src[0]->type != GGML_TYPE_Q4_K || b->src[0]->type != GGML_TYPE_Q4_K ||
                a->src[0]->ne[0] != 6656 || a->ne[0] != 19968 || a->ne[1] > 1024 ||
                ggml_cuda_mmdq_layout(a->src[1])) { return 0; }
    }
    auto * activation = graph->nodes[i + 2];
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * up = nullptr;
    int last = i + 2;
    if (activation->op == GGML_OP_GLU && ggml_get_glu_op(activation) == GGML_GLU_OP_SWIGLU) {
        gate = activation->src[0];
        up = activation->src[1];
    } else if (activation->op == GGML_OP_UNARY && ggml_get_unary_op(activation) == GGML_UNARY_OP_SILU && i + 4 < graph->n_nodes) {
        gate = activation->src[0];
        auto * mul = graph->nodes[i + 3];
        if (mul->op != GGML_OP_MUL || mul->src[0] != activation) { return 0; }
        up = mul->src[1];
        activation = mul;
        ++last;
    }
    if (!((gate == a && up == b) || (gate == b && up == a)) || !ggml_are_same_shape(gate, activation)) { return 0; }
    auto * out = graph->nodes[last + 1];
    if (out->op != GGML_OP_MUL_MAT || ggml_cuda_mm_has_scales(out) || out->src[1] != activation ||
            !ggml_cuda_mmdq_rdna4_supported(out->src[0], activation, out) ||
            ggml_nbytes(activation)/2 > ctx.mmdq_cache.max_size) { return 0; }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    for (const auto * mm : {gate, up, static_cast<const ggml_tensor *>(out)}) {
        if (ggml_cuda_should_use_mmq(mm->src[0], cc, mm->src[1]->ne[1], 0)) { return 0; }
    }
    const ggml_tensor * tensors[] = {gate, up, gate->src[0], up->src[0], gate->src[1], out->src[0], activation, out};
    for (const ggml_tensor * t : tensors) {
        if (!t->buffer || t->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) || !ggml_is_contiguous(t)) { return 0; }
    }
    const int output = last + 1;
    ggml_op ops[5];
    for (int j = i; j <= output; ++j) { ops[j - i] = graph->nodes[j]->op; }
    if (!ggml_can_fuse_subgraph(graph, i, output - i + 1, ops, &output, 1)) { return 0; }
    const auto overlaps = [](const ggml_tensor * lhs, const ggml_tensor * rhs) {
        const uintptr_t l = (uintptr_t) lhs->data, r = (uintptr_t) rhs->data;
        return l < r + ggml_nbytes(rhs) && r < l + ggml_nbytes(lhs);
    };
    // Preserve the sequential projections: their separate outputs must remain independent, and the first write
    // cannot replace the input that the second projection still reads. In the SiLU/MUL form, SiLU must preserve up.
    if (overlaps(gate, up) || overlaps(a, a->src[1]) ||
            (last == i + 3 && overlaps(graph->nodes[i + 2], up))) { return 0; }
    // Both kernels finish reading their inputs before the final output can overwrite activation storage.
    for (const auto * w : {gate->src[0], up->src[0], out->src[0]}) {
        for (int j = i; j <= output; ++j) {
            if (overlaps(graph->nodes[j], w)) { return 0; }
        }
    }
    // The F16 result has a single consumer. Use the same stream-local
    // scratch as standalone MMDQ so capture never retains a growable cache slot.
    ggml_cuda_pool_alloc<half> f16(ctx.pool(), ggml_nelements(activation));
    ggml_cuda_mmdq_gate_up(ctx, gate, up, f16.get(), ggml_cuda_mmdq_layout(activation));
    ggml_cuda_mmdq_rdna4_f16(ctx, out->src[0], activation, out, f16.get());
    return output - i;
}

static int ggml_cuda_try_prefill_silu_quant(ggml_backend_cuda_context & ctx,ggml_cgraph * graph,int i) {
    static const bool enabled=[] { const char * v=getenv("GGML_HIP_PREFILL_SILU_QUANT"); return !v || atoi(v)!=0; }();
    if(!enabled || ctx.curr_stream_no!=0 || !ctx.mmvq_cache.enabled ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) { return 0; }
    auto * first=graph->nodes[i];
    const ggml_tensor * gate=nullptr,*up=nullptr;
    int last=i;
    if(first->op==GGML_OP_GLU && ggml_get_glu_op(first)==GGML_GLU_OP_SWIGLU && first->src[1]) {
        gate=first->src[0];up=first->src[1];
    } else if(first->op==GGML_OP_UNARY && ggml_get_unary_op(first)==GGML_UNARY_OP_SILU && i+1<graph->n_nodes) {
        auto * mul=graph->nodes[i+1];
        if(mul->op!=GGML_OP_MUL || mul->src[0]!=first) { return 0; }
        gate=first->src[0];up=mul->src[1];++last;
        // The fusion does not materialize the SiLU output.
        for (const ggml_tensor * source = up; source; source = source->view_src) {
            if (source == first) { return 0; }
        }
    } else { return 0; }
    auto * activation=graph->nodes[last];
    if(last+1>=graph->n_nodes) { return 0; }
    auto * out=graph->nodes[last+1];
    static const bool experts_enabled=[] { const char * v=getenv("GGML_HIP_PREFILL_EXPERT_SILU"); return !v || atoi(v)!=0; }();
    const bool experts=experts_enabled && out->op==GGML_OP_MUL_MAT_ID;
    if((out->op!=GGML_OP_MUL_MAT && !experts) || ggml_cuda_mm_has_scales(out) || out->src[1]!=activation || !ggml_are_same_shape(gate,up) ||
            !ggml_are_same_shape(gate,activation) || gate->ne[0]%512 || gate->ne[3]!=1) { return 0; }
    if(experts) {
        const auto * ids=out->src[2];
        if(gate->ne[1]!=8 || gate->ne[2]<32 || gate->ne[2]>65535 || !ids || ids->type!=GGML_TYPE_I32 ||
                ids->ne[0]!=8 || ids->ne[1]!=gate->ne[2] || ids->nb[0]!=sizeof(int32_t) ||
                ids->nb[1]<8*sizeof(int32_t) || ids->nb[1]%sizeof(int32_t) ||
                ggml_nelements(ids)!=8*gate->ne[2] || !ids->buffer ||
                ids->buffer->buft!=ggml_backend_cuda_buffer_type(ctx.device)) { return 0; }
    } else if(gate->ne[1]<32 || gate->ne[2]!=1) { return 0; }
    const auto * weight=out->src[0];
    if(weight->ne[2]!=(experts ? 256 : 1) || weight->ne[3]!=1 || weight->ne[0]!=gate->ne[0] ||
            !(weight->type==GGML_TYPE_Q4_K || weight->type==GGML_TYPE_Q5_K || weight->type==GGML_TYPE_Q6_K ||
              weight->type==GGML_TYPE_Q8_0 || weight->type==GGML_TYPE_IQ4_XS)) { return 0; }
    const bool mmq = ggml_cuda_should_use_mmq(weight, ggml_cuda_info().devices[ctx.device].cc,
        experts ? gate->ne[2] : gate->ne[1], experts ? weight->ne[2] : 0);
    for(const ggml_tensor * t:{gate,up,static_cast<const ggml_tensor *>(activation),static_cast<const ggml_tensor *>(out)}) {
        if(t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) || !t->buffer || t->buffer->buft!=ggml_backend_cuda_buffer_type(ctx.device)) { return 0; }
    }
    if(!ggml_is_contiguous(weight) || !weight->buffer || weight->buffer->buft!=ggml_backend_cuda_buffer_type(ctx.device)) { return 0; }
    if (!mmq) {
        static const bool f16_enabled = [] {
            const char * value = getenv("GGML_HIP_PREFILL_SILU_F16");
            const char * cache = getenv("GGML_HIP_MMDQ_F16_CACHE");
            return (!value || std::atoi(value) != 0) && (!cache || std::atoi(cache) != 0);
        }();
        if (!f16_enabled || experts || !ctx.stream_context().concurrent_events.empty() ||
                !ggml_cuda_mmdq_rdna4_supported(weight, activation, out) ||
                ggml_nbytes(activation)/2 > ctx.mmdq_cache.max_size) { return 0; }
    }
    ggml_op ops[3];for(int j=i;j<=last+1;++j) { ops[j-i]=graph->nodes[j]->op; }
    const int output=last+1;
    static const bool alias_enabled = [] { const char * e = getenv("GGML_HIP_PREFILL_SILU_ALIAS"); return !e || std::atoi(e) != 0; }();
    const bool staged_f16 = !mmq && alias_enabled;
    if(!ggml_can_fuse_subgraph(graph,i,output-i+1,ops,&output,1) ||
            (!experts && !staged_f16 && !ggml_cuda_check_fusion_memory_ranges(graph,i,output-i+1,&output,1))) { return 0; }
    const auto overlaps=[](const ggml_tensor * a,const ggml_tensor * b) {
        const uintptr_t x=(uintptr_t)a->data,y=(uintptr_t)b->data;
        return x<y+ggml_nbytes(b) && y<x+ggml_nbytes(a);
    };
    // Quantized activations are complete before the expert matmul writes its output.
    if(overlaps(out,weight) || (!experts && !staged_f16 && (overlaps(out,gate) || overlaps(out,up)))) { return 0; }
    if(experts && overlaps(out,out->src[2])) { return 0; }
    if (!mmq) {
        ggml_cuda_pool_alloc<half> f16(ctx.pool(), ggml_nelements(activation));
        ggml_cuda_silu_f16((const float *) gate->data, (const float *) up->data, f16.get(),
                ggml_nelements(activation), ctx.stream(), activation->ne[0], ggml_cuda_mmdq_layout(activation));
        ggml_cuda_mmdq_rdna4_f16(ctx, weight, activation, out, f16.get());
        return output - i;
    }
    ggml_cuda_mul_mat_q(ctx,weight,activation,experts ? out->src[2] : nullptr,out,nullptr,gate,up);
    return output-i;
}

static int ggml_cuda_try_conv_prefill(ggml_backend_cuda_context & ctx,ggml_cgraph * graph,int i) {
    static const bool enabled=[] { const char * v=getenv("GGML_HIP_PREFILL_CONV"); return !v || atoi(v)!=0; }();
    if(!enabled || ctx.curr_stream_no!=0 || !ctx.mmvq_cache.enabled ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) { return 0; }
    auto * cat=graph->nodes[i];
    if(cat->op!=GGML_OP_CONCAT || ggml_get_op_params_i32(cat,0)!=0 || cat->ne[2]!=1 || cat->ne[3]!=1) { return 0; }
    const auto * old=cat->src[0],*input=cat->src[1];
    const int64_t n=input->ne[0],h=cat->ne[1];
    if(n<32 || n>65535*32 || h%128 || old->ne[0]!=3 || old->ne[1]!=h || input->ne[1]!=h ||
            input->ne[2]!=1 || input->ne[3]!=1 || input->nb[0]!=h*4 || input->nb[1]!=4 || !ggml_is_contiguous(old)) { return 0; }
    // speculative decoding copies one state window per rollback slot (n_rs_seq + 1), see build_conv_state;
    // GGML_HIP_PREFILL_CONV_SNAP=0 leaves those graphs unfused
    static const bool snaps_enabled=[] { const char * v=getenv("GGML_HIP_PREFILL_CONV_SNAP"); return !v || atoi(v)!=0; }();
    std::vector<int> indices{i},copies;std::vector<ggml_op> ops{GGML_OP_CONCAT};
    int cv=-1;
    for(int j=i+1;j<graph->n_nodes && j<i+48;++j) {
        auto * t=graph->nodes[j];
        if(ggml_cuda_is_view_or_noop(t)) { if(t->view_src==cat) { indices.push_back(j);ops.push_back(t->op); } continue; }
        if(t->op==GGML_OP_CPY && t->src[0]->view_src==cat && copies.size()<8) {
            copies.push_back(j);indices.push_back(j);ops.push_back(t->op);continue;
        }
        if(t->op==GGML_OP_SSM_CONV && !copies.empty() && t->src[0]==cat) { cv=j; }
        break;
    }
    if(cv<0 || cv+1>=graph->n_nodes || (copies.size()>1 && !snaps_enabled)) { return 0; }
    auto * conv=graph->nodes[cv],*out=graph->nodes[cv+1];
    const auto * w=conv->src[1];
    if(out->op!=GGML_OP_UNARY || ggml_get_unary_op(out)!=GGML_UNARY_OP_SILU || out->src[0]!=conv ||
            w->ne[0]!=4 || w->ne[1]!=h || ggml_nelements(w)!=4*h || out->ne[0]!=h || ggml_nelements(out)!=h*n) { return 0; }
    for(const ggml_tensor * t:{old,input,w,static_cast<const ggml_tensor *>(cat),static_cast<const ggml_tensor *>(out)}) {
        if(t->type!=GGML_TYPE_F32 || (t!=input && !ggml_is_contiguous(t)) || !t->buffer || t->buffer->buft!=ggml_backend_cuda_buffer_type(ctx.device)) { return 0; }
    }
    const auto overlaps=[](const ggml_tensor * a,const ggml_tensor * b) {
        const uintptr_t x=(uintptr_t)a->data,y=(uintptr_t)b->data;
        return x<y+ggml_nbytes(b) && y<x+ggml_nbytes(a);
    };
    // one window: the final one, to `state`; several: each window [keep, keep + 3) of cat with 1 <= keep <= n
    ggml_cuda_conv_states snaps{};
    for(const int cp:copies) {
        const auto * view=graph->nodes[cp]->src[0],*state=graph->nodes[cp]->src[1];
        const size_t keep=view->view_offs/4;
        if(view->view_offs%4 || keep<1 || keep>size_t(n) || (copies.size()==1 && keep!=size_t(n)) ||
                view->ne[0]!=3 || view->ne[1]!=h || ggml_nelements(view)!=3*h ||
                view->nb[0]!=4 || view->nb[1]!=size_t((n+3)*4) || ggml_nelements(state)!=3*h ||
                state->type!=GGML_TYPE_F32 || !ggml_is_contiguous(state) || !state->buffer ||
                state->buffer->buft!=ggml_backend_cuda_buffer_type(ctx.device) || overlaps(state,out) || overlaps(state,cat)) { return 0; }
        for(const auto * in:{old,input,w}) { if(overlaps(state,in)) { return 0; } }
        for(int d=0;d<snaps.n;++d) { if(overlaps(state,graph->nodes[copies[d]]->src[1])) { return 0; } }
        snaps.dst[snaps.n]=static_cast<float *>(state->data);snaps.keep[snaps.n]=int(keep);++snaps.n;
    }
    indices.push_back(cv);ops.push_back(GGML_OP_SSM_CONV);indices.push_back(cv+1);ops.push_back(GGML_OP_UNARY);
    std::vector<int> outputs=copies;outputs.push_back(cv+1);
    if(!ggml_can_fuse_subgraph_ext(graph,indices.data(),indices.size(),ops.data(),outputs.data(),outputs.size())) { return 0; }
    bool scratch=false;
    for(const auto * in:{old,input,w}) { scratch=scratch || overlaps(out,in); }
    if(scratch) {
        if(overlaps(cat,out)) { return 0; }
        for(const auto * in:{old,input,w}) { if(overlaps(cat,in)) { return 0; } }
    }
    const auto * state=graph->nodes[copies[0]]->src[1];
    ggml_cuda_conv_prefill(ctx,cat,w,state,out,scratch,copies.size()>1 ? &snaps : nullptr);
    return cv+1-i;
}
#endif

#if defined(GGML_USE_HIP)
// Decode: a gated activation (SWIGLU, or the fused unary * mul) whose output feeds a matrix-vector product writes the Q8_1
// copy of its output into the MMVQ cache in the same kernel, and the product skips quantize_q8_1 (one kernel less per
// FFN and per attention output gate). Values are those of quantize_q8_1 on the stored output. GGML_HIP_GLU_Q8=0 disables.
// Returns the graph index of the consuming MUL_MAT and its Q8_1 cache slot (reserved for the consumer's view of act).
static void * ggml_cuda_glu_q8_slot(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i, const ggml_tensor * act,
        int & i_mm, int64_t & K, int64_t & nrows_K) {
    static const bool enabled = [] {
        const char * value = getenv("GGML_HIP_GLU_Q8");
        return !value || std::atoi(value) != 0;
    }();
    if (!enabled || ctx.curr_stream_no != 0 || !ctx.mmvq_cache.enabled || !ctx.stream_context().concurrent_events.empty() ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) {
        return nullptr;
    }
    if (act->type != GGML_TYPE_F32 || !ggml_is_contiguous(act) || !act->buffer ||
            act->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) {
        return nullptr;
    }
    int j = i + 1;
    while (j < graph->n_nodes && j <= i + 4 && ggml_cuda_is_view_or_noop(graph->nodes[j])) {
        ++j;
    }
    if (j >= graph->n_nodes || j > i + 4) {
        return nullptr;
    }
    const ggml_tensor * mm = graph->nodes[j];
    if (mm->op != GGML_OP_MUL_MAT || (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !ggml_is_quantized(mm->src[0]->type)) {
        return nullptr;
    }
    const ggml_tensor * src1 = mm->src[1];
    const bool view_of_act = src1 == act ||
        (src1->view_src == act && src1->view_offs == 0 && ggml_nelements(src1) == ggml_nelements(act));
    if (!view_of_act || src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) || src1->ne[0] % QK8_1 != 0 ||
            src1->ne[1] > MMVQ_MAX_BATCH_SIZE || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return nullptr;
    }
    const int64_t K_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    if (size_t(src1->ne[1])*(K_padded/QK8_1)*sizeof(block_q8_1) > ctx.mmvq_cache.capacity) {
        return nullptr;
    }
    i_mm    = j;
    K       = src1->ne[0];
    nrows_K = src1->ne[1];
    return ctx.mmvq_cache.reserve(src1);
}

int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// A zero row stride broadcasts the same vocabulary IDs to all four draft
// positions. Only skip the full projection when nothing else reads it.
static bool ggml_cuda_try_q6_k_rows(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    const auto * mm = graph->nodes[i];
    const auto * w = mm->src[0];
    const auto * x = mm->src[1];
    if (w->type != GGML_TYPE_Q6_K || w->ne[0] != 2048 || x->ne[1] != 4 ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) ||
            !ggml_can_fuse_subgraph(graph, i, { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_GET_ROWS }, { i + 2 })) {
        return false;
    }
    const auto * view = graph->nodes[i + 1];
    auto * dst = graph->nodes[i + 2];
    const auto * ids = dst->src[1];
    const int output = i + 2;
    if (view->src[0] != mm || dst->src[0] != view || view->ne[0] != 1 || view->ne[1] != w->ne[1] ||
            view->ne[2] != 4 || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->nb[1] != 0 ||
            ids->ne[0] < 1 || ids->ne[0] >= w->ne[1] || w->ne[1] > INT_MAX/8 || !ggml_is_matrix(w) ||
            !ggml_is_matrix(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) ||
            x->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !w->buffer || ggml_cuda_mm_has_scales(mm) || ggml_prec_get_src(mm, 1) != GGML_PREC_UNDEFINED ||
            w->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i, 3, &output, 1, nullptr, true)) {
        return false;
    }
    ggml_cuda_mmvq_q6_k_rows(ctx, w, x, ids, dst);
    return true;
}

static bool ggml_cuda_can_hc_up(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    const auto * mm = graph->nodes[i];
    const auto * w = mm->src[0];
    const auto * act = mm->src[1];
    const int64_t nt = act->ne[1];
    const bool pp = nt >= 128 && nt <= 4096;
    if (w->type != GGML_TYPE_Q8_0 || w->ne[0] != 256 || w->ne[1] != 8192 || (nt != 4 && !pp) ||
            !ctx.mmvq_cache.enabled || ctx.curr_stream_no != 0 || !ctx.stream_context().concurrent_events.empty() ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) ||
            !ggml_can_fuse_subgraph(graph, i, { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE }, { i + 2 })) {
        return false;
    }
    const auto * gate = graph->nodes[i + 1];
    auto * pre = graph->nodes[i + 2];
    const auto * x = pre->src[0];
    const int output = i + 2;
    // Both paths pack act before writing pre, so the allocator can reuse act's memory.
    if (gate->src[0] != mm || pre->src[1] != gate || !ggml_get_op_params_i32(pre, 1) ||
            x->type != GGML_TYPE_F32 || x->ne[0] != 2048 || x->ne[1] != 4 || x->ne[2] != nt || x->ne[3] != 1 ||
            !ggml_are_same_shape(x, gate) || !ggml_is_matrix(w) ||
            (pp && (!ggml_cuda_is_aligned(x, 16) || !ggml_cuda_is_aligned(pre, 16))) ||
            !ggml_is_matrix(act) || act->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            pre->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || !ggml_is_contiguous(act) ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(pre) ||
            !w->buffer || ggml_cuda_mm_has_scales(mm) || ggml_prec_get_src(mm, 1) != GGML_PREC_UNDEFINED ||
            w->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i, 3, &output, 1, act, true)) {
        return false;
    }
    return true;
}

static bool ggml_cuda_try_hc_up(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i,
                                 const ggml_tensor * scale = nullptr) {
    if (!ggml_cuda_can_hc_up(ctx, graph, i)) {
        return false;
    }
    const auto * mm = graph->nodes[i];
    auto * pre = graph->nodes[i+2];
    const bool pp = mm->src[1]->ne[1] >= 128;
    if (pp) {
        ggml_cuda_hc_up_mmq(ctx, mm, pre, scale);
    } else {
        ggml_cuda_hc_up_q8(ctx, mm, pre, scale);
    }
    return true;
}

static bool ggml_cuda_can_hc_silu(ggml_cgraph * graph, int i) {
    ggml_tensor * scale = graph->nodes[i];
    const bool pp = scale->ne[1] >= 128 && scale->ne[1] <= 4096;
    if (scale->ne[0] != 260 || (!pp && scale->ne[1] > 4) || !ggml_is_matrix(scale) ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || !ggml_is_contiguous(scale->src[0]) ||
            i+3 >= graph->n_nodes || !ggml_can_fuse_subgraph(graph, i,
                { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY }, { i, i+2 })) {
        return false;
    }
    ggml_tensor * view = graph->nodes[i+1];
    ggml_tensor * silu = graph->nodes[i+2];
    ggml_tensor * mm   = graph->nodes[i+3];
    if (view->src[0] != scale || view->data != scale->data || view->ne[0] != 256 ||
            view->ne[1] != scale->ne[1] || !ggml_is_matrix(view) || view->nb[0] != sizeof(float) ||
            view->nb[1] != scale->nb[1] || silu->src[0] != view || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
            mm->op != GGML_OP_MUL_MAT || mm->src[1] != silu || mm->src[0]->type != GGML_TYPE_Q8_0) {
        return false;
    }
    return true;
}

static int ggml_cuda_try_hc_silu(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i, bool with_down = false) {
    if (!ggml_cuda_can_hc_silu(graph, i)) {
        return 0;
    }
    auto * scale = graph->nodes[i];
    auto * silu  = graph->nodes[i+2];
    const bool pp = scale->ne[1] >= 128;
    if (with_down) {
        // Keep the entire scaled projection for the injection view. The
        // down projection, SiLU and up projection must have no other users.
        const auto * down = scale->src[0];
        const int outputs[] = { i, i+5 };
        if (down != graph->nodes[i-1] || !ggml_can_fuse_subgraph(graph, i-1, {
                    GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY,
                    GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE }, { i, i+5 }) ||
                !ggml_cuda_check_fusion_memory_ranges(graph, i-1, 7, outputs, 2, nullptr, true)) {
            return 0;
        }
        const auto * w = down->src[0];
        const auto * x = down->src[1];
        const auto * pre = graph->nodes[i+5];
        const uintptr_t a = reinterpret_cast<uintptr_t>(pre->data);
        const uintptr_t b = reinterpret_cast<uintptr_t>(scale->data);
        if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_Q8_0 || w->ne[0] != 8192 || w->ne[1] != 260 ||
                !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
                !w->buffer || ggml_cuda_mm_has_scales(down) || ggml_prec_get_src(down, 1) != GGML_PREC_UNDEFINED ||
                w->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
                (a < b + ggml_nbytes(scale) && b < a + ggml_nbytes(pre))) {
            return 0;
        }
        return ggml_cuda_try_hc_up(ctx, graph, i+3, scale) ? 6 : 0;
    }
    if (pp) {
        // Only scale and pre survive this chain. The first launch finishes
        // reading the raw projection before the second launch writes pre.
        const bool fused = ggml_can_fuse_subgraph(graph, i, { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY,
                    GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE }, { i, i+5 }) &&
                ggml_cuda_check_fusion_memory_ranges(graph, i, 1, &i, 1,
                    scale->data == scale->src[0]->data ? scale->src[0] : nullptr, true) &&
                ggml_cuda_try_hc_up(ctx, graph, i+3, scale);
        return fused ? 5 : 0;
    }
    // The full scale output survives for the injection view. The compact
    // SiLU result must not overwrite the inputs or the scaled tensor.
    const int output = i+2;
    if (!ggml_cuda_check_fusion_memory_ranges(graph, i, 3, &output, 1, nullptr, true) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i+1, 2, &output, 1, nullptr, true) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i, 1, &i, 1,
                scale->data == scale->src[0]->data ? scale->src[0] : nullptr, true)) {
        return 0;
    }
    int i_mm = 0;
    int64_t k = 0, rows = 0;
    void * q8 = ggml_cuda_glu_q8_slot(ctx, graph, i+2, silu, i_mm, k, rows);
    if (!q8) {
        return 0;
    }
    ggml_cuda_op_hc_silu(ctx, scale, silu, q8);
    return 2;
}

// Keep only the residual, one RMS factor per stream and the packed projection
// input. Both consumers of the normalized rows must belong to this chain.
static bool ggml_cuda_try_compact_hc(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto * post = graph->nodes[i+2];
    auto * norm = graph->nodes[i+4];
    const int64_t nt = post->ne[2];
    if (nt < 128 || nt > 4096 || i+13 >= graph->n_nodes ||
            !ggml_can_fuse_subgraph(graph, i+2, { GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL,
                GGML_OP_RESHAPE, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY,
                GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE }, { i+2, i+8, i+13 })) {
        return false;
    }
    const auto * flat = graph->nodes[i+5];
    const auto * rows = graph->nodes[i+6];
    auto * down = graph->nodes[i+7];
    const auto * w = down->src[0];
    auto * scale = graph->nodes[i+8];
    auto * pre = graph->nodes[i+13];
    if (flat->src[0] != norm || rows->src[0] != flat || down->src[1] != flat || pre->src[0] != rows ||
            scale->src[0] != down || norm->src[1]->type != GGML_TYPE_F32 ||
            w->type != GGML_TYPE_Q8_0 || w->ne[0] != 8192 || w->ne[1] != 260 ||
            !ggml_cuda_is_aligned(post, 16) || !ggml_cuda_is_aligned(norm->src[1], 16) ||
            !ggml_is_matrix(w) || !ggml_is_contiguous(w) || !ggml_is_contiguous(down) || down->type != GGML_TYPE_F32 ||
            !w->buffer || w->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
            ggml_cuda_mm_has_scales(down) || ggml_prec_get_src(down, 1) != GGML_PREC_UNDEFINED ||
            !ggml_cuda_should_use_mmq(w, ggml_cuda_info().devices[ctx.device].cc, nt, 0) ||
            !ggml_cuda_can_hc_silu(graph, i+8) || !ggml_cuda_can_hc_up(ctx, graph, i+11)) {
        return false;
    }
    // The full FP32 norm is dead. Put packed MMQ blocks at the start of
    // its allocation and 4*nt factors at the end, without growing the cache.
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const auto x = uintptr_t(a->data);
        const auto y = uintptr_t(b->data);
        return x < y + ggml_nbytes(b) && y < x + ggml_nbytes(a);
    };
    const int output = i+4;
    if (ggml_cuda_mul_mat_q_src1_nbytes(w, flat) + 4*nt*sizeof(float) > ggml_nbytes(norm) ||
            !ggml_cuda_is_aligned(norm, 16) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i, 5, &output, 1, nullptr, true) ||
            overlaps(post, norm) || overlaps(scale, pre) || overlaps(norm, w) || overlaps(post, w) ||
            overlaps(down, w) || (down->data != scale->data && overlaps(down, scale))) {
        return false;
    }
    // Residual and gamma are read again in the final kernel. The norm
    // storage must also remain intact until the last factor has been read.
    const auto * up = graph->nodes[i+11]->src[0];
    if (overlaps(norm, up) || overlaps(post, up) || overlaps(down, up) || overlaps(scale, up)) {
        return false;
    }
    for (const auto * dst : { down, scale, pre }) {
        if (overlaps(dst, post) || overlaps(dst, norm) || overlaps(dst, norm->src[1])) {
            return false;
        }
    }
    void * mmq = norm->data;
    ggml_cuda_op_hc_post_rms(ctx, post, norm, nullptr, mmq, true);
    ggml_cuda_mul_mat_q(ctx, w, flat, nullptr, down, nullptr, nullptr, nullptr, mmq);
    ggml_cuda_hc_up_mmq(ctx, graph->nodes[i+11], pre, scale, norm);
    return true;
}

static bool ggml_cuda_try_shared_expert_add(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i,
                                            bool project = false) {
    const auto * sig = graph->nodes[i];
    if (sig->ne[0] != 1 || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) ||
            !ggml_can_fuse_subgraph(graph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i+2 })) {
        return false;
    }
    const auto * gate   = sig->src[0];
    const auto * mul    = graph->nodes[i+1];
    auto * add          = graph->nodes[i+2];
    const auto * shared = mul->src[0];
    const auto * routed = add->src[0];
    if (mul->src[1] != sig || add->src[1] != mul || !ggml_is_matrix(gate) || !ggml_is_matrix(add) ||
            add->ne[0] != 2048 || add->ne[1] > INT_MAX/2048 || gate->ne[1] != add->ne[1] ||
            !ggml_are_same_shape(shared, add) || !ggml_are_same_shape(routed, add) ||
            gate->type != GGML_TYPE_F32 || shared->type != GGML_TYPE_F32 || routed->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate) || !ggml_is_contiguous(shared) ||
            !ggml_is_contiguous(routed) || !ggml_is_contiguous(add)) {
        return false;
    }
    const int output = i+2;
    if (project) {
        if (shared != graph->nodes[i-1] || shared->ne[1] != 4 || ctx.curr_stream_no != 0 ||
                !ctx.mmvq_cache.enabled || !ctx.stream_context().concurrent_events.empty() ||
                ggml_cuda_mm_has_scales(shared) || ggml_prec_get_src(shared, 1) != GGML_PREC_UNDEFINED ||
                !ggml_can_fuse_subgraph(graph, i-1, { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { output })) {
            return false;
        }
        const auto * w = shared->src[0];
        const auto * x = shared->src[1];
        if (w->type != GGML_TYPE_Q8_0 || w->ne[0] != 512 || w->ne[1] != 2048 || x->type != GGML_TYPE_F32 ||
                !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
                !w->buffer || w->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
                !ggml_cuda_check_fusion_memory_ranges(graph, i-1, 4, &output, 1,
                    add->data == routed->data ? routed : nullptr, true)) {
            return false;
        }
        ggml_cuda_mmvq_shared_add(ctx, shared, gate, routed, add);
        return true;
    }
    const auto * alias = add->data == shared->data ? shared : add->data == routed->data ? routed : nullptr;
    if (!ggml_cuda_check_fusion_memory_ranges(graph, i, 3, &output, 1, alias, true)) {
        return false;
    }
    ggml_cuda_shared_expert_add(ctx, gate, shared, routed, add);
    return true;
}

// SWIGLU: the slot is committed right away and the product (or a fusion starting there) runs here.
static int ggml_cuda_try_swiglu_q8(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    ggml_tensor * glu = graph->nodes[i];
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) {
        return 0;
    }
    const ggml_tensor * src0 = glu->src[0];
    const ggml_tensor * src1 = glu->src[1];
    if (src0->type != GGML_TYPE_F32 || !ggml_is_contiguous_1(src0) || src0->nb[0] != sizeof(float) ||
            (src1 && (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous_1(src1) || src1->nb[0] != sizeof(float) ||
                      src1->ne[0] != src0->ne[0]))) {
        return 0;
    }
    int i_mm = 0;
    int64_t K = 0, nrows_K = 0;
    void * q8 = ggml_cuda_glu_q8_slot(ctx, graph, i, glu, i_mm, K, nrows_K);
    if (!q8) {
        return 0;
    }
    // as ggml_cuda_op_unary_gated
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0]/2;
    const float * x = (const float *) src0->data;
    const float * g = src1 ? (const float *) src1->data : (const float *) src0->data;
    if (!src1) {
        const int32_t swapped = ((const int32_t *) glu->op_params)[1];
        x += swapped ? nc : 0;
        g += swapped ? 0 : nc;
    }
    const int64_t o0 = src0->nb[1]/sizeof(float);
    const int64_t o1 = src1 ? src1->nb[1]/sizeof(float) : o0;
    ggml_cuda_unary_gated_q8_1(GGML_UNARY_OP_SILU, x, g, (float *) glu->data, q8, nc, o0, o1, K, nrows_K, ctx.stream());
    ctx.mmvq_cache.invalidate_write(glu);
    ctx.mmvq_cache.commit();

    ggml_tensor * mm = graph->nodes[i_mm];
    const int n = ggml_cuda_try_fuse(&ctx, graph, i_mm);
    if (n == 0) {
        GGML_ASSERT(ggml_cuda_compute_forward(ctx, mm));
    }
    return i_mm - i + n;
}

// UNARY (SILU/SIGMOID) * MUL fused: the graph loop commits the slot after the two nodes.
static bool ggml_cuda_try_unary_mul_q8(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    const ggml_tensor * unary = graph->nodes[i];
    ggml_tensor * mul = graph->nodes[i + 1];
    const ggml_unary_op op = ggml_get_unary_op(unary);
    if (op != GGML_UNARY_OP_SILU && op != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    const ggml_tensor * x = unary->src[0];
    const ggml_tensor * g = mul->src[0] == unary ? mul->src[1] : mul->src[0];
    if (x->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, g) ||
            !ggml_are_same_shape(x, mul) || !ggml_is_contiguous_1(x) || !ggml_is_contiguous_1(g) ||
            x->nb[0] != sizeof(float) || g->nb[0] != sizeof(float) || ggml_nrows(x) != x->ne[1]) {
        return false;
    }
    int i_mm = 0;
    int64_t K = 0, nrows_K = 0;
    void * q8 = ggml_cuda_glu_q8_slot(ctx, graph, i + 1, mul, i_mm, K, nrows_K);
    if (!q8) {
        return false;
    }
    ggml_cuda_unary_gated_q8_1(op, (const float *) x->data, (const float *) g->data, (float *) mul->data, q8,
        x->ne[0], x->nb[1]/sizeof(float), g->nb[1]/sizeof(float), K, nrows_K, ctx.stream());
    return true;
}

// CONT of a strided view (Qwen3.x attention gate, interleaved with Q in one projection) + UNARY * MUL: the gated kernel
// reads the view directly, the copy is not materialized.
static int ggml_cuda_try_cont_unary_mul_q8(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    ggml_tensor * cont = graph->nodes[i];
    if (cont->op != GGML_OP_CONT || i + 2 >= graph->n_nodes) {
        return 0;
    }
    const ggml_tensor * unary = graph->nodes[i + 1];
    ggml_tensor * mul = graph->nodes[i + 2];
    if (unary->op != GGML_OP_UNARY || unary->src[0] != cont || mul->op != GGML_OP_MUL ||
            (mul->src[0] != unary && mul->src[1] != unary)) {
        return 0;
    }
    const ggml_unary_op op = ggml_get_unary_op(unary);
    if (op != GGML_UNARY_OP_SILU && op != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    const ggml_tensor * view = cont->src[0];
    const ggml_tensor * g = mul->src[0] == unary ? mul->src[1] : mul->src[0];
    // view [inner, pieces, rows] -> cont [inner*pieces, rows]
    if (view->type != GGML_TYPE_F32 || cont->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            view->nb[0] != sizeof(float) || view->nb[1] % sizeof(float) || view->nb[2] % sizeof(float) || view->ne[3] != 1 ||
            cont->ne[2] != 1 || cont->ne[3] != 1 || view->ne[0]*view->ne[1] != cont->ne[0] || view->ne[2] != cont->ne[1] ||
            !ggml_are_same_shape(cont, g) || !ggml_are_same_shape(cont, mul) || !ggml_is_contiguous_1(g) ||
            g->nb[0] != sizeof(float) || !view->buffer || view->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) {
        return 0;
    }
    const int out = i + 2;
    if (!ggml_can_fuse_subgraph(graph, i, {GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL}, {out})) {
        return 0;
    }
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t x = reinterpret_cast<uintptr_t>(a->data), y = reinterpret_cast<uintptr_t>(b->data);
        return x < y + ggml_nbytes(b) && y < x + ggml_nbytes(a);
    };
    const ggml_tensor * vsrc = view->view_src ? view->view_src : view;
    if (overlaps(mul, vsrc) || (overlaps(mul, g) && mul->data != g->data)) {
        return 0;
    }
    int i_mm = 0;
    int64_t K = 0, nrows_K = 0;
    void * q8 = ggml_cuda_glu_q8_slot(ctx, graph, i + 2, mul, i_mm, K, nrows_K);
    if (!q8) {
        // Prefill (no Q8_1 slot): fold only the copy (GGML_HIP_PREFILL_GATE_CONT=0 off)
        static const bool fold_cont = [] { const char * e = getenv("GGML_HIP_PREFILL_GATE_CONT"); return !e || std::atoi(e) != 0; }();
        if (!fold_cont) {
            return 0;
        }
        ggml_cuda_unary_gated_strided(op, (const float *) view->data, (const float *) g->data, (float *) mul->data,
            ggml_nelements(mul), cont->ne[0], view->nb[2]/sizeof(float), g->nb[1]/sizeof(float), view->ne[0],
            view->nb[1]/sizeof(float), ctx.stream());
        return 2;
    }
    ggml_cuda_unary_gated_q8_1(op, (const float *) view->data, (const float *) g->data, (float *) mul->data, q8,
        cont->ne[0], view->nb[2]/sizeof(float), g->nb[1]/sizeof(float), K, nrows_K, ctx.stream(),
        view->ne[0], view->nb[1]/sizeof(float));
    return 2;
}
#endif

// ggml_cast: a CPY that is its own src[1]
static bool ggml_cuda_is_cast(const ggml_tensor * t) {
    return t->op == GGML_OP_CPY && t->src[1] == t;
}

// conv history of a recurrent layer (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x) -> the store (VIEW, RESHAPE, VIEW, CPY) -> TRANSPOSE -> CONT -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    ggml_tensor *       silu  = nd[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_dst columns; past 64 tokens tile 0 writes the store, so n_dst must not need window columns
    if (n_dst < 1 || n_dst > n_conv + n_t || (n_t > 64 && n_dst > n_t) || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    // the store views are views of the history outside the group
    const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], ops[9] };
    const int     outs[]    = { i + 5, i + 9 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the history itself
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state<float> args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// conv state of a recurrent layer without rollback (build_conv_state):
// CONCAT(state, x^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> SILU
// if x is not F32, a cast of the state to the type of x comes first
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    const int n_cast = ggml_cuda_is_cast(cgraph->nodes[i]) ? 1 : 0;
    const int j      = i + n_cast; // the CONCAT
    if (j + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[j + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + j;

    const ggml_tensor * cat   = nd[0];
    const ggml_tensor * tail  = nd[1];
    const ggml_tensor * store = nd[2];
    const ggml_tensor * conv  = nd[4];
    ggml_tensor *       silu  = nd[5];

    const ggml_tensor * state_x = cat->src[0]; // the state as the type of x
    const ggml_tensor * state   = n_cast ? state_x->src[0] : state_x;
    const ggml_tensor * xt      = cat->src[1];
    const ggml_tensor * w       = conv->src[1];

    if ((n_cast && state_x != cgraph->nodes[i]) || ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE ||
        tail->src[0] != cat || tail->view_src != cat || nd[3]->src[0] != tail || nd[3]->src[1] != store || conv->src[0] != cat ||
        silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x = xt->src[0];

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    // the state and the store are F32, x and the conv F32 or BF16
    const ggml_type type_x = x->type;
    if (type_x != GGML_TYPE_F32 && type_x != GGML_TYPE_BF16) {
        return 0;
    }
    for (const ggml_tensor * t : { state, store, w }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { state_x, x, cat, tail, conv, (const ggml_tensor *) silu }) {
        if (t->type != type_x || t->nb[0] != ggml_type_size(type_x)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_conv columns of each channel, one row of the state per seq
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*ggml_type_size(type_x) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    // the group: the cast if there is one, and the nodes above except the cell, a view of the state outside the group
    int     idxs[n];
    ggml_op ops_ext[n];
    int     n_sub = 0;
    if (n_cast) {
        idxs[n_sub]      = i;
        ops_ext[n_sub++] = GGML_OP_CPY;
    }
    for (const int k : { 0, 1, 3, 4, 5 }) {
        idxs[n_sub]      = j + k;
        ops_ext[n_sub++] = ops[k];
    }
    const int outs[] = { j + 3, j + 5 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself
    if (state->data != store->data || state->nb[1] != n_conv*sizeof(float) || state->nb[2] != store->nb[1]) {
        return 0;
    }
    for (const ggml_tensor * src : { state, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    const auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        ggml_cuda_ssm_conv_state<T> args = {};
        args.state    = (const float *) state->data;
        args.state_sc = n_conv;
        args.state_sj = 1;
        args.state_ss = state->nb[2]/sizeof(float);
        args.x        = (const T *) x->data;
        args.x_st     = x->nb[1]/sizeof(T);
        args.x_ss     = x->nb[2]/sizeof(T);
        args.store    = (float *) store->data;
        args.store_sc = n_conv;
        args.store_sj = 1;
        args.store_ss = store->nb[1]/sizeof(float);
        args.n_dst    = n_conv;
        ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    };
    switch (type_x) {
        case GGML_TYPE_F32:  launch(float{});       break;
        case GGML_TYPE_BF16: launch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported type %s", ggml_type_name(type_x));
    }
    return n_cast + n - 1;
}

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// index of t in nodes [lo, hi), -1 if none
static int ggml_cuda_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes `moved` (sorted) to right before node `end`, the other nodes keep their order
// state is what the moved nodes write in place (or null): no node in between may read or write it
static bool ggml_cuda_gather_nodes(ggml_cgraph * cgraph, const std::vector<int> & moved, int end, const ggml_tensor * state) {
    const int start = moved.front();

    std::vector<ggml_tensor *> run, kept;
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < moved.size() && moved[k] == j) {
            run.push_back(cgraph->nodes[j]);
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != moved.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src) || (state && ggml_cuda_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_cuda_view_root(src) == state))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

// gather the nodes of ggml_cuda_try_fuse_ssm_conv_hist or ggml_cuda_try_fuse_ssm_conv_state that end at the SILU at
// silu_idx, and keep x until the SILU
// no batch size checks here, graph_optimize must give the same node order for every ubatch size
static void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int silu_idx, ggml_backend_graph_optimize_params * params) {
    if (silu_idx < 5) {
        return;
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return;
    }

    // with rollback the conv reads CONT(TRANSPOSE(cat)), without it the concat
    const ggml_tensor * cat = conv->src[0];
    int                 end = silu_idx - 1;
    if (cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE && cgraph->nodes[silu_idx - 2] == cat &&
        cgraph->nodes[silu_idx - 3] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = end == silu_idx - 3;
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
    // without rollback, an x that is not F32 has a cast of the state in front of the concat
    const ggml_tensor * cast = !hist && ggml_cuda_is_cast(win) ? win : nullptr;
    if (hist ? win->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE) {
        return;
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_cuda_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    // the store: CPY(VIEW(cat), VIEW(state))
    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    // the gather checks only the state against the nodes in between, so the cast must read the state
    const ggml_tensor * state = ggml_cuda_view_root(cpy->src[1]);
    if (cast && ggml_cuda_view_root(cast->src[0]) != state) {
        return;
    }

    // the nodes of the run in graph order, the view of the state has a RESHAPE in front with rollback
    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (cast) {
        run.insert(run.begin(), cast);
    }
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }
    std::vector<int> moved;
    for (const ggml_tensor * t : run) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? lo : moved.back() + 1, end);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, end, state)) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
    }
}

// gated delta net with its inputs (single gate):
// RMS_NORM -> SCALE (q), RMS_NORM -> SCALE (k), ADD(alpha, dt) -> SOFTPLUS -> MUL(a) -> RESHAPE (gate), SIGMOID (beta),
// GATED_DELTA_NET -> the stores of ggml_cuda_try_gdn_cache_fusion
static int ggml_cuda_try_fuse_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd  = cgraph->nodes + i;
    ggml_tensor *  gdn = nd[9];

    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_SIGMOID ||
        gdn->src[0] != nd[1] || gdn->src[1] != nd[3] || gdn->src[3] != nd[7] || gdn->src[4] != nd[8]) {
        return 0;
    }

    const ggml_tensor * q     = nd[0]->src[0];
    const ggml_tensor * k     = nd[2]->src[0];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * alpha = nd[4]->src[0];
    const ggml_tensor * dt    = nd[4]->src[1];
    const ggml_tensor * a     = nd[6]->src[1];
    const ggml_tensor * beta  = nd[8]->src[0];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    // q, k and their norms are F32 or BF16, the rest is F32
    const ggml_type type_qk = q->type;
    if (type_qk != GGML_TYPE_F32 && type_qk != GGML_TYPE_BF16) {
        return 0;
    }
    for (int j = 0; j < n; ++j) {
        if (nd[j]->type != (j < 4 ? type_qk : GGML_TYPE_F32)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { q, k }) {
        if (t->type != type_qk || t->nb[0] != ggml_type_size(type_qk)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // the kernel norms a row of 128 values per warp, as the rms_norm kernel does for aligned rows
    if (S_v != 128 || q->ne[0] != S_v ||
        !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
        !ggml_cuda_is_aligned(q, 16) || !ggml_cuda_is_aligned(k, 16) ||
        (uintptr_t) nd[1]->data % 16 != 0 || (uintptr_t) nd[3]->data % 16 != 0 ||
        ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
        ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        return 0;
    }

    // the gate and beta are one value per head, alpha is read with the strides of beta
    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs || !ggml_are_same_shape(nd[7], beta) ||
        alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
        !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
        alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    // only together with the stores, and only where the kernel with the prologue runs
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i + n - 1, cache);
    if (skip == 0 || !ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn, cache)) {
        return 0;
    }

    // the group: the nodes above, the stores and their views of the gdn output, k, the gate and beta
    int     idxs[31];
    ggml_op ops_ext[31];
    int     outs[8];
    int     n_sub = 0;
    int     n_out = 0;
    for (int j = 0; j < n; ++j) {
        idxs[n_sub]      = i + j;
        ops_ext[n_sub++] = ops[j];
    }
    outs[n_out++] = i + n - 1;
    for (int j = i + n; j <= i + n - 1 + skip; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool is_store = t->op == GGML_OP_CPY;
        const bool is_view  = t->op == GGML_OP_VIEW && (t->view_src == gdn || t->view_src == nd[3] || t->view_src == nd[6] || t->view_src == nd[8]);
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub == 31 || n_out == 8) {
            return 0;
        }
        idxs[n_sub]      = j;
        ops_ext[n_sub++] = t->op;
        if (is_store) {
            outs[n_out++] = j;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, n_out)) {
        return 0;
    }

    for (const ggml_tensor * src : { q, k, alpha, dt, a, beta }) {
        if (ggml_cuda_tensors_overlap(gdn, src)) {
            return 0;
        }
    }

    ggml_cuda_gated_delta_net_prologue pro = {};
    pro.q        = q;
    pro.k        = k;
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1]/sizeof(float);
    pro.sb2      = beta->nb[2]/sizeof(float);
    pro.sb3      = beta->nb[3]/sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;

    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, gdn, cache, pro);
    return n - 1 + skip;
}

// gather the nodes of ggml_cuda_try_fuse_gdn_prologue in front of the gdn at gdn_idx, and keep what the kernel reads
// in their place until the gdn. no batch size checks here (see ggml_cuda_gather_ssm_conv_state)
static void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }

    const ggml_tensor * q    = gdn->src[0];
    const ggml_tensor * k    = gdn->src[1];
    const ggml_tensor * gate = gdn->src[3];
    const ggml_tensor * beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
        gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD || beta->op != GGML_OP_UNARY) {
        return;
    }
    const ggml_tensor * mul = gate->src[0];
    const ggml_tensor * add = mul->src[0]->src[0];

    std::vector<int> moved;
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ q->src[0], q, k->src[0], k, add, mul->src[0], mul, gate, beta }) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? gdn_idx - 128 : moved.back() + 1, gdn_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, gdn_idx, nullptr)) {
        for (ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
            params->add_alloc_dep(params->user_data, t, gdn);
        }
    }
}

// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (deepseek4, glm5-next)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    // the view of the base weights can be between the MUL and the ADD
    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    // the fused kernel does not write the MUL output, so it cannot be the base
    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    // if only HC_PRE uses the weights, it computes them
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_DSV4_HC_PRE && ggml_node_has_n_uses(cgraph, idxs[3], 1)) {
        ggml_tensor * pre   = cgraph->nodes[j];
        const bool    gated = ggml_get_op_params_i32(pre, 1) != 0;
        if (pre->src[1] == dst && pre->type == GGML_TYPE_F32 && !gated && (pre->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            !ggml_cuda_tensors_overlap(x, pre) && !ggml_cuda_tensors_overlap(scale_in, pre) && !ggml_cuda_tensors_overlap(base, pre)) {
            ggml_cuda_op_dsv4_hc_pre(*cuda_ctx, pre, dst);
            return j - i;
        }
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || ggml_cuda_tensors_overlap(scale_in, dst) ||
        ggml_cuda_tensors_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}

// NVIDIA Volta+ only and not cc 12.1, as device or device code (no decode gain there); the group kernel is a stub for the excluded device code and HIP/MUSA don't build it
static bool ggml_cuda_mul_mat_vec_q_group_supported(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc != GGML_CUDA_CC_GB10 && ggml_cuda_highest_compiled_arch(cc) != GGML_CUDA_CC_GB10 &&
        ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA;
}

// a MUL_MAT that an MMVQ group may take, by checks that do not depend on the batch size or GGML_TENSOR_FLAG_COMPUTE
static bool ggml_cuda_mul_mat_vec_q_group_candidate(const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 || node->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    for (int s = 2; s < GGML_MAX_SRC; ++s) {
        if (node->src[s]) {
            return false;
        }
    }
    const ggml_tensor * src0 = node->src[0];
    // a view gets its buffer at allocation, so take the buffer of the tensor it views
    const ggml_backend_buffer_t buf = (src0->view_src ? src0->view_src : src0)->buffer;
    return ggml_cuda_mul_mat_vec_q_group_supports_type(src0->type) && ggml_is_matrix(src0) && buf &&
        ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}

// whether an ADD or GLU in the next two nodes reads node i, a superset of the bias and gate/up fusions of ggml_cuda_try_fuse
static bool ggml_cuda_mul_mat_fused_with_next(const ggml_cgraph * cgraph, int i) {
    for (int k = i + 1; k < std::min(i + 3, cgraph->n_nodes); ++k) {
        const ggml_tensor * next = cgraph->nodes[k];
        if (next->op != GGML_OP_ADD && next->op != GGML_OP_GLU) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (next->src[s] == cgraph->nodes[i]) {
                return true;
            }
        }
    }
    return false;
}

// whether node j can run before nodes [first, j): it reads none of them and none of them may write memory that it reads
static bool ggml_cuda_can_move_before(const ggml_cgraph * cgraph, int first, int j) {
    const ggml_tensor * node = cgraph->nodes[j];
    for (int k = first; k < j; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        // these ops can write srcs that their result does not view (e.g. ggml_internal_cache_fill writes src[1], OPT_STEP_ADAMW writes m and v)
        if (t->op == GGML_OP_CUSTOM || t->op == GGML_OP_OPT_STEP_ADAMW) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = node->src[s];
            if (src && (t == src || (!ggml_op_is_empty(t->op) && t->view_src && t->view_src == (src->view_src ? src->view_src : src)))) {
                return false;
            }
        }
    }
    return true;
}

// whether node is a MUL_MAT on src1 that ggml_cuda_mul_mat runs with MMVQ, in the form the group takes (the caller checks that src1 is contiguous and 2D)
static bool ggml_cuda_mul_mat_vec_q_groupable(const ggml_tensor * node, const ggml_tensor * src1, const int cc) {
    if (node->src[1] != src1 || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(node) ||
            !ggml_cuda_mul_mat_vec_q_group_candidate(node)) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    // the shape checks matter for graphs not built by ggml_mul_mat (ggml-rpc); the row bound keeps a launch's summed row blocks and the kernel's int row indices within INT32_MAX
    if (!ggml_is_contiguous(node) || src0->nb[0] != ggml_type_size(src0->type) || src0->ne[0] != src1->ne[0] ||
            node->ne[0] != src0->ne[1] || node->ne[1] != src1->ne[1] || node->ne[0] > INT32_MAX / MMVQ_MAX_GROUP_SIZE) {
        return false;
    }
    // the order of ggml_cuda_mul_mat for a quantized weight: few-row MMQ, then MMVQ
    return ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !ggml_cuda_should_use_mmq_few(src0, src1, nullptr, node, cc);
}

// consecutive MUL_MATs on one src1 in the MMVQ path: src1 is quantized once, the MUL_MATs of each weight type run in one launch
static int ggml_cuda_try_fuse_mul_mat_vec_q_group(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;

    ggml_tensor * const * nodes = cgraph->nodes + i;
    const ggml_tensor *   src1  = nodes[0]->src[1];
    // no group with concurrent events: their nodes run on other streams
    if (!ggml_cuda_mul_mat_vec_q_group_supported(cc) || !cuda_ctx->stream_context().concurrent_events.empty() ||
            !ggml_is_contiguous(src1) || src1->ne[1] > MMVQ_MAX_GROUP_BATCH_SIZE || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return 0;
    }

    int n = 0;
    while (n < MMVQ_MAX_GROUP_SIZE && i + n < cgraph->n_nodes && ggml_cuda_mul_mat_vec_q_groupable(nodes[n], src1, cc)) {
        ++n;
    }
    // the last members stay out when a bias or gate/up + GLU fusion after the group reads them
    while (n > 0 && ggml_cuda_mul_mat_fused_with_next(cgraph, i + n - 1)) {
        --n;
    }
    if (n < 2) {
        return 0;
    }

    int out_nodes[MMVQ_MAX_GROUP_SIZE];
    for (int k = 0; k < n; ++k) {
        out_nodes[k] = i + k;
    }
    // src0 can share memory with a member's output on an RPC server (no buffer is marked COMPUTE there); src1 is read only as q8_1 rows
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, out_nodes, n, src1, /*check_inputs =*/ true)) {
        return 0;
    }

    ggml_cuda_mul_mat_vec_q_group(*cuda_ctx, nodes, n);
    return n - 1;
}

// try and fuse nodes and return the number of nodes to skip
#if defined(GGML_USE_HIP)
// Match build_dflash2_conv in src/models/dflash2.cpp, from REPEAT to the last ADD (MUL for one tap).
static int ggml_cuda_try_dflash_conv(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    static const bool enabled = [] {
        const char * value = getenv("GGML_HIP_DFLASH_CONV");
        return !value || std::atoi(value) != 0;
    }();
    constexpr int n_head = 4, n_tap0 = 2, n_tapn = 6, max_taps = 3;
    if (!enabled || ctx.curr_stream_no != 0 || graph->nodes[i]->op != GGML_OP_REPEAT) { return 0; }
    static const ggml_op head[n_head] = {GGML_OP_REPEAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_ADD};
    static const ggml_op tap0[n_tap0] = {GGML_OP_VIEW, GGML_OP_MUL};
    static const ggml_op tapn[n_tapn] = {GGML_OP_VIEW, GGML_OP_PAD, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_MUL, GGML_OP_ADD};
    int count = 0;
    auto at = [&](int j) { return graph->nodes[i + j]; };
    auto push = [&](const ggml_op * seq, int n) {
        if (i + count + n > graph->n_nodes) { return false; }
        for (int j = 0; j < n; ++j) {
            if (at(count + j)->op != seq[j]) { return false; }
        }
        count += n;
        return true;
    };
    if (!push(head, n_head) || !push(tap0, n_tap0)) { return 0; }

    // The group index is contiguous. Tap and token strides come from the side view.
    const ggml_tensor * rep  = at(0);
    const ggml_tensor * side = rep->src[0];
    const ggml_tensor * base = at(2);
    const ggml_tensor * wall = at(3);
    const int64_t group = rep->ne[0], n_groups = rep->ne[1], kernel = rep->ne[2], n_tokens = rep->ne[3];
    const int64_t hidden = group*n_groups;
    if (side->op != GGML_OP_VIEW || side->nb[1] != sizeof(float) || side->ne[0] != 1 || side->ne[1] != n_groups ||
            side->ne[2] != kernel || side->ne[3] != n_tokens || side->nb[2] % sizeof(float) || side->nb[3] % sizeof(float) ||
            base->src[0] != at(1) || !ggml_is_contiguous(base) || base->ne[0] != group || base->ne[1] != n_groups ||
            base->ne[2] != kernel || base->ne[3] != 1 || wall->src[0] != rep || wall->src[1] != base ||
            !ggml_is_contiguous(wall) || !ggml_are_same_shape(wall, rep)) { return 0; }

    auto weight_ok = [&](int j, int tap) {
        const ggml_tensor * v = at(j);
        return v->src[0] == wall && v->view_offs == (size_t) tap*wall->nb[2] && ggml_is_matrix(v) &&
            v->ne[0] == hidden && v->ne[1] == n_tokens && v->nb[0] == sizeof(float) && v->nb[1] == wall->nb[3] &&
            at(j + 1)->src[1] == v;
    };
    const ggml_tensor * x = at(5)->src[0];
    if (!weight_ok(4, 0) || !ggml_is_contiguous(x) || x->ne[0] != hidden || x->ne[1] != n_tokens || ggml_nrows(x) != n_tokens) { return 0; }

    // tap > 0: x viewed as [hidden, block - tap, n_blocks], padded with tap zeros at the block start, times the weights
    int n_taps = 1, block = (int) n_tokens;
    const ggml_tensor * out = at(5);
    while (n_taps < kernel && n_taps < max_taps && push(tapn, n_tapn)) {
        const int j = count - n_tapn;
        const ggml_tensor * prev = at(j), * pad = at(j + 1), * rp = at(j + 2), * mul = at(j + 4), * add = at(j + 5);
        const int64_t pblock = pad->ne[1];
        bool ok = prev->data == x->data && prev->ne[0] == hidden && prev->ne[1] == pblock - n_taps &&
            prev->nb[1] == x->nb[1] && prev->nb[2] == pblock*x->nb[1] && pad->src[0] == prev && pad->ne[0] == hidden &&
            pblock*pad->ne[2] == n_tokens && pad->ne[3] == 1 && (n_taps == 1 || pblock == block) && rp->src[0] == pad &&
            mul->src[0] == rp && weight_ok(j + 3, n_taps) && add->src[0] == out && add->src[1] == mul;
        for (int p = 0; p < 9 && ok; ++p) {
            ok = ggml_get_op_params_i32(pad, p) == (p == 2 ? n_taps : 0);
        }
        if (!ok) {
            count -= n_tapn;
            break;
        }
        block = (int) pblock;
        out = add;
        ++n_taps;
    }

    auto local = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->buffer && t->buffer->buft == ggml_backend_cuda_buffer_type(ctx.device);
    };
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(a->data), q = reinterpret_cast<uintptr_t>(b->data);
        return p < q + ggml_nbytes(b) && q < p + ggml_nbytes(a);
    };
    const int out_idx = i + count - 1;
    if (at(count - 1) != out || !local(out) || !local(x) || !local(side) || !local(base) || !ggml_is_contiguous(out) ||
            out->ne[0] != hidden || out->ne[1] != n_tokens || ggml_nrows(out) != n_tokens ||
            overlaps(out, x) || overlaps(out, side) || overlaps(out, base)) { return 0; }
    // like ggml_can_fuse_subgraph, except that the views of x (outside the chain, not a weight) are allowed: they only read
    for (int j = 0; j < count; ++j) {
        const ggml_tensor * t = at(j);
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE)) { return 0; }
        if (i + j == out_idx) { continue; }
        int uses = 0;
        for (int k = j + 1; k < count; ++k) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) { uses += at(k)->src[s] == t; }
        }
        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || uses != ggml_node_get_use_count(graph, i + j)) { return 0; }
    }

    ggml_cuda_dflash_conv(ctx, (const float *) x->data, (const float *) side->data, side->nb[2]/sizeof(float),
        side->nb[3]/sizeof(float), (const float *) base->data, (float *) out->data, (int) hidden, (int) group,
        (int) n_tokens, block, n_taps);
    return count - 1;
}
#endif

int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    if (ggml_cuda_fusion_disabled()) {
        return 0;
    }
    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }

    ggml_tensor * node = cgraph->nodes[i];
#if defined(GGML_USE_HIP)
    if (node->op == GGML_OP_TOP_K_MASK &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_TOP_K_MASK, GGML_OP_RESHAPE, GGML_OP_FLASH_ATTN_EXT }, { i + 2 }) &&
            cgraph->nodes[i + 2]->src[3] == cgraph->nodes[i + 1] && cgraph->nodes[i + 1]->src[0] == node &&
            ggml_cuda_try_fattn_qsa(*cuda_ctx, cgraph->nodes[i + 2], node)) {
        return 2;
    }
    if (node->op == GGML_OP_MUL_MAT && ggml_cuda_try_q6_k_rows(*cuda_ctx, cgraph, i)) {
        return 2;
    }
    if (node->op == GGML_OP_MUL_MAT && node->ne[0] == 260 && node->ne[1] == 4 && i+6 < cgraph->n_nodes &&
            cgraph->nodes[i+1]->op == GGML_OP_SCALE) {
        const int fused = ggml_cuda_try_hc_silu(*cuda_ctx, cgraph, i+1, true);
        if (fused) {
            return fused;
        }
    }
    if (node->op == GGML_OP_MUL_MAT && ggml_cuda_try_hc_up(*cuda_ctx, cgraph, i)) {
        return 2;
    }
    if (node->op == GGML_OP_SCALE) {
        const int skip = ggml_cuda_try_hc_silu(*cuda_ctx, cgraph, i);
        if (skip) {
            return skip;
        }
    }
    if (node->op == GGML_OP_MUL_MAT && node->ne[0] == 2048 && node->ne[1] == 4 && i+3 < cgraph->n_nodes &&
            cgraph->nodes[i+1]->op == GGML_OP_UNARY && ggml_cuda_try_shared_expert_add(*cuda_ctx, cgraph, i+1, true)) {
        return 3;
    }
    if (node->op == GGML_OP_UNARY && ggml_cuda_try_shared_expert_add(*cuda_ctx, cgraph, i)) {
        return 2;
    }
    const int dflash_conv_skip = ggml_cuda_try_dflash_conv(*cuda_ctx, cgraph, i);
    if (dflash_conv_skip) { return dflash_conv_skip; }
    const int prefill_gate_up_skip = ggml_cuda_try_prefill_gate_up(*cuda_ctx, cgraph, i);
    if (prefill_gate_up_skip) { return prefill_gate_up_skip; }
    const int prefill_silu_skip=ggml_cuda_try_prefill_silu_quant(*cuda_ctx,cgraph,i);
    if(prefill_silu_skip) { return prefill_silu_skip; }
    const int swiglu_q8_skip = ggml_cuda_try_swiglu_q8(*cuda_ctx, cgraph, i);
    if (swiglu_q8_skip) { return swiglu_q8_skip; }
    const int cont_q8_skip = ggml_cuda_try_cont_unary_mul_q8(*cuda_ctx, cgraph, i);
    if (cont_q8_skip) { return cont_q8_skip; }
    const int prefill_conv_skip=ggml_cuda_try_conv_prefill(*cuda_ctx,cgraph,i);
    if(prefill_conv_skip) { return prefill_conv_skip; }
    const int q8_pair_skip=ggml_cuda_try_q8_pair(*cuda_ctx,cgraph,i);
    if(q8_pair_skip) { return q8_pair_skip; }
    const int down_reduce_skip = ggml_cuda_try_moe_down_reduce(*cuda_ctx,cgraph,i);
    if (down_reduce_skip) { return down_reduce_skip; }
    const int router_pair_skip=ggml_cuda_try_router_pair(*cuda_ctx,cgraph,i);
    if(router_pair_skip) { return router_pair_skip; }
    const int conv_prepare_skip=ggml_cuda_try_conv_prepare(*cuda_ctx,cgraph,i);
    if(conv_prepare_skip) { return conv_prepare_skip; }
    if (node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_replay_rows(*cuda_ctx, cgraph, i)) {
            return n;
        }
    }
    if (ggml_cuda_try_indexer_gather(*cuda_ctx, cgraph, i)) { return 3; }
    const int state_gather_skip = ggml_cuda_try_gdn_gather(*cuda_ctx, cgraph, i);
    if (state_gather_skip) { return state_gather_skip; }
    const int prefill_norm_gate_skip = ggml_cuda_try_prefill_norm_gate(*cuda_ctx, cgraph, i);
    if (prefill_norm_gate_skip) { return prefill_norm_gate_skip; }
    const int norm_gate_skip = ggml_cuda_try_norm_gate(*cuda_ctx, cgraph, i);
    if (norm_gate_skip) { return norm_gate_skip; }
    const int residual_rms_skip = ggml_cuda_try_residual_rms(*cuda_ctx, cgraph, i);
    if (residual_rms_skip) { return residual_rms_skip; }
    const int rms_pair_skip = ggml_cuda_try_rms_pair(*cuda_ctx, cgraph, i);
    if (rms_pair_skip) { return rms_pair_skip; }
    const int rms_scale_skip = ggml_cuda_try_rms_scale(*cuda_ctx, cgraph, i);
    if (rms_scale_skip) { return rms_scale_skip; }
    const int gdn_gates_skip = ggml_cuda_try_gdn_gates(*cuda_ctx, cgraph, i);
    if (gdn_gates_skip) { return gdn_gates_skip; }
#endif

    if (node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_CONCAT || ggml_cuda_is_cast(node)) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        if (int n = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
#if defined(GGML_USE_HIP)
            // decode: the following gated residual RMS computes the weighted sum itself (GGML_HIP_MOE_RESIDUAL=0 off)
            static const bool moe_residual = [] {
                const char * value = std::getenv("GGML_HIP_MOE_RESIDUAL");
                return !value || std::atoi(value) != 0;
            }();
            if (moe_residual && match.dst->ne[1] <= 4 &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                const int skip = ggml_cuda_try_residual_rms(*cuda_ctx, cgraph, i + match.node_count, &match);
                if (skip) {
                    return match.node_count + skip;
                }
            }
#endif
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

#if defined(GGML_USE_HIP)
    static const bool batch_conv_copies = [] {
        const char * value = std::getenv("GGML_HIP_CONV_COPY_BATCH");
        return !value || std::atoi(value) != 0;
    }();
    if (batch_conv_copies && node->op == GGML_OP_CPY && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        const int skip = ggml_cuda_try_concat_copy_batch(*cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }
#endif

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            // one block reads all logits before it writes, so logits may alias the out nodes
            const ggml_tensor * logits_may_alias = ggml_nrows(node) <= TOPK_MOE_ROWS_PER_BLOCK ? logits : nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // RoPE + cast
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_CPY }, {})) {
        ggml_cuda_op_rope_fused(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i + 1]);
        return 1;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    // the fused kernels read an F32 bias, a BF16 MUL_MAT result may be added to a tensor of another type
    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        const ggml_tensor * bias = nullptr;
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                bias = bias_node->src[1];
            } else if (bias_node->src[1] == mul_node) {
                bias = bias_node->src[0];
            }
        } else {
            GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
            GGML_ASSERT(bias_node->src[0] == mul_node);
            bias = bias_node->src[1];
        }
        return bias && bias->type == GGML_TYPE_F32 ? bias : nullptr;
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up) ||
                ggml_cuda_can_fuse_mixed_mmvq(src0, gate->src[0], src1, glu) ||
                ggml_cuda_can_fuse_shared_q8(src0, gate->src[0], src1, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(bias_node->src[0], bias_node->src[1]) ||
                !ggml_cuda_bias_has_dst_strides(bias_tensor, bias_node))) {
            continue;
        }

        // the fused kernels read an F32 bias; MMVQ and MMVF also read a BF16 bias (e.g. the residual) of a BF16 result
        // the kernels read the bias from memory, so the bias cannot be the matmul result
        const bool bias_bf16 = bias_tensor->type == GGML_TYPE_BF16 && bias_op == GGML_OP_ADD &&
            mm_node->type == GGML_TYPE_BF16 && bias_node->type == GGML_TYPE_BF16;
        if ((bias_tensor->type != GGML_TYPE_F32 && !bias_bf16) || bias_tensor == mm_node) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        // MMVF reads all of src1 while it writes the result
        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node) && !ggml_cuda_tensors_overlap(bias_node, src1)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (node->op == GGML_OP_MUL_MAT) {
        if (int n = ggml_cuda_try_fuse_mul_mat_vec_q_group(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CPY }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
#if defined(GGML_USE_HIP)
        if (ggml_cuda_try_unary_mul_q8(*cuda_ctx, cgraph, i)) {
            return 1;
        }
#endif
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
#if defined(GGML_USE_HIP)
        ggml_tensor * post = cgraph->nodes[i + 2];
        if (ggml_cuda_hc_rms_enabled(*cuda_ctx) &&
                !post->src[3] && post->type == GGML_TYPE_F32 && post->src[0]->type == GGML_TYPE_F32 &&
                post->src[1]->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
                post->ne[0] == 2048 && post->ne[1] == 4 &&
                post->ne[3] == 1 && post->ne[2] <= INT_MAX/4 && ggml_is_contiguous(post) &&
                ggml_is_contiguous(post->src[0]) && ggml_is_contiguous(post->src[1]) &&
                node->src[0]->nb[0] == sizeof(float) && node->src[0]->nb[1] % sizeof(float) == 0 &&
                ggml_cuda_can_fuse(cgraph, i + 3, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
            const ggml_tensor * rms = cgraph->nodes[i + 3];
            ggml_tensor * mul = cgraph->nodes[i + 4];
            const ggml_tensor * w = mul->src[1];
            // The allocator can reuse the old residual for the norm. Each lane loads both of its
            // values before the reduction barrier, so an exact in-place update is safe.
            const int outputs[] = {i + 2, i + 4};
            if (rms->src[0] == post && mul->src[0] == rms && w->ne[0] == 2048 && w->ne[1] == 4 &&
                    w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w) && ggml_is_contiguous(mul) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, outputs, 2,
                        mul->data == post->src[1]->data ? post->src[1] : nullptr, true)) {
                return ggml_cuda_hc_post_rms(*cuda_ctx, cgraph, i);
            }
        }
#endif
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    const bool disable_fusion = ggml_cuda_fusion_disabled();

    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    if (!disable_fusion) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_set_device(cuda_ctx->device);
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_cuda_gather_ssm_conv_state(cgraph, i, params);
            ggml_cuda_gather_gdn_prologue(cgraph, i, params);
#if defined(GGML_USE_HIP)
            // hc_post_rms_rdna4 reads both the per-token projection and the pre-sigmoid
            // gate from multiple workgroups. Keep them live until the normalization output.
            auto * post = cgraph->nodes[i];
            if (post->op == GGML_OP_DSV4_HC_POST && i+2 < cgraph->n_nodes && !post->src[3] &&
                    post->ne[0] == 2048 && post->ne[1] == 4 && post->type == GGML_TYPE_F32 &&
                    post->src[2]->op == GGML_OP_SCALE && post->src[2]->src[0]->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(post->src[2]->src[0]) == GGML_UNARY_OP_SIGMOID &&
                    cgraph->nodes[i+1]->op == GGML_OP_RMS_NORM && cgraph->nodes[i+1]->src[0] == post &&
                    cgraph->nodes[i+2]->op == GGML_OP_MUL && cgraph->nodes[i+2]->src[0] == cgraph->nodes[i+1] &&
                    ggml_cuda_hc_rms_enabled(*cuda_ctx)) {
                params->add_alloc_dep(params->user_data, post->src[0], cgraph->nodes[i+2]);
                // A partially overlapping norm would clobber another block's residual.
                params->add_alloc_dep(params->user_data, post->src[1], cgraph->nodes[i+2]);
                params->add_alloc_dep(params->user_data, post->src[2]->src[0]->src[0], cgraph->nodes[i+2]);
            }
#endif
        }
        for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
                if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                    continue;
                }
                // Group both outputs before allocation so the shared result cannot alias intervening nodes.
                std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
                ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
                params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
                params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
                i += 5;
                break;
            }
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
            if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
                ggml_tensor * glu  = cgraph->nodes[i + 2];
                ggml_tensor * gate = glu->src[0];
                ggml_tensor * up   = glu->src[1];
                const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
                if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                    // The kernel only writes the GLU output. It can reuse either intermediate.
                    for (const ggml_tensor * mm : { gate, up }) {
                        for (int j = 0; j < GGML_MAX_SRC; ++j) {
                            if (mm->src[j]) {
                                params->add_alloc_dep(params->user_data, mm->src[j], glu);
                            }
                        }
                    }
                    i += 2;
                    continue;
                }
            }

            // Keep the inputs of the fused depth mix alive until its output so that they cannot alias it.
            ggml_cuda_depth_mix_match depth_mix;
            if (const int n = ggml_cuda_match_depth_mix(cgraph, i, depth_mix)) {
                for (const ggml_tensor * t : { depth_mix.stack, depth_mix.cur, depth_mix.query }) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), depth_mix.dst);
                }
                i += n - 1;
                continue;
            }

            ggml_cuda_moe_weighted_reduction_match match;
            if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(
                        params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
                }
                i += match.node_count - 1;
            }

#if defined(GGML_USE_HIP)
            {
                static const bool gates_deps = [] {
                    const char * value = std::getenv("GGML_HIP_GDN_GATES_ALLOC_DEPS");
                    return !value || std::atoi(value) != 0;
                }();
                const ggml_tensor * x = nullptr, * gate_out = nullptr, * beta_out = nullptr;
                if (gates_deps && cgraph->nodes[i]->op == GGML_OP_MUL_MAT && cgraph->nodes[i]->ne[1] <= 8 &&
                        ggml_cuda_gdn_gates_nodes(cgraph, i, x, gate_out, beta_out)) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), const_cast<ggml_tensor *>(gate_out));
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), const_cast<ggml_tensor *>(beta_out));
                }
            }
#endif
            // GGML_HIP_TOPK_MOE_ALLOC_DEPS=0 restores the pre-#28432 graphs: the fused router reorders f32 reductions,
            // which can flip near-tie expert choices (MoE KLD ~0.023 vs unfused, same precision)
            static const bool topk_moe_alloc_deps = getenv("GGML_HIP_TOPK_MOE_ALLOC_DEPS") == nullptr || std::atoi(getenv("GGML_HIP_TOPK_MOE_ALLOC_DEPS"));
            if (topk_moe_alloc_deps && (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                    cgraph->nodes[i]->op == GGML_OP_ARGSORT)) {
                ggml_cuda_topk_moe_args args;
                const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
                std::vector<ggml_op>    ops;
                ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

                const ggml_tensor * node = cgraph->nodes[i];

                if (can_fuse) {
                    const ggml_tensor * logits  = node->src[0];
                    ggml_tensor *       weights = nullptr;
                    ggml_tensor *       ids     = nullptr;

                    if (!args.delayed_softmax) {
                        int out_nodes[2];  // nodes which can't be elided

                        if (args.sigmoid) {
                            ops.insert(ops.end(), { GGML_OP_UNARY });
                        } else if (args.sqrt_softplus) {
                            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                        } else {
                            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                        }
                        const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                        if (args.prob_bias) {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                    GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 4;
                        } else {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 3;
                        }
                        ids = cgraph->nodes[out_nodes[0]];

                        if (args.norm) {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                    args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                    GGML_OP_RESHAPE });
                        }
                        if (args.scale) {
                            ops.insert(ops.end(), { GGML_OP_SCALE });
                        }

                        weights      = cgraph->nodes[i + ops.size() - 1];
                        out_nodes[1] = i + ops.size() - 1;

                        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                            add_alloc_deps(i, i + ops.size());
                            i += ops.size() - 1;
                        }
                    }
                }
            }
        }
    }

}

// [TAG_CONVERT_SCRATCH]
// the producer of src1: src1 itself or the source of a view/reshape of all of it
static const ggml_tensor * ggml_cuda_convert_producer(const ggml_tensor * src1) {
    if ((src1->op == GGML_OP_VIEW || src1->op == GGML_OP_RESHAPE) && src1->view_src != nullptr && src1->view_offs == 0) {
        return src1->view_src;
    }
    return src1;
}

const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_type type) {
    if (ctx.curr_stream_no != 0 || !ggml_is_contiguous(src1)) {
        return nullptr;
    }

    const ggml_tensor * producer = ggml_cuda_convert_producer(src1);
    const ggml_tensor * scratch  = ggml_cuda_convert_scratch(producer);
    if (scratch == nullptr || producer->type != src1->type || producer->data != src1->data ||
            ggml_nelements(producer) != ggml_nelements(src1) || producer->ne[0] != src1->ne[0]) {
        return nullptr;
    }

    // written in the current graph_compute call, for all rows of src1
    if (ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS) != ggml_nrows(src1) ||
            ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE) != type) {
        return nullptr;
    }

    return scratch->data;
}

// A fused kernel at node j can write the dst of later nodes (bias, GLU, shared expert) while it reads src1.
// Keep the scratch alive over the nodes that depend on j, so those dsts do not overlap it.
static int ggml_cuda_convert_chain_end(const ggml_cgraph * cgraph, int j) {
    constexpr int horizon = 8;

    const ggml_tensor * chain[horizon + 1] = { cgraph->nodes[j] };
    int n_chain = 1;
    int end     = j;

    for (int k = j + 1; k < cgraph->n_nodes && k <= j + horizon; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        bool depends = false;
        for (int s = 0; s < GGML_MAX_SRC && !depends; ++s) {
            for (int c = 0; c < n_chain && !depends; ++c) {
                depends = node->src[s] != nullptr && (node->src[s] == chain[c] || node->src[s]->view_src == chain[c]);
            }
        }
        if (depends) {
            chain[n_chain++] = node;
            end = k;
        }
    }

    return end;
}

void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_CONVERT_SCRATCH");
        return env == nullptr || atoi(env) != 0;
    }();

    // producers: the MUL of a fused RMS_NORM -> MUL, it writes q8_1 rows for MMVQ
    struct producer_info {
        int norm; // the RMS_NORM, the MUL is norm + 1
        int last; // the last node that may read the converted rows, -1 if none
    };
    std::unordered_map<const ggml_tensor *, producer_info> producers;

    for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        ggml_tensor * mul  = cgraph->nodes[i + 1];
        if (node->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || (mul->src[0] != node && mul->src[1] != node)) {
            continue;
        }
        // a link left from an earlier split of the same graph
        mul->extra = nullptr;

        // only checks that do not depend on the batch size, the norm kernel checks the rest
        const int64_t ne0 = mul->ne[0];
        if (!enabled || (mul->type != GGML_TYPE_F32 && mul->type != GGML_TYPE_BF16) || ne0 % QK8_1 != 0 || ne0 > 4*4096) {
            continue;
        }
        producers[mul] = { i, -1 };
    }

    if (producers.empty()) {
        return;
    }

    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src1 = node->src[1];
        if (!ggml_is_quantized(src0->type) || !ggml_is_contiguous(src1)) {
            continue;
        }
        auto it = producers.find(ggml_cuda_convert_producer(src1));
        if (it != producers.end() && j > it->second.norm + 1 && it->first->ne[0] == src1->ne[0]) {
            it->second.last = std::max(it->second.last, ggml_cuda_convert_chain_end(cgraph, j));
        }
    }

    for (auto & [producer, info] : producers) {
        if (info.last < 0) {
            continue;
        }
        // sized for the largest MMVQ batch, so the size does not depend on the batch size
        const int64_t ne0_padded = GGML_PAD(producer->ne[0], MATRIX_ROW_PADDING);
        const size_t  nbytes     = (size_t) MMVQ_MAX_BATCH_SIZE * ne0_padded/QK8_1 * sizeof(block_q8_1);
        ggml_tensor * scratch = params->add_scratch(params->user_data, nbytes, cgraph->nodes[info.norm], cgraph->nodes[info.last]);
        const_cast<ggml_tensor *>(producer)->extra = scratch;
        scratch->extra = const_cast<ggml_tensor *>(producer);
    }
}

// the reorder looks for group members in the MMVQ_GROUP_LOOKAHEAD - 1 nodes after the head (like NUM_TO_CHECK in the Vulkan reorder); the farthest member seen so far is 65 nodes away
static constexpr int MMVQ_GROUP_LOOKAHEAD = 80;

bool ggml_cuda_fusion_reorder_mul_mat_vec_q(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    if (!ggml_cuda_mul_mat_vec_q_group_supported(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        return false;
    }

    bool grouped = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!ggml_cuda_mul_mat_vec_q_group_candidate(node) || ggml_cuda_mul_mat_fused_with_next(cgraph, i)) {
            continue;
        }
        int n = 1;
        for (int j = i + 1; j < std::min(i + MMVQ_GROUP_LOOKAHEAD, cgraph->n_nodes) && n < MMVQ_MAX_GROUP_SIZE; ++j) {
            const ggml_tensor * cand = cgraph->nodes[j];
            // stop at a SOFT_MAX or MUL_MAT_ID, as moved outputs would stay allocated across their large intermediates
            if (cand->op == GGML_OP_SOFT_MAX || cand->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cand->src[1] != node->src[1] || !ggml_cuda_mul_mat_vec_q_group_candidate(cand) ||
                    ggml_cuda_mul_mat_fused_with_next(cgraph, j) || !ggml_cuda_can_move_before(cgraph, i + n, j)) {
                continue;
            }
            std::rotate(cgraph->nodes + i + n, cgraph->nodes + j, cgraph->nodes + j + 1);
            ++n;
        }
        grouped = grouped || n > 1;
        i += n - 1;
    }

    return grouped;
}
