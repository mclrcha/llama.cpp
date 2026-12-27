#include "common-context.cuh"
#include "mm.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.
#define MMVQ_MAX_GROUP_SIZE 8 // Max. MUL_MATs per MMVQ group, it sizes the kernel argument arrays that each block searches for its matrix.
#define MMVQ_MAX_GROUP_BATCH_SIZE 4 // Max. src1 columns of an MMVQ group (decode and spec-decode verify), wider batches run each MUL_MAT alone.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// n MUL_MATs on the same 2D F32 src1, each in the MMVQ path: src1 is quantized at most once and the MUL_MATs of each weight type run in one launch.
void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);

// whether ggml_cuda_mul_mat_vec_q_group has a kernel for this weight type
bool ggml_cuda_mul_mat_vec_q_group_supports_type(ggml_type type);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

bool ggml_cuda_can_fuse_mixed_mmvq(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * src, const ggml_tensor * dst);

bool ggml_cuda_can_fuse_shared_q8(const ggml_tensor * up, const ggml_tensor * gate,
                                const ggml_tensor * src, const ggml_tensor * dst);

#if defined(GGML_USE_HIP)
void ggml_cuda_gdn_gates_q8(ggml_backend_cuda_context & ctx,
        const ggml_tensor * alpha, const ggml_tensor * beta, const ggml_tensor * input,
        const ggml_tensor * bias, const ggml_tensor * scale, float * output, float * beta_output);
#endif

#if defined(GGML_USE_HIP)
void ggml_cuda_moe_down_reduce(ggml_backend_cuda_context & ctx, const ggml_tensor * down,
                              const ggml_tensor * routing, ggml_tensor * output);
#endif

#if defined(GGML_USE_HIP)
void ggml_cuda_mmvq_q6_k_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
                              const ggml_tensor * ids, ggml_tensor * dst);

void ggml_cuda_mmvq_shared_add(ggml_backend_cuda_context & ctx, const ggml_tensor * shared,
                               const ggml_tensor * gate, const ggml_tensor * routed, ggml_tensor * dst);

void ggml_cuda_hc_up_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre,
                        const ggml_tensor * scale);

void ggml_cuda_q8_pair(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b);
#endif
