#include "common-context.cuh"
#include "mm.cuh"

#define MMVF_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVF kernels.

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

bool ggml_cuda_should_use_mmvf(const ggml_tensor * src0, ggml_type type_src1, ggml_type type_dst, int cc, int warp_size, int64_t ne11,
    bool mul_mat_id, int64_t nchannels_y = 1);



#if defined(GGML_USE_HIP)
void ggml_cuda_gdn_gates_f32(ggml_backend_cuda_context & ctx,
        const ggml_tensor * alpha, const ggml_tensor * beta, const ggml_tensor * input,
        const ggml_tensor * bias, const ggml_tensor * scale, float * output, float * beta_output);
#endif

#if defined(GGML_USE_HIP)
void ggml_cuda_router_pair(ggml_backend_cuda_context &ctx,ggml_tensor *router,ggml_tensor *gate);
#endif
