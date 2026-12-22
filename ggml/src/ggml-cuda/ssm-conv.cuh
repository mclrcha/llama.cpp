#include "common-context.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

#if defined(GGML_USE_HIP)
// Conv state windows written by the fused convolution: window `keep[i]` (tokens consumed) goes to dst[i].
struct ggml_cuda_conv_states { float * dst[8]; int keep[8]; int n; };

void ggml_cuda_op_conv_prepare(ggml_backend_cuda_context & ctx,const ggml_tensor * concat,
        const ggml_tensor * weight,const ggml_tensor * state,ggml_tensor * output,const ggml_tensor * gathered,
        const ggml_tensor *norm,ggml_tensor *q,ggml_tensor *k,const ggml_cuda_conv_states * states=nullptr,bool staged=false);
#endif

#if defined(GGML_USE_HIP)
// states: rollback windows written instead of `state` (null: only the final window, to `state`)
void ggml_cuda_conv_prefill(ggml_backend_cuda_context & ctx,const ggml_tensor * cat,
    const ggml_tensor * weight,const ggml_tensor * state,ggml_tensor * output,bool scratch,
    const ggml_cuda_conv_states * states=nullptr);
#endif

#if defined(GGML_USE_HIP)
// DFlash2 local convolution fused by ggml_cuda_try_dflash_conv. Strides of coeff in floats.
void ggml_cuda_dflash_conv(ggml_backend_cuda_context & ctx, const float * x, const float * coeff, int64_t s_tap,
        int64_t s_tok, const float * base, float * dst, int hidden, int group, int n_tokens, int block, int n_taps);
#endif

// ssm_conv + silu on [window | x] without the concat: the d_conv - 1 window columns are read from the recurrent
// state, x in place, and the last n_dst columns of [window | x] are stored back. strides in elements
// T: the type of x and the result, the window is read rounded to T
template <typename T>
struct ggml_cuda_ssm_conv_state {
    const float *   state;    // element (channel, column, seq) is at channel*state_sc + column*state_sj + seq*state_ss
    int64_t         state_sc;
    int64_t         state_sj;
    int64_t         state_ss;
    const int32_t * cols;     // [d_conv - 1] window columns per seq, null: the first d_conv - 1 columns
    int64_t         cols_ss;
    const T *       x;        // [channels, n_t] per seq
    int64_t         x_st;
    int64_t         x_ss;
    float *         store;    // as state
    int64_t         store_sc;
    int64_t         store_sj;
    int64_t         store_ss;
    int64_t         n_dst;
};

template <typename T>
void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state<T> & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst);
