#pragma once

#include "common-context.cuh"

// RDNA4 FlashAttention for prefill with head size 256 (Qwen3.x): DV split between wave pairs, f32 accumulators.
bool ggml_cuda_flash_attn_ext_rdna4_supported(int device, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_rdna4(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool packed = false);
// whether that kernel reads q8_0 K/V directly for dst (no f16 copy of K/V in the extra space of dst)
bool ggml_cuda_flash_attn_ext_rdna4_reads_q8(int device, const ggml_tensor * dst);

// RDNA4 FlashAttention for decode/MTP verification with head size 256 and q8_0 K/V: WMMA, KV cache split over blocks.
bool ggml_cuda_flash_attn_ext_rdna4_dec_supported(int device, const ggml_tensor * dst, bool suffix_only = false);
void ggml_cuda_flash_attn_ext_rdna4_dec(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool packed = false);

// QSA top-k selection and attention with an internal bit mask.
bool ggml_cuda_try_fattn_qsa(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * sel);
bool ggml_cuda_fattn_qsa_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * sel, bool decode);
