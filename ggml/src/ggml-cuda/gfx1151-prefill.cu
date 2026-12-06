// SPDX-License-Identifier: MIT
// Adapted from the Gufo Qwen3.8 Flash-Next routed F16 GEMM, revision 18376314694e.
// Copyright (c) 2026 gufo contributors. Distributed under the MIT license.
#include "common.cuh"
#include <cstdlib>
#include <cstring>
#include "convert.cuh"
#include "gfx1151-prefill.cuh"
#include "mmid.cuh"
#if defined(GGML_USE_HIP) && (!defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1151__))
namespace {
enum class WeightType { kQ4_K, kQ5_1, kQ8_0 };
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f  = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

constexpr std::uint32_t kHalfMagic = 0x64646464U;  // 1024.0 high bytes

template <WeightType kType> __device__ __forceinline__ std::size_t RoutedF16RowBytes(std::size_t k) {
    return kType == WeightType::kQ4_K ? (k / 256) * sizeof(block_q4_K) :
           kType == WeightType::kQ5_1 ? (k / 32) * sizeof(block_q5_1) :
                                        (k / 32) * sizeof(block_q8_0);
}

/// Bit `s` of each of the four bytes of `w`, packed into bits 0-3.
__device__ __forceinline__ std::uint32_t GatherBit(std::uint32_t w, int s) {
    // 0x01020408 moves byte b's bit to bit 24 + b.
    return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U;
}

/// Four packed 5-bit codes: `nib` holds the 4-bit parts one per byte, `bits`
/// bits j..j+3 of the Q5_1 high-bit word, spread to bit 4 of each byte.
__device__ __forceinline__ std::uint32_t SpreadHighBits(std::uint32_t bits) {
    // 0x00204081 = 1 + 2^7 + 2^14 + 2^21: bit b of `bits` lands at 8b, every
    // cross term falls off the 0x01010101 mask.
    return (__umul24(bits, 0x00204081U) & 0x01010101U) << 4U;
}

/// Lane i receives lane i ^ 16's value (XorLane(v, 16)) without tying the
/// result to v: every lane is active, so the instruction's old operand is
/// never read and needs no copy of v.
__device__ __forceinline__ std::uint32_t SwapHalves(std::uint32_t v) {
    std::uint32_t old;
    asm("" : "=v"(old));
    return static_cast<std::uint32_t>(
        __builtin_amdgcn_permlanex16(static_cast<int>(old), static_cast<int>(v), 0x76543210, 0xfedcba98, false, false));
}

/// Four halves from four code bytes: 1024 + q as F16, minus `magic` (1024,
/// or 1152 for a signed byte carried as q + 128), then the affine.
__device__ __forceinline__ void CodesToHalves(std::uint32_t codes,
                                              __half2       magic,
                                              __half2       scale2,
                                              __half2       bias2,
                                              __half2 &     lo,
                                              __half2 &     hi) {
    const std::uint32_t p0 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
    const std::uint32_t p1 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
    lo                     = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
    hi                     = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

template <WeightType kType, int BM, int BN, int BK>
__launch_bounds__(256) __global__ void RoutedF16GEMMKernel(const void * __restrict__ w,
                                                           const __half * __restrict__ x,
                                                           const ggml_cuda_mm_id_tile_spec * __restrict__ tiles,
                                                           const int n_tokens,
                                                           const std::int32_t * __restrict__ rows_in,
                                                           const std::int32_t * __restrict__ rows_out,
                                                           float * __restrict__ out,
                                                           std::size_t m,
                                                           std::size_t k) {
    static_assert(BM == 128 || BM == 256, "eight waves, 16-row tiles");
    static_assert(BN % 16 == 0 && BN / 16 <= 8);
    static_assert(BK == 2, "one stage is one 32-byte Q4_K nibble group");
    constexpr int  kTokTiles     = BN / 16;
    constexpr int  kWaveRowTiles = BM / 128;  // 16-row tiles per wave
    constexpr bool kQ5           = kType == WeightType::kQ5_1;
    constexpr bool kQ8           = kType == WeightType::kQ8_0;
    // 16-byte code chunks per row and stage: Q4_K's nibble pair and Q5_1's
    // two nibble blocks are two, Q8_0's two byte blocks are four.
    constexpr int  kChunks       = kQ8 ? 2 * BK : BK;

    // Codes and affine parameters are staged in LDS, with nearby rows
    // permuted across the bank groups. The activation plane is
    // [kb][16-element quarter][token][16 B], so a fragment read is 256
    // contiguous bytes; the epilogue reuses it all.
    // Q5_1 rows stage their blocks as stored: a row's BK blocks are 16-byte
    // aligned, so whole 16-byte chunks load coalesced and each wave reads its
    // rows' scale, high bits and codes from LDS.
    constexpr int                           kQ5Bytes       = BK * 24;  // one row's blocks per stage
    constexpr int                           kCodeBytes     = kQ5 ? BM * kQ5Bytes : BM * kChunks * 16;
    constexpr int                           kScaleBytes    = kQ5 ? 0 : BK * BM * 4;
    // One slot of padding per activation quarter plane: the eight chunks of
    // a token then land on eight bank groups when they are written.
    constexpr int                           kActStride     = BN + 1;
    constexpr int                           kActBytes      = BK * 4 * kActStride * 16;
    // The epilogue transposes one 16x16 tile per wave through the same
    // bytes (8 KB), which the narrow tile's stages do not reach.
    constexpr int                           kStageBytes    = kCodeBytes + kScaleBytes + kActBytes;
    constexpr int                           kEpilogueBytes = 8 * 1024;
    constexpr int                           kLdsBytes = kStageBytes > kEpilogueBytes ? kStageBytes : kEpilogueBytes;
    __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
    auto *                                               s_codes = reinterpret_cast<uint4 *>(lds);
    auto *                                               s_scale = reinterpret_cast<std::uint32_t *>(lds + kCodeBytes);
    auto * s_act = reinterpret_cast<uint4 *>(lds + kCodeBytes + kScaleBytes);

    const int expert       = tiles ? tiles[blockIdx.y].expert : 0;
    const int bucket_begin = tiles ? tiles[blockIdx.y].col_low : int(blockIdx.y) * BN;
    const int bucket_rows  = tiles ? tiles[blockIdx.y].col_high - bucket_begin : min(BN, n_tokens - bucket_begin);
    if (bucket_rows <= 0) {
        return;
    }
    const int         live_tok_tiles = std::min(kTokTiles, (bucket_rows + 15) / 16);
    const int         num_kb         = static_cast<int>(k / 32);
    const int         m_i            = static_cast<int>(m);
    const std::size_t row_bytes      = RoutedF16RowBytes<kType>(k);
    const auto * w_expert = static_cast<const std::uint8_t *>(w) + static_cast<std::size_t>(expert) * m * row_bytes;

    const int tid      = static_cast<int>(threadIdx.x);
    const int wave_id  = tid >> 5;
    const int lane_id  = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id  = lane_id >> 4;
    const int r_block  = static_cast<int>(blockIdx.x) * BM;

    // Thread tid fetches 16-byte chunk tid % 2 of row tid / 2 + 128u.
    const int            f_c = tid & 1;
    const std::uint8_t * f_ptr[kWaveRowTiles];
    bool                 f_live[kWaveRowTiles];
    uint4                f_header[kWaveRowTiles];
#    pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
        const int r = r_block + (tid >> 1) + (u * 128);
        f_live[u]   = r < m_i;
        f_ptr[u]    = w_expert + static_cast<std::size_t>(f_live[u] ? r : (m_i - 1)) * row_bytes;
        f_header[u] = make_uint4(0u, 0u, 0u, 0u);
    }
    // The next stage's weights and activations, fetched one stage ahead. The
    // (scale, bias) pair is derived from the raw header word only when the
    // stage is committed, so nothing waits on the loads before the compute.
    uint4         f_codes[kWaveRowTiles];
    uint4         f_codes_hi[kWaveRowTiles];  ///< Q8_0: the block's second 16 codes
    std::uint32_t f_dm[kWaveRowTiles];        ///< Q8_0: d
    int           f_sb32[kWaveRowTiles];      ///< Q4_K: the K block in its superblock
    constexpr int kActFetch = BN <= 64 ? 2 : 4;
    uint4         a_data[kActFetch];
    // Q5_1 chunk c is part c % kQ5Parts of row c / kQ5Parts.
    constexpr int kQ5Parts  = kQ5Bytes / 16;
    constexpr int kQ5Chunks = BM * kQ5Parts;
    constexpr int kQ5Fetch  = kQ5 ? (kQ5Chunks + 255) / 256 : 1;
    static_assert(!kQ5 || kQ5Bytes % 16 == 0);
    const std::uint8_t * q5_src[kQ5Fetch];
    uint4                f_q5[kQ5Fetch];
    if constexpr (kQ5) {
#    pragma unroll
        for (int i = 0; i < kQ5Fetch; ++i) {
            const int chunk = tid + (i * 256);
            const int r     = r_block + (chunk / kQ5Parts);
            q5_src[i] = chunk < kQ5Chunks ? w_expert + (static_cast<std::size_t>(r < m_i ? r : m_i - 1) * row_bytes) +
                                                ((chunk % kQ5Parts) * 16) :
                                            nullptr;
        }
    }

    // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
    // chunks, eight per token; each thread fetches consecutive 256-chunk
    // strides, up to four for a 128-token tile.
    constexpr int kActChunks = BN * BK * 4;
    static_assert(kActChunks <= kActFetch * 256);
    const __half * a_src[kActFetch];
    int            a_slot[kActFetch];
#    pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        const int          chunk = tid + (i * 256);
        const int          t     = chunk / (BK * 4);
        const int          sub   = chunk % (BK * 4);
        const int          c_row = t;
        const std::int32_t src   = (chunk < kActChunks && c_row < bucket_rows) ?
                                       (rows_in ? rows_in[bucket_begin + c_row] : bucket_begin + c_row) :
                                       -1;
        a_src[i]                 = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8) : nullptr;
        // s_act[(kb * 4 + quarter) * kActStride + t]
        a_slot[i]                = chunk < kActChunks ? (sub * kActStride) + t : -1;
    }

    const auto swizzle = [](int row, int c) {
        return (row * kChunks) + (c ^ (kChunks == 4 ? ((row >> 1) & 3) : ((row >> 2) & 1)));
    };

    const auto fetch_stage = [&](int kb0) {
        if constexpr (kQ5) {
#    pragma unroll
            for (int i = 0; i < kQ5Fetch; ++i) {
                f_q5[i] = q5_src[i] != nullptr ? *reinterpret_cast<const uint4 *>(q5_src[i] + (kb0 * 24)) :
                                                 make_uint4(0u, 0u, 0u, 0u);
            }
        }
#    pragma unroll
        for (int u = 0; u < (kQ5 ? 0 : kWaveRowTiles); ++u) {
            if constexpr (kQ8) {
                // block_q8_0 is 34 bytes, so the code loads are 2-byte aligned.
                const auto * blk = f_ptr[u] + ((kb0 + f_c) * 34);
                f_dm[u]          = *reinterpret_cast<const std::uint16_t *>(blk);
                __builtin_memcpy(&f_codes[u], blk + 2, 16);
                __builtin_memcpy(&f_codes_hi[u], blk + 18, 16);
            } else {
                constexpr int kBlockChunks = 9;
                constexpr int kCodeChunk   = 1;
                const int     block        = kb0 / 8;
                const auto *  blk          = reinterpret_cast<const uint4 *>(f_ptr[u]) + (block * kBlockChunks);
                // The K sweep enters a new superblock every eight Q8-sized blocks.
                if (kb0 % 8 == 0) {
                    f_header[u] = blk[0];
                }
                const int sb32 = (kb0 % 8) + f_c;
                f_codes[u]     = blk[kCodeChunk + (sb32 / 2) * 2 + f_c];
                f_sb32[u]      = sb32;
            }
        }
#    pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            a_data[i] = a_src[i] != nullptr ? *reinterpret_cast<const uint4 *>(a_src[i] + (kb0 * 32)) :
                                              make_uint4(0u, 0u, 0u, 0u);
        }
    };

    const auto commit_stage = [&]() {
        if constexpr (kQ5) {
#    pragma unroll
            for (int i = 0; i < kQ5Fetch; ++i) {
                if (q5_src[i] != nullptr)
                    s_codes[tid + (i * 256)] = f_q5[i];
            }
        }
#    pragma unroll
        for (int u = 0; u < (kQ5 ? 0 : kWaveRowTiles); ++u) {
            const int     row        = (tid >> 1) + (u * 128);
            std::uint32_t scale_bias = 0;
            if constexpr (kQ8) {
                s_codes[swizzle(row, 2 * f_c)]       = f_codes[u];
                s_codes[swizzle(row, (2 * f_c) + 1)] = f_codes_hi[u];
                scale_bias                           = f_live[u] ? f_dm[u] : 0U;  // half2 (d, 0)
            } else {
                s_codes[swizzle(row, f_c)] = f_codes[u];
            }
            if constexpr (kQ8) {
            } else {
                const int           sb32       = f_sb32[u];
                // The first four scale/min bytes live in y/z. Their remaining
                // low nibbles share w; the high two bits reuse those same y/z bytes.
                // Decode the fixed words directly, avoiding header-member selection.
                const uint4         h          = f_header[u];
                const unsigned      shift      = 8U * (static_cast<unsigned>(sb32) & 3U);
                const std::uint32_t scale_byte = h.y >> shift;
                const std::uint32_t min_byte   = h.z >> shift;
                std::uint32_t       sc;
                std::uint32_t       mn;
                if (sb32 < 4) {
                    sc = scale_byte & 0x3FU;
                    mn = min_byte & 0x3FU;
                } else {
                    const std::uint32_t packed = h.w >> shift;
                    sc                         = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
                    mn                         = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
                }
                const __half2 dm     = __builtin_bit_cast(__half2, f_header[u].x);
                const float   scale  = f_live[u] ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
                const float   offset = f_live[u] ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
                scale_bias           = __builtin_bit_cast(std::uint32_t, __floats2half2_rn(scale, -offset));
            }
            s_scale[(f_c * BM) + row] = scale_bias;
        }
#    pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            if (a_slot[i] >= 0) {
                s_act[a_slot[i]] = a_data[i];
            }
        }
    };

    v8f acc[kWaveRowTiles][kTokTiles];
#    pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
#    pragma unroll
        for (int j = 0; j < kTokTiles; ++j) {
            acc[u][j] = v8f{ 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F };
        }
    }

    const __half2 magic         = __floats2half2_rn(kQ8 ? -1152.0F : -1024.0F, kQ8 ? -1152.0F : -1024.0F);
    const auto    compute_stage = [&]() {
        uint4 raw[kWaveRowTiles][BK];
        if constexpr (!kQ8 && !kQ5) {
#    pragma unroll
            for (int u = 0; u < kWaveRowTiles; ++u) {
                const int row = (wave_id * 16) + (u * 128) + sub_lane;
#    pragma unroll
                for (int c = 0; c < BK; ++c) {
                    raw[u][c] = s_codes[swizzle(row, c)];
                }
            }
        }
#    pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            v16h a_lo[kWaveRowTiles];
            v16h a_hi[kWaveRowTiles];
#    pragma unroll
            for (int u = 0; u < kWaveRowTiles; ++u) {
                const int     row = (wave_id * 16) + (u * 128) + sub_lane;
                // Q5_1 block kb of the row: d | m, the high-bit word, 16 codes.
                uint2         q5_head{};
                uint2         q5_lo{};
                uint2         q5_hi{};
                std::uint32_t scale_bias;
                if constexpr (kQ5) {
                    const std::uint8_t * blk = lds + (row * kQ5Bytes) + (kb * 24);
                    q5_head                  = *reinterpret_cast<const uint2 *>(blk);
                    q5_lo                    = *reinterpret_cast<const uint2 *>(blk + 8);
                    q5_hi                    = *reinterpret_cast<const uint2 *>(blk + 16);
                    scale_bias               = r_block + row < m_i ? q5_head.x : 0U;
                } else {
                    scale_bias = s_scale[(kb * BM) + row];
                }
                const __half2 sb     = __builtin_bit_cast(__half2, scale_bias);
                const __half2 scale2 = __low2half2(sb);
                const __half2 bias2  = __high2half2(sb);
                std::uint32_t nib[8];
                if constexpr (kQ8) {
                    // Q8_0: the block's 32 signed bytes are chunks 2 kb and 2 kb + 1;
                    // flipping the sign bit carries q + 128, which the 1152 magic
                    // takes back out.
                    const uint4         c0       = s_codes[swizzle(row, 2 * kb)];
                    const uint4         c1       = s_codes[swizzle(row, (2 * kb) + 1)];
                    const std::uint32_t words[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
#    pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        nib[i] = words[i] ^ 0x80808080U;
                    }
                } else if constexpr (kQ5) {
                    // Q5_1: elements 0-15 take the low nibbles of the 16 code
                    // bytes, 16-31 the high, plus bit j of the high-bit word.
                    const std::uint32_t high     = q5_head.y;
                    const std::uint32_t words[4] = { q5_lo.x, q5_lo.y, q5_hi.x, q5_hi.y };
#    pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        nib[i]     = (words[i] & 0x0F0F0F0FU) | SpreadHighBits((high >> (4 * i)) & 0xFU);
                        nib[4 + i] = ((words[i] >> 4U) & 0x0F0F0F0FU) | SpreadHighBits((high >> (16 + 4 * i)) & 0xFU);
                    }
                } else {
                    // Q4_K / Q5_K: elements 0-15 of K block kb0 + kb are the low
                    // (kb = 0) or high (kb = 1) nibbles of chunk 0, elements 16-31
                    // of chunk 1; Q5_K adds bit j of the staged high-bit word.
                    const unsigned      shift    = 4U * static_cast<unsigned>(kb);
                    const std::uint32_t words[8] = { raw[u][0].x, raw[u][0].y, raw[u][0].z, raw[u][0].w,
                                                     raw[u][1].x, raw[u][1].y, raw[u][1].z, raw[u][1].w };
#    pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        nib[i] = (words[i] >> shift) & 0x0F0F0F0FU;
                    }
                }
                __half2 h[16];
#    pragma unroll
                for (int i = 0; i < 8; ++i) {
                    CodesToHalves(nib[i], magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
                }
                __builtin_memcpy(&a_lo[u], &h[0], 32);
                __builtin_memcpy(&a_hi[u], &h[8], 32);
            }
#    pragma unroll
            for (int j = 0; j < kTokTiles; ++j) {
                if constexpr ((kQ5 || kQ8) && BN >= 48) {
                    // Keep one token tile's LDS fragments live at a time. Hoisting
                    // all eight tiles spills registers and defeats the wider tile's
                    // reuse of each weight decode. This is a compiler barrier only.
                    asm volatile("" ::: "memory");
                }
                // A short expert bucket has no output in the remaining token
                // tiles, so omit their WMMA work.
                if constexpr (kTokTiles > 1 && (!kQ8 || BN >= 48)) {
                    if (j >= live_tok_tiles)
                        continue;
                }
                const uint4 * frag = s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
                uint4         b[4];
#    pragma unroll
                for (int q = 0; q < 4; ++q) {
                    b[q] = frag[q * kActStride];
                }
                v16h b_lo;
                v16h b_hi;
                __builtin_memcpy(&b_lo, &b[0], 32);
                __builtin_memcpy(&b_hi, &b[2], 32);
#    pragma unroll
                for (int u = 0; u < kWaveRowTiles; ++u) {
                    acc[u][j] = Wmma(a_lo[u], b_lo, acc[u][j]);
                    acc[u][j] = Wmma(a_hi[u], b_hi, acc[u][j]);
                }
            }
        }
    };

    const auto run_stage = [&](int kb0) {
        commit_stage();
        __syncthreads();
        if (kb0 + BK < num_kb) {
            fetch_stage(kb0 + BK);
        }
        compute_stage();
        __syncthreads();
    };
    fetch_stage(0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
        run_stage(kb0);
    }

    // Transpose each 16x16 tile through LDS, then scatter the 16 rows of each
    // token to its output row.
    float * tile_scratch = reinterpret_cast<float *>(lds) + (wave_id * 256);
#    pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
        const int r0 = r_block + (wave_id * 16) + (u * 128);
#    pragma unroll
        for (int j = 0; j < kTokTiles; ++j) {
#    pragma unroll
            for (int l = 0; l < 8; ++l) {
                tile_scratch[(sub_lane * 16) + (2 * l) + half_id] = acc[u][j][l];
            }
            __builtin_amdgcn_wave_barrier();
            const int t0 = (j * 16);
#    pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int flat = (s * 32) + lane_id;
                const int t    = t0 + (flat >> 4);
                const int r    = r0 + (flat & 15);
                if (t < bucket_rows && r < m_i) {
                    const std::int32_t dst = (rows_out ? rows_out[bucket_begin + t] : bucket_begin + t);
                    if (dst >= 0) {
                        const std::size_t o = (static_cast<std::size_t>(dst) * m) + static_cast<std::size_t>(r);
                        out[o]              = tile_scratch[flat];
                    }
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
}

}  // namespace

namespace {
// The router kernel is from the strix-halo fork of pwilkin/llama.cpp, as published
// in guevae2/paoai-qwen38fn-rocm-engine at a5734c2f6af6 (MIT, The ggml authors).
typedef short v16s __attribute__((ext_vector_type(16)));
constexpr int MMB_NT = 256;

// F32 x F32 -> F32 GEMM with F32-equivalent precision on WMMA: each operand is split into F16 hi + F16 lo at tile load and
// the product is accumulated as hi*hi + hi*lo + lo*hi in F32 (lo*lo ~2^-22 relative, dropped). Used for the F32 MoE router.
__device__ __forceinline__ void mmb_split2(float x, uint16_t & hi, uint16_t & lo) {
    hi = __builtin_bit_cast(uint16_t, (_Float16) x);
    lo = __builtin_bit_cast(uint16_t, (_Float16) (x - (float) __builtin_bit_cast(_Float16, hi)));
}

template <int BM, int BN, int WTM, int WTN>
__global__ void __launch_bounds__(MMB_NT, 2) mmb_f32split_kernel(const float * __restrict__ W,
                                                                 const float * __restrict__ X,
                                                                 float * __restrict__ D,
                                                                 const int M,
                                                                 const int K,
                                                                 const int T) {
    constexpr int BKs = 32, LS = BKs + 8, WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    __shared__ __align__(16) uint16_t Ah[BM * LS], Al[BM * LS], Bh[BN * LS], Bl[BN * LS];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wm = wave % WAVES_M, wn = wave / WAVES_M;
    const int m0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    v8f       acc[TM][TN];
#    pragma unroll
    for (int i = 0; i < TM; ++i)
#    pragma unroll
        for (int j = 0; j < TN; ++j)
#    pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc[i][j][e] = 0.f;
            }
    constexpr int A_CH = BM * BKs / 4, B_CH = BN * BKs / 4;
    for (int k0 = 0; k0 < K; k0 += BKs) {
        for (int idx = tid; idx < A_CH; idx += MMB_NT) {
            const int row = idx >> 3, c4 = (idx & 7) * 4;
            const int m = m0 + row;
            float4    v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m < M) {
                v = *(const float4 *) (W + (size_t) m * K + k0 + c4);
            }
            uint16_t h[4], l[4];
            mmb_split2(v.x, h[0], l[0]);
            mmb_split2(v.y, h[1], l[1]);
            mmb_split2(v.z, h[2], l[2]);
            mmb_split2(v.w, h[3], l[3]);
            *(uint2 *) (Ah + row * LS + c4) =
                make_uint2((uint32_t) h[0] | ((uint32_t) h[1] << 16), (uint32_t) h[2] | ((uint32_t) h[3] << 16));
            *(uint2 *) (Al + row * LS + c4) =
                make_uint2((uint32_t) l[0] | ((uint32_t) l[1] << 16), (uint32_t) l[2] | ((uint32_t) l[3] << 16));
        }
        for (int idx = tid; idx < B_CH; idx += MMB_NT) {
            const int row = idx >> 3, c4 = (idx & 7) * 4;
            const int t = t0 + row;
            float4    v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < T) {
                v = *(const float4 *) (X + (size_t) t * K + k0 + c4);
            }
            uint16_t h[4], l[4];
            mmb_split2(v.x, h[0], l[0]);
            mmb_split2(v.y, h[1], l[1]);
            mmb_split2(v.z, h[2], l[2]);
            mmb_split2(v.w, h[3], l[3]);
            *(uint2 *) (Bh + row * LS + c4) =
                make_uint2((uint32_t) h[0] | ((uint32_t) h[1] << 16), (uint32_t) h[2] | ((uint32_t) h[3] << 16));
            *(uint2 *) (Bl + row * LS + c4) =
                make_uint2((uint32_t) l[0] | ((uint32_t) l[1] << 16), (uint32_t) l[2] | ((uint32_t) l[3] << 16));
        }
        __syncthreads();
        const int r = lane & 15;
#    pragma unroll
        for (int kk = 0; kk < BKs; kk += 16) {
            v16s ah[TM], al[TM], bh[TN], bl[TN];
#    pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int off = (wm * WTM + i * 16 + r) * LS + kk;
                ah[i]         = __builtin_bit_cast(v16s,
                                           (uint4[2]) { *(const uint4 *) (Ah + off), *(const uint4 *) (Ah + off + 8) });
                al[i]         = __builtin_bit_cast(v16s,
                                           (uint4[2]) { *(const uint4 *) (Al + off), *(const uint4 *) (Al + off + 8) });
            }
#    pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int off = (wn * WTN + j * 16 + r) * LS + kk;
                bh[j]         = __builtin_bit_cast(v16s,
                                           (uint4[2]) { *(const uint4 *) (Bh + off), *(const uint4 *) (Bh + off + 8) });
                bl[j]         = __builtin_bit_cast(v16s,
                                           (uint4[2]) { *(const uint4 *) (Bl + off), *(const uint4 *) (Bl + off + 8) });
            }
#    pragma unroll
            for (int i = 0; i < TM; ++i)
#    pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bh[j], ah[i], acc[i][j]);
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bl[j], ah[i], acc[i][j]);
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bh[j], al[i], acc[i][j]);
                }
        }
        __syncthreads();
    }
    const int cm = lane & 15, cn = lane >> 4;
#    pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int m = m0 + wm * WTM + i * 16 + cm;
        if (m >= M) {
            continue;
        }
#    pragma unroll
        for (int j = 0; j < TN; ++j)
#    pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = t0 + wn * WTN + j * 16 + 2 * e + cn;
                if (t < T) {
                    D[(size_t) t * M + m] = acc[i][j][e];
                }
            }
    }
}
}  // namespace

// Each workgroup covers 16 output rows and 16 tokens of the 48-row projection.
static __global__ void gfx1151_ssm_f32(const float * __restrict__ weights, const float * __restrict__ x,
                                          float * __restrict__ dst, int m, int k, int n) {
    constexpr int rows = 16, threads = 128, depth = 32;
    constexpr int tokens = 16;
    constexpr int groups = threads / rows;
    static_assert(threads % rows == 0 && tokens % groups == 0 && depth % 4 == 0);
    __shared__ float weight_tile[depth][rows + 1];
    __shared__ float input_tile[depth][tokens + 1];
    const int lane = threadIdx.x;
    const int first_row = blockIdx.x * rows;
    const int first_token = blockIdx.y * tokens;
    float sums[tokens / groups] = {};

    // Match the gfx1151 rocBLAS F32 kernel: each group of 32 output rows starts 256 bytes later in K.
    const int start = (first_row / 32) * 64;
    for (int pos = 0; pos < k; pos += depth) {
        const int base = pos + start < k ? pos + start : pos + start - k;
        for (int i = lane; i < rows * (depth / 4); i += threads) {
            const int row = i / (depth / 4);
            const int col = 4 * (i % (depth / 4));
            const float4 v = *reinterpret_cast<const float4 *>(weights + size_t(first_row + row) * k + base + col);
            weight_tile[col + 0][row] = v.x;
            weight_tile[col + 1][row] = v.y;
            weight_tile[col + 2][row] = v.z;
            weight_tile[col + 3][row] = v.w;
        }
        for (int i = lane; i < tokens * (depth / 4); i += threads) {
            const int token = i / (depth / 4);
            const int col = 4 * (i % (depth / 4));
            float4 v = make_float4(0, 0, 0, 0);
            if (first_token + token < n) {
                v = *reinterpret_cast<const float4 *>(x + size_t(first_token + token) * k + base + col);
            }
            input_tile[col + 0][token] = v.x;
            input_tile[col + 1][token] = v.y;
            input_tile[col + 2][token] = v.z;
            input_tile[col + 3][token] = v.w;
        }
        __syncthreads();
#pragma unroll
        for (int col = 0; col < depth; ++col) {
            const float w = weight_tile[col][lane % rows];
#pragma unroll
            for (int j = 0; j < tokens / groups; ++j) {
                sums[j] = __fmaf_rn(w, input_tile[col][lane / rows + j * groups], sums[j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < tokens / groups; ++j) {
        const int token = first_token + lane / rows + j * groups;
        if (token < n) {
            dst[size_t(token) * m + first_row + lane % rows] = sums[j];
        }
    }
}

// Compute a single projection row per lane. Four neighboring lanes use the same input row.
static __global__ void gfx1151_hc_inject_f32(const float * __restrict__ weights, const float * __restrict__ x,
                                            float * __restrict__ dst, int tokens) {
    constexpr int k = 10240;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 4 * tokens) {
        return;
    }
    const float4 * input = reinterpret_cast<const float4 *>(x + size_t(index / 4) * k);
    const float4 * weight = reinterpret_cast<const float4 *>(weights + (index % 4) * k);
    float sum = 0.0f;
#pragma unroll 4
    for (int i = 0; i < k / 4; ++i) {
        const float4 v = input[i];
        const float4 w = weight[i];
        sum = __fmaf_rn(v.x, w.x, sum);
        sum = __fmaf_rn(v.y, w.y, sum);
        sum = __fmaf_rn(v.z, w.z, sum);
        sum = __fmaf_rn(v.w, w.w, sum);
    }
    dst[index] = sum;
}

// Reconstruct MMQ's per-32 input quantization before the WMMA product.
template <bool half_scale>
static __global__ void gfx1151_activation_q8(const float * input, half * output, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The checked K dimension is divisible by 64. No wave is partly active.
    if (i >= n) return;
    const float x = input[i];
    const float amax = warp_reduce_max<32>(fabsf(x));
    const float inv = amax ? 127.0f / amax : 0.0f;
    const float scale = amax ? 1.0f / inv : 0.0f;
    const float d = half_scale ? __half2float(__float2half(scale)) : scale;
    output[i] = __float2half(roundf(x * inv) * d);
}

bool ggml_hip_gfx1151_prefill(ggml_backend_cuda_context & ctx,
                              const ggml_tensor *         w,
                              const ggml_tensor *         x,
                              const ggml_tensor *         ids,
                              ggml_tensor *               dst,
                              const ggml_tensor *         w2,
                              ggml_tensor *               dst2) {
    const int64_t tokens = ids ? x->ne[2] : ggml_nrows(x);
    if (tokens < 256 || tokens > 4096) {
        return false;
    }
    const auto precision = ggml_prec_get_src(dst, 1);
    if (precision == GGML_PREC_F32 || precision == GGML_PREC_BF16 ||
        (dst2 && (ggml_prec_get_src(dst2, 1) == GGML_PREC_F32 || ggml_prec_get_src(dst2, 1) == GGML_PREC_BF16))) {
        return false;
    }
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_GFX1151 || !w->buffer ||
        ggml_backend_buffer_get_type(w->buffer) != ggml_backend_cuda_buffer_type(ctx.device) ||
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS || !ggml_is_contiguous(w) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) || w->ne[3] != 1 || x->ne[3] != 1 || dst->ne[3] != 1 ||
        x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || w->ne[0] != x->ne[0] || w->ne[1] != dst->ne[0] ||
        w->ne[0] > INT_MAX || w->ne[1] > INT_MAX || w->ne[0] % 64 != 0 || w->ne[1] % 4 != 0 ||
        ggml_nelements(x) > INT_MAX || ggml_nelements(dst) > INT_MAX ||
        ((uintptr_t(w->data) | uintptr_t(x->data) | uintptr_t(dst->data)) & 15)) {
        return false;
    }
    const int     K = w->ne[0], M = w->ne[1];
    if (w2 &&
        (!ids || !dst2 || !w2->buffer || ggml_backend_buffer_get_type(w2->buffer) != ggml_backend_cuda_buffer_type(ctx.device) ||
         ggml_backend_buffer_get_usage(w2->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS || !ggml_is_contiguous(w2) ||
         !ggml_is_contiguous(dst2) || !ggml_are_same_shape(w, w2) || !ggml_are_same_shape(dst, dst2) ||
         w2->type != w->type || dst2->type != GGML_TYPE_F32 || ((uintptr_t(w2->data) | uintptr_t(dst2->data)) & 15))) {
        return false;
    }

    const int                                       T      = int(tokens);
    auto                                            stream = ctx.stream();
    ggml_cuda_pool_alloc<int32_t>                   input_rows(ctx.pool()), output_rows(ctx.pool());
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool());
    constexpr int                                   expert_tile = 32;
    // The small row dimension leaves too few workgroups to fill gfx1151 with 128-token tiles.
    const bool narrow_dense = !ids && w->type == GGML_TYPE_Q8_0 &&
                              ((T <= 1024 && ((K == 10240 && M == 320) || (K == 8192 && M == 260))) ||
                               (K == 2560 && (M == 512 || M == 640) && T <= 512));
    int n_tiles;
    if (ids) {
        if ((w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_1) || w->ne[2] > 1024 || ids->type != GGML_TYPE_I32 ||
            ids->nb[0] != sizeof(int32_t) || ids->nb[1] / sizeof(int32_t) > INT_MAX || ids->ne[1] != T ||
            ids->ne[2] != 1 || ids->ne[3] != 1 || ids->ne[0] > 64 || (x->ne[1] != 1 && x->ne[1] != ids->ne[0]) ||
            dst->ne[1] != ids->ne[0] || dst->ne[2] != T) {
            return false;
        }
        const int experts = w->ne[2], used = ids->ne[0], channels = x->ne[1];
        const int n = used * T;
        n_tiles     = (n + expert_tile - 1) / expert_tile + experts;
        input_rows.alloc(n);
        output_rows.alloc(n);
        tiles.alloc(n_tiles);
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, input_rows.get(), output_rows.get(), tiles.get(),
                                       experts, T, used, channels, expert_tile, ids->nb[1] / sizeof(int32_t), channels,
                                       false, stream);
    } else {
        if (w->ne[2] != 1 || ggml_nrows(dst) != T) {
            return false;
        }
        const int tile_width = narrow_dense ? 32 : 128;
        n_tiles = (T + tile_width - 1) / tile_width;
        // Batched GEMMs and explicit rocBLAS compute types can use a different accumulation order.
        if (w->type == GGML_TYPE_F32 && x->ne[2] == 1 && T <= 1024 && precision == GGML_PREC_UNDEFINED &&
                ggml_get_op_params_i32(dst, 1) == GGML_HINT_NONE && !ggml_get_src_scale(dst, 0) && !ggml_get_src_scale(dst, 1) &&
                ((K == 10240 && M == 4) || (K == 2560 && M == 48)) && !std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE")) {
            const float * weights = static_cast<const float *>(w->data);
            const float * input = static_cast<const float *>(x->data);
            float * output = static_cast<float *>(dst->data);
            if (M == 4) {
                gfx1151_hc_inject_f32<<<(4 * T + 31) / 32, 32, 0, stream>>>(weights, input, output, T);
            } else {
                gfx1151_ssm_f32<<<dim3(3, (T + 15) / 16), 128, 0, stream>>>(weights, input, output, M, K, T);
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (w->type == GGML_TYPE_F32 && strstr(w->name, "ffn_gate_inp.weight")) {
            const dim3 grid((M + 127) / 128, n_tiles);
            mmb_f32split_kernel<128, 128, 32, 64><<<grid, MMB_NT, 0, stream>>>(
                (const float *) w->data, (const float *) x->data, (float *) dst->data, M, K, T);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (w->type != GGML_TYPE_Q8_0) {
            return false;
        }
    }
    const size_t               n = ggml_nelements(x);
    ggml_cuda_pool_alloc<half> act(ctx.pool(), n);
    static const bool use_q8_input = [] {
        const char * value = std::getenv("GGML_STRIX_WMMA_Q8_INPUT");
        return value && std::strcmp(value, "1") == 0;
    }();
    // An explicit F16 input requires at least F16 precision for the shared activation.
    if (use_q8_input && precision != GGML_PREC_F16 && (!dst2 || ggml_prec_get_src(dst2, 1) != GGML_PREC_F16)) {
        const dim3 blocks((n + 255) / 256);
        if (w->type == GGML_TYPE_Q8_0) {
            gfx1151_activation_q8<false><<<blocks, 256, 0, stream>>>((const float *) x->data, act.get(), n);
        } else {
            gfx1151_activation_q8<true><<<blocks, 256, 0, stream>>>((const float *) x->data, act.get(), n);
        }
    } else {
        ggml_get_to_fp16_cuda(GGML_TYPE_F32)(x->data, act.get(), n, stream);
    }
    const dim3 grid((M + 127) / 128, n_tiles);
    auto       project = [&](const ggml_tensor * weight, ggml_tensor * out) {
        if (!ids) {
            if (narrow_dense) {
                RoutedF16GEMMKernel<WeightType::kQ8_0, 128, 32, 2><<<grid, 256, 0, stream>>>(
                    weight->data, act.get(), nullptr, T, nullptr, nullptr, (float *) out->data, M, K);
            } else {
                RoutedF16GEMMKernel<WeightType::kQ8_0, 128, 128, 2><<<grid, 256, 0, stream>>>(
                    weight->data, act.get(), nullptr, T, nullptr, nullptr, (float *) out->data, M, K);
            }
        } else if (weight->type == GGML_TYPE_Q4_K) {
            RoutedF16GEMMKernel<WeightType::kQ4_K, 128, expert_tile, 2>
                <<<grid, 256, 0, stream>>>(weight->data, act.get(), tiles.get(), T, input_rows.get(), output_rows.get(),
                                                 (float *) out->data, M, K);
        } else {
            RoutedF16GEMMKernel<WeightType::kQ5_1, 128, expert_tile, 2>
                <<<grid, 256, 0, stream>>>(weight->data, act.get(), tiles.get(), T, input_rows.get(), output_rows.get(),
                                                 (float *) out->data, M, K);
        }
    };
    project(w, dst);
    if (w2) {
        project(w2, dst2);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif
