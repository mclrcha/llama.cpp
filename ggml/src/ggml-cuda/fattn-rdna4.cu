#include "common.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "fattn-common.cuh"
#include "fattn-rdna4.cuh"

#include <cstdlib>
#include <type_traits>

// FlashAttention for prefill on RDNA4 with DKQ == DV == 256.
//
// A block handles 64 consecutive tokens of one Q head with 8 waves: 4 row groups of 16 tokens, each with a pair of waves.
// Per step of 32 KV rows, wave c of a pair computes S^T = K Q^T for KV rows [16c, 16c + 16) over the full head size,
// the pair exchanges S through SRAM, both apply the same online softmax to all 32 rows and wave c accumulates
// O^T = V^T P^T for DV rows [128c, 128c + 128) in f32. Computing the transposed products lets the WMMA C layout of S^T
// serve directly as the B operand of the P V product and keeps the softmax statistics of a token in the lane that also
// holds its output columns. Q (scaled by scale*log2(e)) stays in registers as the B operand of K Q^T.
// K is stored row-major in SRAM (A operand of K Q^T), V transposed (A operand of V^T P^T).

namespace fattn_r4 {
constexpr int D         = 256;
constexpr int BC        = 32;         // KV rows per step
constexpr int K_STRIDE  = D + 8;      // halfs per K row in SRAM (528 bytes, conflict-free 16 byte row reads)
constexpr int VT_STRIDE = BC + 8;     // halfs per transposed V row in SRAM (80 bytes)
constexpr int K_BYTES   = BC*K_STRIDE*2;
constexpr int VT_BYTES  = D*VT_STRIDE*2;
// nwarps waves per block, nwarps/2 row groups of 16 tokens.
constexpr int nq(const int nwarps)   { return 8*nwarps; }
constexpr int smem(const int nwarps) { return K_BYTES + VT_BYTES + nwarps*16*16*4; }
constexpr int KV_MAX_STEP = 256;
}

static int fattn_r4_env(const char * name, const int fallback) {
    const char * value = getenv(name);
    return value ? std::atoi(value) : fallback;
}

#if defined(GGML_USE_HIP) && defined(RDNA4)
#define FATTN_RDNA4_AVAILABLE
#endif

typedef _Float16 fattn_r4_half8  __attribute__((ext_vector_type(8)));
typedef float    fattn_r4_float8 __attribute__((ext_vector_type(8)));
typedef int16_t  fattn_r4_short8 __attribute__((ext_vector_type(8)));

#ifdef FATTN_RDNA4_AVAILABLE
// Barrier for SRAM only: __syncthreads also invalidates the vector L0 cache (acquire at workgroup scope in WGP mode).
static __device__ __forceinline__ void fattn_r4_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Value of lane l ^ 16.
static __device__ __forceinline__ float fattn_r4_xor16(const float x) {
    return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(x), __float_as_int(x), 0x76543210, 0xfedcba98, false, false));
}

template <bool compact>
static __device__ __forceinline__ int fattn_r4_k_offset(const int row, const int col) {
    return compact ? row*fattn_r4::D + (((col >> 3) ^ (row & 31)) << 3) + (col & 7) : row*fattn_r4::K_STRIDE + col;
}

template <bool compact>
static __device__ __forceinline__ int fattn_r4_v_offset(const int row, const int col) {
    return compact ? row*fattn_r4::BC + (((col >> 3) ^ (row & 3)) << 3) + (col & 7) : row*fattn_r4::VT_STRIDE + col;
}

// A pair can finish softmax while another pair is still computing QK.
static __device__ __forceinline__ void fattn_r4_pair_barrier(unsigned * flags, const int wave, const int lane, const unsigned generation) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    if (lane == 0) {
        atomicExch(flags + wave, generation);
        while (atomicAdd(flags + (wave ^ 1), 0u) != generation) {}
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
#endif // FATTN_RDNA4_AVAILABLE

// Per block of tokens and chunk of 256 KV rows: KV_bounds[.].x = number of chunks up to the last one with a value that is
// not -inf (end of the KV loop), KV_bounds[.].y = first chunk with a value that is not 0 (below it the mask is skipped).
static __global__ void fattn_rdna4_kv_bounds(
        const char * __restrict__ mask, int2 * __restrict__ KV_bounds, const int ne01, const int ne11,
        const int nb31, const int64_t nb33, const int nq) {
    const int tile  = blockIdx.x;
    const int chunk = blockIdx.y;
    const int seq   = blockIdx.z;
    const int t0    = tile*nq;
    const int t1    = min(t0 + nq, ne01);
    const int col   = chunk*fattn_r4::KV_MAX_STEP + threadIdx.x;
    const char * mask_s = mask + seq*nb33;

    int any_ok = 0;
    int any_nz = 0;
    if (col < ne11) {
        for (int t = t0; t < t1; ++t) {
            const float v = __half2float(((const half *) (mask_s + int64_t(t)*nb31))[col]);
            any_ok |= !isinf(v);
            any_nz |= v != 0.0f;
        }
    }
    any_ok = __syncthreads_or(any_ok);
    any_nz = __syncthreads_or(any_nz);
    if (threadIdx.x == 0) {
        int2 * b = KV_bounds + seq*gridDim.x + tile;
        if (any_ok) {
            atomicMax(&b->x, chunk + 1);
        }
        if (any_nz) {
            atomicMin(&b->y, chunk);
        }
    }
}

static __global__ void fattn_rdna4_kv_bounds_init(int2 * __restrict__ KV_bounds, const int n, const int nchunks) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        KV_bounds[i] = make_int2(0, nchunks);
    }
}

// Sparse prefill. Four lanes test one 32-row KV tile against all 16 queries sharing the tile.
// A dense mask skips a tile only when all entries are -inf.
static __global__ void fattn_r4_mark_tiles(const char * mask, uint8_t * live, const int ne01, const int steps,
        const int nb31, const int64_t nb33) {
#ifdef FATTN_RDNA4_AVAILABLE
    const int tile = blockIdx.y;
    const int lane = threadIdx.x % WARP_SIZE;
    const int step = (blockIdx.x*blockDim.x + threadIdx.x)/4;
    uint32_t bits = 0;
    if (step < steps) {
        const int end = min(tile*16 + 16, ne01);
#pragma unroll 4
        for (int q = tile*16; q < end; ++q) {
            const char * row = mask + blockIdx.z*nb33 + int64_t(q)*nb31;
            const uint4 v = ((const uint4 *) row)[4*step + lane%4];
            constexpr uint32_t drop = 0xfc00fc00u;
            bits |= (v.x ^ drop) | (v.y ^ drop) | (v.z ^ drop) | (v.w ^ drop);
        }
    }
    const uint32_t ballot = __builtin_amdgcn_ballot_w32(bits != 0);
    if (step < steps && lane%4 == 0) {
        live[(size_t(blockIdx.z)*gridDim.y + tile)*steps + step] = (ballot >> lane) & 15;
    }
#else
    GGML_UNUSED_VARS(mask, live, ne01, steps, nb31, nb33);
    NO_DEVICE_CODE;
#endif
}

// One wave per query tile produces the ordered list, shared across all heads. The final entry is its length.
static __global__ void fattn_r4_pack_tiles(const uint8_t * flags, int * lists, const int steps) {
#ifdef FATTN_RDNA4_AVAILABLE
    const uint8_t * live = flags + size_t(blockIdx.x)*steps;
    int * list = lists + size_t(blockIdx.x)*(steps + 1);
    const int lane = threadIdx.x;
    int count = 0;
    for (int i = 0; i < steps; i += WARP_SIZE) {
        const bool keep = i + lane < steps && live[i + lane] != 0;
        const uint32_t ballot = __builtin_amdgcn_ballot_w32(keep);
        if (keep) {
            list[count + __popc(ballot & ((1u << lane) - 1))] = (i + lane)*fattn_r4::BC;
        }
        count += __popc(ballot);
    }
    if (lane == 0) {
        list[steps] = count*fattn_r4::BC;
    }
#else
    GGML_UNUSED_VARS(flags, lists, steps);
    NO_DEVICE_CODE;
#endif
}

// The fused QSA mask uses one bit per cell in the F16 selection tensor.
// Reuse the disjoint space following those words for the ordered KV lists.
static int * fattn_r4_qsa_workspace(const ggml_tensor * mask, size_t words, size_t entries) {
    GGML_ASSERT((words + entries)*sizeof(uint32_t) <= ggml_nbytes(mask));
    return (int *) mask->data + words;
}

// One block per 16 queries. Each lane combines a word across queries, then
// emits the first cell of each nonempty group of four, in ascending order.
static __global__ void fattn_r4_qsa_lists(const uint32_t * words, int * lists, int nt, int stride) {
#ifdef FATTN_RDNA4_AVAILABLE
    constexpr int waves = 8;
    __shared__ int totals[waves];
    const int first = blockIdx.x*16;
    const int end = min(first + 16, nt);
    const int lane = threadIdx.x % WARP_SIZE;
    const int wave = threadIdx.x / WARP_SIZE;
    int * list = lists + size_t(blockIdx.x)*(stride*8 + 8);
    int count = 0;
    for (int base = 0; base < stride; base += waves*WARP_SIZE) {
        const int col = base + threadIdx.x;
        uint32_t bits = 0;
        if (col < stride) {
#pragma unroll 4
            for (int q = first; q < end; ++q) {
                bits |= words[size_t(q)*stride + col];
            }
        }
        bits |= bits >> 2;
        bits = (bits | (bits >> 1)) & 0x11111111u;
        const int n = __popc(bits);
        const int prefix = warp_prefix_inclusive_sum(n);
        if (lane == WARP_SIZE - 1) {
            totals[wave] = prefix;
        }
        fattn_r4_lds_barrier();
        int offset = count + prefix - n;
#pragma unroll
        for (int w = 0; w < waves; ++w) {
            offset += w < wave ? totals[w] : 0;
            count += totals[w];
        }
        fattn_r4_lds_barrier();
        while (bits) {
            list[offset++] = 32*col + (__ffs(bits) - 1);
            bits &= bits - 1;
        }
    }
    if (threadIdx.x == 0) {
        while (count%8) {
            list[count++] = -1;
        }
        list[stride*8] = count*4;
    }
#else
    GGML_UNUSED_VARS(words, lists, nt, stride);
    NO_DEVICE_CODE;
#endif
}

// 8 values of a q8_0 block with scale d, same arithmetic as flash_attn_tile_load_tile_q8_0.
static __device__ __forceinline__ void fattn_r4d_dequant8(const int2 q, const half d, half2 * v) {
    const half2 d2 = __half2half2(d);
    const char4 a = *((const char4 *) &q.x);
    const char4 b = *((const char4 *) &q.y);
    v[0] = __hmul2(make_half2(a.x, a.y), d2);
    v[1] = __hmul2(make_half2(a.z, a.w), d2);
    v[2] = __hmul2(make_half2(b.x, b.y), d2);
    v[3] = __hmul2(make_half2(b.z, b.w), d2);
}

// Each lane scores eight keys. A negative group denotes padding in the last tile.
static __device__ __forceinline__ int4 fattn_r4_group_mask(const char * row, const int * groups, int first) {
    auto visible = [&](int i) {
        const int pos = groups[i];
        return pos < 0 ? 0 : (((const uint8_t *) row)[pos/8] >> (pos%8)) & 15;
    };
    return make_int4(visible(first) | (visible(first + 1) << 4), 0, 0, 0);
}

template <int NW, bool use_mask, bool q8, int V_MODE = 0, bool reuse_lds = false, bool wave_phases = false, bool sparse = false, bool packed = false>
__launch_bounds__(NW*WARP_SIZE, 1)
static __global__ void fattn_rdna4_d256(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const char * __restrict__ mask, const int2 * __restrict__ KV_bounds, float * __restrict__ dst,
        const float scale_log2, const int ne01, const int ne02, const int ne11, const int gqa_ratio,
        const int nb01, const int nb02, const int64_t nb03,
        const int nb11, const int nb12, const int64_t nb13,
        const int nb21, const int nb22, const int64_t nb23,
        const int nb31, const int64_t nb33, const int hp_log2, const int grid_mode, const int * __restrict__ lists) {
#ifdef FATTN_RDNA4_AVAILABLE
    using namespace fattn_r4;
    typedef fattn_r4_half8  half8;
    typedef fattn_r4_float8 float8;

    const int lane = threadIdx.x;
    const int w    = threadIdx.y;
    const int rg   = w >> 1;      // row group of 16 tokens
    const int c    = w & 1;       // KV half of S and DV half of O
    const int h    = lane >> 4;
    const int lq   = lane & 15;

    // A block covers 2^hp_log2 Q heads that share one KV head, each with rgh row groups of tokens: the K/V tiles in SRAM
    // serve all of them. Every token goes through the same steps as with one head per block.
    const int rgh  = (NW/2) >> hp_log2;
    const int hb   = rg / rgh;
    const int rt   = rg - hb*rgh;
    const int groups = gqa_ratio >> hp_log2;
    const uint64_t linear = uint64_t(blockIdx.y)*gridDim.x + blockIdx.x;
    const int head_block = grid_mode == 2 ? int((linear/(uint64_t(gridDim.x)*groups))*groups + linear%groups) : int(blockIdx.y);
    const int tile_asc = grid_mode == 2 ? int((linear/groups)%gridDim.x) : int(blockIdx.x);
    const int tile = grid_mode ? int(gridDim.x) - 1 - tile_asc : tile_asc;
    const int head = (head_block << hp_log2) + hb;
    const int seq  = blockIdx.z;
    const int kvh  = head / gqa_ratio;
    const int tq   = tile*16*rgh + rt*16 + lq;   // token of the Q/S/O column held by this lane
    const bool tq_ok = tq < ne01;

    extern __shared__ __align__(16) char fattn_r4_smem[];
    half  * sK  = (half  *)  fattn_r4_smem;
    half  * sVT = (half  *) (fattn_r4_smem + (reuse_lds ? 0 : K_BYTES));
    float * sS  = (float *) (fattn_r4_smem + (reuse_lds ? BC*D*2 : K_BYTES + VT_BYTES));
    unsigned * pair_flags = (unsigned *) (sS + NW*256);
    if constexpr (wave_phases) {
        if (lane == 0) {
            pair_flags[w] = 0;
        }
        fattn_r4_lds_barrier();
    }

    // Q^T as B operand: lane holds token tq, head dims [16 k + 8 h, 16 k + 8 h + 8).
    half8 qb[D/16];
    {
        const float * Qp = (const float *) (Q + seq*nb03 + int64_t(head)*nb02 + int64_t(tq_ok ? tq : 0)*nb01);
#pragma unroll
        for (int k = 0; k < D/16; ++k) {
            const float4 a = *(const float4 *) (Qp + 16*k + 8*h);
            const float4 b = *(const float4 *) (Qp + 16*k + 8*h + 4);
            const float s = tq_ok ? scale_log2 : 0.0f;
            qb[k][0] = (_Float16) (a.x*s); qb[k][1] = (_Float16) (a.y*s); qb[k][2] = (_Float16) (a.z*s); qb[k][3] = (_Float16) (a.w*s);
            qb[k][4] = (_Float16) (b.x*s); qb[k][5] = (_Float16) (b.y*s); qb[k][6] = (_Float16) (b.z*s); qb[k][7] = (_Float16) (b.w*s);
        }
    }

    const char * Kh = K + seq*nb13 + int64_t(kvh)*nb12;
    const char * Vh = V + seq*nb23 + int64_t(kvh)*nb22;
    const char * mrow = use_mask ? mask + seq*nb33 + int64_t(tq_ok ? tq : 0)*nb31 : nullptr;

    // KV rows [0, kv_end) are processed, the mask is added for rows >= kv_nm.
    int kv_end = ne11;
    int kv_nm  = 0;
    const int * list = nullptr;
    if constexpr (sparse) {
        const int steps = ne11/(packed ? 4 : BC);
        list = lists + (size_t(seq)*gridDim.x + tile)*(steps + (packed ? 8 : 1));
        kv_end = list[steps];
    } else if (use_mask) {
        const int2 b = KV_bounds[seq*gridDim.x + tile];
        kv_end = min(b.x*KV_MAX_STEP, ne11);
        kv_nm  = min(b.y*KV_MAX_STEP, kv_end);
    }

    auto kv_offset = [&](int pos) { return sparse && !packed ? list[pos/BC] : pos; };

    // Register staging of the next K/V tile.
    // K: 32/NW chunks of 16 bytes per thread, rows tid/32 + NW i, head dims [8 (tid%32), 8 (tid%32) + 8).
    // V: rows 2 lq and 2 lq + 1, head dim chunks (32/NW) w + h (+ 2 for NW == 8): half waves 8 dims apart, no bank conflicts.
    // The mask is loaded first: waits on the load counter are in order.
    static_assert(NW == 8 || NW == 16, "bad NW");
    const int tid = w*WARP_SIZE + lane;
    const int vcA = (32/NW)*w + h;
    const int vcB = vcA + 2;
    const int krow = tid >> 5;
    const int kcol = tid & 31;
    struct stage {
        int4 m;
        int4 k0, k1, k2, k3;
        int4 v0, v1, v2, v3;
        // q8: the 8 quants and the scale of each chunk, dequantized into k0..v3 right before the SRAM store
        int2 kq[4], vq[4];
        half kd[4], vd[4];
    };
    auto load_mask = [&](stage & st, const int kv0) {
        st.m = *(const int4 *) (mrow + int64_t(kv0 + 16*c + 8*h)*sizeof(half));
    };
    auto load_tile = [&](stage & st, const int kv0, auto with_mask) {
        int ka = kv0 + krow;
        int kb = ka + NW;
        int va = kv0 + 2*lq;
        if constexpr (packed) {
            // Assemble a 32-row WMMA tile from eight live groups of four consecutive cells.
            const int * rows = list + kv0/4;
            st.m = fattn_r4_group_mask(mrow, rows, 4*c + 2*h);
            ka = max(0, rows[krow/4]) + krow%4;
            kb = max(0, rows[krow/4+4]) + krow%4;
            va = max(0, rows[lq/2]) + 2*(lq%2);
        } else if constexpr (decltype(with_mask)::value) {
            load_mask(st, kv0);
        }
        if constexpr (q8) {
            // chunk of 8 values c: q8_0 block c/4, quants at byte 2 + 8 (c % 4) (2 byte aligned loads)
            const char * k0 = Kh + 34*(kcol >> 2);
            const int ko = 2 + 8*(kcol & 3);
#pragma unroll
            for (int i = 0; i < (NW == 8 ? 4 : 2); ++i) {
                const char * kr = k0 + int64_t(packed && i == 1 ? kb : ka + NW*i)*nb11;
                st.kd[i] = *(const half *) kr;
                st.kq[i] = *(const int2 *) (kr + ko);
            }
            const char * v0 = Vh + int64_t(va)*nb21;
#pragma unroll
            for (int i = 0; i < (NW == 8 ? 4 : 2); ++i) {
                const int vc = i < 2 ? vcA : vcB;
                const char * vr = v0 + (i & 1)*int64_t(nb21) + 34*(vc >> 2);
                st.vd[i] = *(const half *) vr;
                st.vq[i] = *(const int2 *) (vr + 2 + 8*(vc & 3));
            }
            return;
        }
        const char * k0 = Kh + int64_t(ka)*nb11 + kcol*16;
        st.k0 = *(const int4 *) (k0);
        st.k1 = *(const int4 *) (Kh + int64_t(kb)*nb11 + kcol*16);
        if constexpr (NW == 8) {
            st.k2 = *(const int4 *) (k0 + 16*int64_t(nb11));
            st.k3 = *(const int4 *) (k0 + 24*int64_t(nb11));
        }
        if constexpr (V_MODE == 1) {
            int4 * vv[4] = {&st.v0, &st.v1, &st.v2, &st.v3};
#pragma unroll
            for (int i = 0; i < 32/NW; ++i) {
                *vv[i] = *(const int4 *) (Vh + int64_t(kv0)*D*2 + (tid + i*NW*WARP_SIZE)*16);
            }
        } else if constexpr (V_MODE == 2) {
            int4 * vv[4] = {&st.v0, &st.v1, &st.v2, &st.v3};
#pragma unroll
            for (int i = 0; i < 32/NW; ++i) {
                const int subtile = w*(32/NW) + i;
                const char * vp = Vh + int64_t(kv0 + 8*(subtile/8) + lane/4)*nb21 + (32*(subtile%8) + 8*(lane%4))*2;
                const fattn_r4_short8 v = __builtin_amdgcn_global_load_tr_b128_v8i16((fattn_r4_short8 *) vp);
                *vv[i] = *(const int4 *) &v;
            }
        } else {
            const char * v0 = Vh + int64_t(va)*nb21;
            st.v0 = *(const int4 *) (v0        + vcA*16);
            st.v1 = *(const int4 *) (v0 + nb21 + vcA*16);
            if constexpr (NW == 8) {
                st.v2 = *(const int4 *) (v0        + vcB*16);
                st.v3 = *(const int4 *) (v0 + nb21 + vcB*16);
            }
        }
    };

    float8 O[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            O[dt][i] = 0.0f;
        }
    }
    float m = -1e30f;
    float l = 0.0f;

    auto store_v = [&](const stage & st) {
        if constexpr (V_MODE == 1) {
            const int4 vv[4] = {st.v0, st.v1, st.v2, st.v3};
#pragma unroll
            for (int i = 0; i < 32/NW; ++i) {
                const int chunk = tid + i*NW*WARP_SIZE;
                *(int4 *) (sVT + fattn_r4_v_offset<reuse_lds>(chunk/4, 8*(chunk%4))) = vv[i];
            }
        } else if constexpr (V_MODE == 2) {
            const int4 vv[4] = {st.v0, st.v1, st.v2, st.v3};
#pragma unroll
            for (int i = 0; i < 32/NW; ++i) {
                const int subtile = w*(32/NW) + i;
                const uint16_t * v = (const uint16_t *) &vv[i];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int dim = 32*(subtile%8) + 8*e + lane%8;
                    const int row = 8*(subtile/8) + 2*(lane/8);
                    *(uint32_t *) (sVT + fattn_r4_v_offset<reuse_lds>(dim, row)) = uint32_t(v[e]) | (uint32_t(v[e + 4]) << 16);
                }
            }
        } else {
            const uint32_t a0[4] = {uint32_t(st.v0.x), uint32_t(st.v0.y), uint32_t(st.v0.z), uint32_t(st.v0.w)};
            const uint32_t a1[4] = {uint32_t(st.v1.x), uint32_t(st.v1.y), uint32_t(st.v1.z), uint32_t(st.v1.w)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                *(uint32_t *) (sVT + fattn_r4_v_offset<reuse_lds>(8*vcA + 2*j,     2*lq)) = (a0[j] & 0xFFFFu) | (a1[j] << 16);
                *(uint32_t *) (sVT + fattn_r4_v_offset<reuse_lds>(8*vcA + 2*j + 1, 2*lq)) = (a0[j] >> 16) | (a1[j] & 0xFFFF0000u);
            }
            if constexpr (NW == 8) {
                const uint32_t b0[4] = {uint32_t(st.v2.x), uint32_t(st.v2.y), uint32_t(st.v2.z), uint32_t(st.v2.w)};
                const uint32_t b1[4] = {uint32_t(st.v3.x), uint32_t(st.v3.y), uint32_t(st.v3.z), uint32_t(st.v3.w)};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    *(uint32_t *) (sVT + fattn_r4_v_offset<reuse_lds>(8*vcB + 2*j,     2*lq)) = (b0[j] & 0xFFFFu) | (b1[j] << 16);
                    *(uint32_t *) (sVT + fattn_r4_v_offset<reuse_lds>(8*vcB + 2*j + 1, 2*lq)) = (b0[j] >> 16) | (b1[j] & 0xFFFF0000u);
                }
            }
        }
    };

    auto step = [&](stage & st, const int kv0, auto with_mask) {
        constexpr bool M = decltype(with_mask)::value;
        fattn_r4_lds_barrier(); // previous step is done with K, V^T and S in SRAM

        if constexpr (q8) {
            int4 * kk[4] = {&st.k0, &st.k1, &st.k2, &st.k3};
            int4 * vv[4] = {&st.v0, &st.v1, &st.v2, &st.v3};
#pragma unroll
            for (int i = 0; i < (NW == 8 ? 4 : 2); ++i) {
                fattn_r4d_dequant8(st.kq[i], st.kd[i], (half2 *) kk[i]);
                fattn_r4d_dequant8(st.vq[i], st.vd[i], (half2 *) vv[i]);
            }
        }
        {
            *(int4 *) (sK + fattn_r4_k_offset<reuse_lds>(krow, kcol*8)) = st.k0;
            *(int4 *) (sK + fattn_r4_k_offset<reuse_lds>(krow + NW, kcol*8)) = st.k1;
            if constexpr (NW == 8) {
                *(int4 *) (sK + fattn_r4_k_offset<reuse_lds>(krow + 16, kcol*8)) = st.k2;
                *(int4 *) (sK + fattn_r4_k_offset<reuse_lds>(krow + 24, kcol*8)) = st.k3;
            }
        }
        if constexpr (!reuse_lds) {
            store_v(st);
        }
        fattn_r4_lds_barrier();

        const int4 mcur = st.m;
        if constexpr (!reuse_lds) {
            if ((!wave_phases || w >= NW/2) && kv0 + BC < kv_end) {
                load_tile(st, kv_offset(kv0 + BC), with_mask);
            }
        }

        // S^T for KV rows [16 c, 16 c + 16): lane holds token tq, KV rows 16 c + 8 h + i.
        // Two accumulators (even/odd head dim blocks) halve the chain of dependent WMMAs.
        float8 s;
        float8 s1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i]  = 0.0f;
            s1[i] = 0.0f;
        }
        {
            // SRAM reads one pair of head dim blocks ahead of the WMMAs.
            half8 a0n = *(const half8 *) (sK + fattn_r4_k_offset<reuse_lds>(16*c + lq, 8*h));
            half8 a1n = *(const half8 *) (sK + fattn_r4_k_offset<reuse_lds>(16*c + lq, 16 + 8*h));
#pragma unroll
            for (int k = 0; k < D/16; k += 2) {
                const half8 a0 = a0n;
                const half8 a1 = a1n;
                if (k + 2 < D/16) {
                    a0n = *(const half8 *) (sK + fattn_r4_k_offset<reuse_lds>(16*c + lq, 16*k + 32 + 8*h));
                    a1n = *(const half8 *) (sK + fattn_r4_k_offset<reuse_lds>(16*c + lq, 16*k + 48 + 8*h));
                }
                s  = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, qb[k],     s);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, qb[k + 1], s1);
            }
            __builtin_amdgcn_sched_group_barrier(0x100, 4, 0); // DS read
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                __builtin_amdgcn_sched_group_barrier(0x008, 2, 0); // WMMA
                __builtin_amdgcn_sched_group_barrier(0x100, 2, 0); // DS read
            }
            __builtin_amdgcn_sched_group_barrier(0x008, 4, 0); // WMMA
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] += s1[i];
        }
        if constexpr (reuse_lds) {
            fattn_r4_lds_barrier();
            store_v(st);
        }
        if constexpr (reuse_lds || wave_phases) {
            if ((reuse_lds || w < NW/2) && kv0 + BC < kv_end) {
                load_tile(st, kv_offset(kv0 + BC), with_mask);
            }
        }
        if constexpr (M) {
            const half8 mk = *(const half8 *) &mcur;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float bias = packed ? (mcur.x & (1 << i) ? 0.0f : -INFINITY) : 1.4426950408889634f*float(mk[i]);
                s[i] += bias;
            }
        }

        float * sSw = sS + w*256;
        *(float4 *) (sSw +      4*lane) = make_float4(s[0], s[1], s[2], s[3]);
        *(float4 *) (sSw + 128 + 4*lane) = make_float4(s[4], s[5], s[6], s[7]);
        if constexpr (wave_phases) {
            fattn_r4_pair_barrier(pair_flags, w, lane, unsigned(kv0/BC + 1));
        } else {
            fattn_r4_lds_barrier();
        }
        float8 sp;
        {
            const float * sSp = sS + (w ^ 1)*256;
            const float4 a = *(const float4 *) (sSp +       4*lane);
            const float4 b = *(const float4 *) (sSp + 128 + 4*lane);
            sp[0] = a.x; sp[1] = a.y; sp[2] = a.z; sp[3] = a.w;
            sp[4] = b.x; sp[5] = b.y; sp[6] = b.z; sp[7] = b.w;
        }

        float mx = s[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            mx = fmaxf(mx, s[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            mx = fmaxf(mx, sp[i]);
        }
        mx = fmaxf(mx, fattn_r4_xor16(mx));
        // Lazy rescaling: the reference maximum only moves when the row maximum exceeds it by more than 2^8,
        // P <= 256 stays exact enough in f16 and the result does not depend on the reference.
        const bool  grow  = mx > m + 8.0f;
        const float m_new = grow ? mx : m;
        const float alpha = __builtin_amdgcn_exp2f(m - m_new);
        m = m_new;
        const bool rescale = __builtin_amdgcn_ballot_w32(grow) != 0;

        half8 p_own;
        half8 p_oth;
        float ls = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float po = __builtin_amdgcn_exp2f(s[i]  - m_new);
            const float pp = __builtin_amdgcn_exp2f(sp[i] - m_new);
            ls += po + pp;
            p_own[i] = (_Float16) po;
            p_oth[i] = (_Float16) pp;
        }
        ls += fattn_r4_xor16(ls);
        l = l*alpha + ls;

        const half8 b0 = c == 0 ? p_own : p_oth; // KV rows [0, 16)
        const half8 b1 = c == 0 ? p_oth : p_own; // KV rows [16, 32)

        if (rescale) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    O[dt][i] *= alpha;
                }
            }
        }
        {
            // SRAM reads of V^T one head dim tile ahead of the WMMAs.
            half8 a0n = *(const half8 *) (sVT + fattn_r4_v_offset<reuse_lds>(128*c + lq, 8*h));
            half8 a1n = *(const half8 *) (sVT + fattn_r4_v_offset<reuse_lds>(128*c + lq, 16 + 8*h));
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const half8 a0 = a0n;
                const half8 a1 = a1n;
                if (dt + 1 < 8) {
                    a0n = *(const half8 *) (sVT + fattn_r4_v_offset<reuse_lds>(128*c + lq + 16*(dt + 1), 8*h));
                    a1n = *(const half8 *) (sVT + fattn_r4_v_offset<reuse_lds>(128*c + lq + 16*(dt + 1), 16 + 8*h));
                }
                O[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, O[dt]);
                O[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, O[dt]);
            }
            // Reads of tile dt + 1 are issued before the WMMAs of tile dt.
            __builtin_amdgcn_sched_group_barrier(0x100, 4, 1); // DS read
#pragma unroll
            for (int dt = 0; dt < 6; ++dt) {
                __builtin_amdgcn_sched_group_barrier(0x008, 2, 1); // WMMA
                __builtin_amdgcn_sched_group_barrier(0x100, 2, 1); // DS read
            }
            __builtin_amdgcn_sched_group_barrier(0x008, 4, 1); // WMMA
        }
    };

    stage sa;
    sa.m = make_int4(0, 0, 0, 0);
    // KV rows below kv_nm: the mask is 0 for all tokens of the block and is neither loaded nor added.
    const std::bool_constant<false> no_mask;
    const std::bool_constant<use_mask> yes_mask;
    int kv0 = 0;
    if (kv_end > 0) {
        if (kv_nm > 0) {
            load_tile(sa, 0, no_mask);
        } else {
            load_tile(sa, kv_offset(0), yes_mask);
        }
    }
    for (; kv0 + BC < kv_nm; kv0 += BC) {
        step(sa, kv0, no_mask);
    }
    if constexpr (use_mask) {
        // Last step without the mask prefetches the first tile with it.
        if (kv0 < kv_nm) {
            if (kv0 + BC < kv_end) {
                load_mask(sa, kv0 + BC);
            }
            step(sa, kv0, no_mask);
            kv0 += BC;
        }
    }
    for (; kv0 < kv_end; kv0 += BC) {
        step(sa, kv0, yes_mask);
    }

    if (!tq_ok) {
        return;
    }
    const float inv_l = l > 0.0f ? 1.0f/l : 0.0f;
    float * out = dst + (int64_t(seq)*ne01 + tq)*ne02*D + int64_t(head)*D + 128*c + 8*h;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        *(float4 *) (out + 16*dt)     = make_float4(O[dt][0]*inv_l, O[dt][1]*inv_l, O[dt][2]*inv_l, O[dt][3]*inv_l);
        *(float4 *) (out + 16*dt + 4) = make_float4(O[dt][4]*inv_l, O[dt][5]*inv_l, O[dt][6]*inv_l, O[dt][7]*inv_l);
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, KV_bounds, dst, scale_log2, ne01, ne02, ne11, gqa_ratio, nb01, nb02, nb03,
        nb11, nb12, nb13, nb21, nb22, nb23, nb31, nb33, hp_log2, grid_mode, lists);
    NO_DEVICE_CODE;
#endif // FATTN_RDNA4_AVAILABLE
}

static int fattn_rdna4_min_tokens() {
    static const int v = [] {
        const char * env = getenv("GGML_HIP_FA_D256");
        // Even a short prompt suffix can attend a long KV cache. The generic WMMA
        // kernel accumulates P*V in f16 here and can lose contributions from later keys.
        // Vector/tile decode dispatch is independent of this prefill threshold.
        return env ? std::atoi(env) : 1; // 0 disables, otherwise minimum number of tokens
    }();
    return v;
}

bool ggml_cuda_flash_attn_ext_rdna4_supported(int device, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_RDNA4(cc)) {
        return false;
    }
    const int min_tokens = fattn_rdna4_min_tokens();
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    if (min_tokens <= 0 || Q->ne[1] < min_tokens) {
        return false;
    }
    if (Q->ne[0] != fattn_r4::D || K->ne[0] != fattn_r4::D || V->ne[0] != fattn_r4::D) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->src[5] || ggml_flash_attn_ext_has_bias(dst) || sinks) {
        return false;
    }
    if ((K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0) || (V->type != GGML_TYPE_F16 && V->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (K->ne[1] % fattn_r4::BC != 0 || K->ne[1] != V->ne[1] || Q->ne[2] % K->ne[2] != 0 || K->ne[2] != V->ne[2]) {
        return false;
    }
    if (K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3]) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || Q->nb[1] % 16 || Q->nb[2] % 16 || Q->nb[3] % 16 || (uintptr_t) Q->data % 16) {
        return false;
    }
    if (mask) {
        if (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || (mask->ne[3] != 1 && mask->ne[3] != Q->ne[3]) ||
                mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1] || mask->nb[1] % 16 || (uintptr_t) mask->data % 16) {
            return false;
        }
    }
    // f16 K/V: rows of 16 byte chunks.
    if (K->type == GGML_TYPE_F16 && (K->nb[1] % 16 || K->nb[2] % 16 || K->nb[3] % 16 || (uintptr_t) K->data % 16)) {
        return false;
    }
    if (V->type == GGML_TYPE_F16 && (V->nb[1] % 16 || V->nb[2] % 16 || V->nb[3] % 16 || (uintptr_t) V->data % 16)) {
        return false;
    }
    return true;
#else
    GGML_UNUSED_VARS(device, dst);
    return false;
#endif // defined(GGML_USE_HIP)
}

// GGML_HIP_FA_R4_Q8=1: the prefill kernel reads q8_0 K/V directly (bit-identical). It saves the f16 copy of the KV cache
// (4 KiB of VRAM per context cell at D=256 with 4 KV heads) but the in-kernel dequantization makes FA 3-5% slower at 32k-64k.
bool ggml_cuda_flash_attn_ext_rdna4_reads_q8(int device, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    static const bool enabled = [] { const char * e = getenv("GGML_HIP_FA_R4_Q8"); return e && std::atoi(e) != 0; }();
    if (!enabled || !ggml_cuda_flash_attn_ext_rdna4_supported(device, dst)) {
        return false;
    }
    // q8_0 rows: the scales are read as 2 byte values, the quants as 8 byte (2 byte aligned) values.
    for (const ggml_tensor * T : {dst->src[1], dst->src[2]}) {
        if (T->type != GGML_TYPE_Q8_0 || T->nb[0] != ggml_type_size(T->type) || T->nb[1] % 2 || T->nb[2] % 2 || T->nb[3] % 2 ||
                (uintptr_t) T->data % 2 || T->nb[1] > INT_MAX || T->nb[2] > INT_MAX) {
            return false;
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(device, dst);
    return false;
#endif // defined(GGML_USE_HIP)
}

// Converts a quantized K or V into the f16 buffer reserved after dst (same as launch_fattn).
static const char * fattn_rdna4_to_f16(const ggml_tensor * T, half * T_f16, size_t & nb1, size_t & nb2, size_t & nb3, cudaStream_t stream) {
    const size_t bs = ggml_blck_size(T->type);
    const size_t ts = ggml_type_size(T->type);
    if (ggml_is_contiguously_allocated(T)) {
        to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(T->type);
        to_fp16(T->data, T_f16, ggml_nelements(T), stream);
        nb1 = nb1*bs*sizeof(half)/ts;
        nb2 = nb2*bs*sizeof(half)/ts;
        nb3 = nb3*bs*sizeof(half)/ts;
    } else {
        GGML_ASSERT(T->nb[0] == ts);
        to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(T->type);
        to_fp16(T->data, T_f16, T->ne[0], T->ne[1], T->ne[2], T->ne[3], nb1/ts, nb2/ts, nb3/ts, stream);
        nb1 = T->ne[0]*sizeof(half);
        nb2 = T->ne[1]*nb1;
        nb3 = T->ne[2]*nb2;
    }
    return (const char *) T_f16;
}

// Convert each 32x32 q8 tile directly into the existing F16 scratch in V-transposed order.
static __global__ void fattn_rdna4_v_to_f16_transposed(
        const char * __restrict__ src, half * __restrict__ dst, const int nkv, const int nheads,
        const size_t nb1, const size_t nb2, const size_t nb3) {
    __shared__ half tile[32][33];
    const int row = threadIdx.x/4;
    const int col = 8*(threadIdx.x%4);
    const int kv0 = 32*blockIdx.x;
    const int dim0 = 32*blockIdx.y;
    const int head = blockIdx.z%nheads;
    const int seq = blockIdx.z/nheads;
    const char * b = src + seq*nb3 + head*nb2 + (kv0 + row)*nb1 + blockIdx.y*sizeof(block_q8_0);
    half2 values[4];
    fattn_r4d_dequant8(*(const int2 *) (b + sizeof(half) + col), *(const half *) b, values);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        tile[row][col + 2*i] = __low2half(values[i]);
        tile[row][col + 2*i + 1] = __high2half(values[i]);
    }
    __syncthreads();
    const int od = threadIdx.x/4;
    const int ok = 8*(threadIdx.x%4);
    fattn_r4_half8 out;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = (_Float16) tile[ok + i][od];
    }
    const size_t offset = (size_t(seq)*nheads + head)*nkv*fattn_r4::D + size_t(kv0)*fattn_r4::D + (dim0 + od)*32 + ok;
    *(int4 *) (dst + offset) = *(const int4 *) &out;
}

void ggml_cuda_flash_attn_ext_rdna4(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool packed) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    cudaStream_t stream = ctx.stream();

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    const bool q8 = ggml_cuda_flash_attn_ext_rdna4_reads_q8(ctx.device, dst);
    static const int nw = fattn_r4_env("GGML_HIP_FA_R4_NW", 16) == 8 ? 8 : 16;
    static const int requested_variant = fattn_r4_env("GGML_HIP_FA_R4_VARIANT", 0);
    static const int grid_mode = std::max(0, std::min(2, fattn_r4_env("GGML_HIP_FA_R4_GRID", 0)));
    int variant = !q8 && nw == 16 && requested_variant >= 1 && requested_variant <= 4 ? requested_variant : 0;
    if (variant == 1 && (V->type != GGML_TYPE_Q8_0 || V_is_K_view || V->nb[0] != sizeof(block_q8_0) || V->ne[2] > 65535/V->ne[3])) {
        variant = 0;
    }
    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra = ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, !q8, !q8);

    const char * K_data = (const char *) K->data;
    size_t nb11 = K->nb[1], nb12 = K->nb[2], nb13 = K->nb[3];
    if (K->type != GGML_TYPE_F16 && !q8) {
        GGML_ASSERT(f16_extra.K != 0);
        K_data = fattn_rdna4_to_f16(K, (half *) f16_extra.K, nb11, nb12, nb13, stream);
    }
    const char * V_data = (const char *) V->data;
    size_t nb21 = V->nb[1], nb22 = V->nb[2], nb23 = V->nb[3];
    if (V->type != GGML_TYPE_F16 && !q8) {
        if (V_is_K_view) {
            V_data = K_data;
            nb21 = nb11; nb22 = nb12; nb23 = nb13;
        } else if (variant == 1) {
            GGML_ASSERT(f16_extra.V != 0);
            fattn_rdna4_v_to_f16_transposed<<<dim3(V->ne[1]/32, fattn_r4::D/32, V->ne[2]*V->ne[3]), 128, 0, stream>>>(
                    (const char *) V->data, (half *) f16_extra.V, V->ne[1], V->ne[2], V->nb[1], V->nb[2], V->nb[3]);
            CUDA_CHECK(cudaGetLastError());
            V_data = (const char *) f16_extra.V;
            nb21 = fattn_r4::D*sizeof(half);
            nb22 = V->ne[1]*nb21;
            nb23 = V->ne[2]*nb22;
        } else {
            GGML_ASSERT(f16_extra.V != 0);
            V_data = fattn_rdna4_to_f16(V, (half *) f16_extra.V, nb21, nb22, nb23, stream);
        }
    }

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int ne01   = Q->ne[1];
    const int ne02   = Q->ne[2];
    const int ne03   = Q->ne[3];
    const int ne11   = K->ne[1];
    // 16 waves (128 tokens) per block halve the K/V traffic per FLOP; GGML_HIP_FA_R4_NW=8 selects 64 tokens.
    // Q heads per block: the largest power of 2 that divides the GQA ratio and fits the nw/2 row groups, so that each
    // K/V tile loaded into SRAM serves several heads (GGML_HIP_FA_R4_HP=1 keeps one head per block)
    static const int hp_max = [] { const char * e = getenv("GGML_HIP_FA_R4_HP"); return e ? std::max(1, std::atoi(e)) : 64; }();
    const int gqa = ne02 / K->ne[2];
    int hp_log2 = 0;
    while ((2 << hp_log2) <= std::min(nw/2, hp_max) && gqa % (2 << hp_log2) == 0) {
        hp_log2++;
    }
    const int nq     = fattn_r4::nq(nw) >> hp_log2; // tokens per tile
    const int ntiles = (ne01 + nq - 1)/nq;

    const int     nb31 = packed ? ne11/8 : mask ? mask->nb[1] : 0;
    const int64_t nb33 = mask && mask->ne[3] > 1 ? mask->nb[3] : 0;

    // The bounds depend only on the mask and the tiling: the attention layers of a graph share them.
    static const bool bounds_cache = [] { const char * e = getenv("GGML_HIP_FA_BOUNDS_CACHE"); return !e || std::atoi(e) != 0; }();
    ggml_cuda_pool_alloc<int2> KV_bounds_pool(ctx.pool());
    const int2 * KV_bounds = nullptr;
    static const bool skip_masked = fattn_r4_env("GGML_HIP_FA_R4_SPARSE", 1) != 0;
    const int budget = ggml_get_op_params_i32(dst, 4);
    const bool sparse = skip_masked && mask && nq == 16 && nw == 16 && (!q8 || packed) && !variant &&
            budget > 0 && ne11 >= 8LL*budget && ne11 >= 16384 && ntiles <= 65535 && ne03 <= 65535 &&
            int64_t(ntiles)*ne03 <= INT_MAX;
    ggml_cuda_pool_alloc<uint8_t> flags(ctx.pool());
    ggml_cuda_pool_alloc<int> indices(ctx.pool());
    int * lists = nullptr;
    GGML_ASSERT(!packed || sparse);
    if (packed) {
        GGML_ASSERT(ne03 == 1);
        const int steps = ne11/fattn_r4::BC;
        lists = fattn_r4_qsa_workspace(mask, size_t(ne01)*steps, size_t(ntiles)*8*(steps + 1));
        fattn_r4_qsa_lists<<<ntiles, 8*WARP_SIZE, 0, stream>>>((const uint32_t *) mask->data, lists, ne01, steps);
        CUDA_CHECK(cudaGetLastError());
    } else if (sparse) {
        const int steps = ne11/fattn_r4::BC;
        const int n = ntiles*ne03;
        flags.alloc(size_t(n)*steps);
        lists = indices.alloc(size_t(n)*(steps + 1));
        fattn_r4_mark_tiles<<<dim3((steps + 63)/64, ntiles, ne03), 256, 0, stream>>>(
                (const char *) mask->data, flags.get(), ne01, steps, nb31, nb33);
        CUDA_CHECK(cudaGetLastError());
        fattn_r4_pack_tiles<<<n, WARP_SIZE, 0, stream>>>(flags.get(), lists, steps);
        CUDA_CHECK(cudaGetLastError());
    } else if (mask) {
        const int nchunks = (ne11 + fattn_r4::KV_MAX_STEP - 1)/fattn_r4::KV_MAX_STEP;
        const int n = ntiles*ne03;
        const int64_t key[6] = {ne01, ne11, nq, ne03, nb31, nb33};
        auto & cache = ctx.fa_bounds_cache;
        const int slot = bounds_cache ? cache.find((const char *) mask->data, key) : -1;
        if (slot >= 0) {
            KV_bounds = (const int2 *) cache.data[slot];
        } else {
            int2 * out = bounds_cache && size_t(n) <= ggml_hip_fa_bounds_cache::capacity ?
                cache.acquire((const char *) mask->data, ggml_nbytes(mask), key, stream) : nullptr;
            if (!out) {
                out = KV_bounds_pool.alloc(n);
            }
            fattn_rdna4_kv_bounds_init<<<(n + 255)/256, 256, 0, stream>>>(out, n, nchunks);
            fattn_rdna4_kv_bounds<<<dim3(ntiles, nchunks, ne03), fattn_r4::KV_MAX_STEP, 0, stream>>>(
                (const char *) mask->data, out, ne01, ne11, nb31, nb33, nq);
            CUDA_CHECK(cudaGetLastError());
            KV_bounds = out;
        }
    }

    const dim3 grid(ntiles, ne02 >> hp_log2, ne03);
    const dim3 block(WARP_SIZE, nw);
    const float scale_log2 = scale*1.4426950408889634f;
    const int gqa_ratio = ne02 / K->ne[2];
#define FATTN_R4_ARGS \
            (const char *) Q->data, K_data, V_data, mask ? (const char *) mask->data : nullptr, KV_bounds, (float *) dst->data, \
            scale_log2, ne01, ne02, ne11, gqa_ratio, Q->nb[1], Q->nb[2], Q->nb[3], \
            nb11, nb12, nb13, nb21, nb22, nb23, nb31, nb33, hp_log2, grid_mode, lists
#define FATTN_R4_LAUNCH(NW, M) (q8 ? fattn_rdna4_d256<NW, M, true> : fattn_rdna4_d256<NW, M, false>)<<<grid, block, fattn_r4::smem(NW), stream>>>(FATTN_R4_ARGS)
#define FATTN_R4_EXPERIMENT(M, V, R, P) fattn_rdna4_d256<16, M, false, V, R, P><<<grid, block, (R ? 32768 : fattn_r4::smem(16)) + (P ? 16*sizeof(unsigned) : 0), stream>>>(FATTN_R4_ARGS)
#define FATTN_R4_EXPERIMENT_MASK(V, R, P) do { \
        if (mask) { FATTN_R4_EXPERIMENT(true, V, R, P); } \
        else { FATTN_R4_EXPERIMENT(false, V, R, P); } \
    } while (0)
    if (sparse) {
        auto kernel = q8     ? fattn_rdna4_d256<16, true, true,  0, false, false, true, true>
                    : packed ? fattn_rdna4_d256<16, true, false, 0, false, false, true, true>
                             : fattn_rdna4_d256<16, true, false, 0, false, false, true>;
        kernel<<<grid, block, fattn_r4::smem(16), stream>>>(FATTN_R4_ARGS);
    } else if (variant == 1) {
        FATTN_R4_EXPERIMENT_MASK(1, false, false);
    } else if (variant == 2) {
        FATTN_R4_EXPERIMENT_MASK(2, false, false);
    } else if (variant == 3) {
        FATTN_R4_EXPERIMENT_MASK(0, true, false);
    } else if (variant == 4) {
        FATTN_R4_EXPERIMENT_MASK(0, false, true);
    } else if (nw == 16) {
        if (mask) {
            FATTN_R4_LAUNCH(16, true);
        } else {
            FATTN_R4_LAUNCH(16, false);
        }
    } else {
        if (mask) {
            FATTN_R4_LAUNCH(8, true);
        } else {
            FATTN_R4_LAUNCH(8, false);
        }
    }
#undef FATTN_R4_LAUNCH
#undef FATTN_R4_EXPERIMENT
#undef FATTN_R4_EXPERIMENT_MASK
#undef FATTN_R4_ARGS
    CUDA_CHECK(cudaGetLastError());
}

// Decode and MTP verification on RDNA4: DKQ == DV == 256, q8_0 K/V, gqa*ne01 <= 32 columns (Q head x token) per KV head.
// Replaces the tile kernel (3..5 tokens) and the vector kernel (1..2 tokens, Q quantized to q8_1 there).
//
// At long context the tile kernel (K Q^T with v_dot2 from SRAM, V KQ in f16) is ALU/SRAM bound at ~200 GB/s of q8_0 KV.
// Here a block holds all columns of a KV head and a contiguous part of the KV cache (flash decoding, the parts are merged
// by flash_attn_combine_results). The 4 waves use the WMMA scheme of fattn_rdna4_d256: wave (g, c) holds the columns
// [16 g, 16 g + 16), computes S^T for the KV rows [16 c, 16 c + 16) of each step of 32 rows and O^T for the DV rows
// [128 c, 128 c + 128) with f32 accumulators. The q8_0 K/V rows are loaded into registers one step ahead and dequantized
// with the f16 arithmetic of the tile kernel when they are stored into SRAM (bit-identical K/V values); Q is scaled and
// rounded to f16 as in the tile kernel.
namespace fattn_r4d {
constexpr int D         = 256;
constexpr int BC        = 32;         // KV rows per step
constexpr int NW        = 4;
constexpr int K_STRIDE  = D + 8;      // halfs per K row in SRAM
constexpr int VT_STRIDE = BC + 8;     // halfs per transposed V row in SRAM
constexpr int K_BYTES   = BC*K_STRIDE*2;
constexpr int VT_BYTES  = D*VT_STRIDE*2;
constexpr int SMEM      = K_BYTES + VT_BYTES + NW*256*4;
constexpr int QB        = 34;         // bytes per q8_0 block
// 6 or 8 waves: 48 or 64 Q columns per KV head (5..8 token verify batches); the first NW waves load K/V
constexpr int smem(const int nwd) { return K_BYTES + VT_BYTES + nwd*256*4; }
}


// One wave per split. Keep all four cells whenever any query sees a cell in that group.
// Store the offsets in increasing order and pad the last WMMA tile with masked groups.
static __global__ void fattn_r4_dec_lists(const uint32_t * mask, int * lists, int steps, int nq) {
#ifdef FATTN_RDNA4_AVAILABLE
    const int lane = threadIdx.x;
    const int s0 = int(int64_t(blockIdx.x    )*steps/gridDim.x);
    const int s1 = int(int64_t(blockIdx.x + 1)*steps/gridDim.x);
    int * list = lists + size_t(s0)*8 + blockIdx.x;
    int count = 0;
    for (int j = s0; j < s1; j += 4) {
        const int word = j + lane/8;
        uint32_t live = 0;
        if (word < s1) {
            for (int i = 0; i < nq; ++i) {
                live |= mask[size_t(i)*steps + word];
            }
        }
        const bool keep = (live >> (4*(lane%8))) & 15u;
        const uint32_t ballot = __builtin_amdgcn_ballot_w32(keep);
        if (keep) {
            list[1 + count + __popc(ballot & ((1u << lane) - 1))] = word*32 + 4*(lane%8);
        }
        count += __popc(ballot);
    }
    const int padded = (count + 7) & ~7;
    if (count + lane < padded) {
        list[1 + count + lane] = -1;
    }
    if (!lane) {
        list[0] = padded/8;
    }
#else
    GGML_UNUSED_VARS(mask, lists, steps, nq);
    NO_DEVICE_CODE;
#endif
}

template <int NWD, bool group_v_loads = false, bool split_queries = false, bool sparse_tiles = false, bool packed = false>
__launch_bounds__(NWD*WARP_SIZE, 1)
static __global__ void fattn_rdna4_dec_q8(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const char * __restrict__ mask, float * __restrict__ dst, float2 * __restrict__ dst_meta,
        const float scale, const int ne01, const int ne02, const int gqa, const int nsteps,
        const int nb01, const int nb02, const int64_t nb03,
        const int nb11, const int nb12, const int64_t nb13,
        const int nb21, const int nb22, const int64_t nb23,
        const int nb31, const int64_t nb33, const int * lists) {
#ifdef FATTN_RDNA4_AVAILABLE
    using namespace fattn_r4d;
    typedef fattn_r4_half8  half8;
    typedef fattn_r4_float8 float8;

    const int lane = threadIdx.x;
    const int w    = threadIdx.y;
    const int g    = w >> 1;      // group of 16 columns
    const int c    = w & 1;       // KV half of S and DV half of O
    const bool loader = NWD == NW || w < NW; // waves that load and store K/V
    const int h    = lane >> 4;
    const int lq   = lane & 15;
    const int tid  = w*WARP_SIZE + lane;
    // The KV heads of a part are neighbors in the grid: a K/V row holds all KV heads, blocks that run at the same time
    // share its cache lines and DRAM pages.
    const int kvh  = blockIdx.x;
    const int part = blockIdx.y;
    const int np   = gridDim.y;
    // A single-sequence prefill suffix can span multiple groups of Q columns per KV head.
    const int seq  = split_queries ? 0 : blockIdx.z;

    // Column of the Q/S/O values held by this lane: Q head kvh*gqa + jh, token jt.
    const int  jc   = (split_queries ? int(blockIdx.z)*(8*NWD) : 0) + 16*g + lq;
    const int  jh   = jc / ne01;
    const int  jt   = jc - jh*ne01;
    const bool j_ok = jh < gqa;
    const int  head = kvh*gqa + (j_ok ? jh : 0);

    extern __shared__ __align__(16) char fattn_r4_smem[];
    half  * sK  = (half  *)  fattn_r4_smem;
    half  * sVT = (half  *) (fattn_r4_smem + K_BYTES);
    float * sS  = (float *) (fattn_r4_smem + K_BYTES + VT_BYTES);

    // Q^T as B operand: lane holds column jc, head dims [16 k + 8 h, 16 k + 8 h + 8).
    half8 qb[D/16];
    {
        const float * Qp = (const float *) (Q + seq*nb03 + int64_t(head)*nb02 + int64_t(jt)*nb01);
        const float s = j_ok ? scale : 0.0f;
#pragma unroll
        for (int k = 0; k < D/16; ++k) {
            const float4 a = *(const float4 *) (Qp + 16*k + 8*h);
            const float4 b = *(const float4 *) (Qp + 16*k + 8*h + 4);
            qb[k][0] = (_Float16) (a.x*s); qb[k][1] = (_Float16) (a.y*s); qb[k][2] = (_Float16) (a.z*s); qb[k][3] = (_Float16) (a.w*s);
            qb[k][4] = (_Float16) (b.x*s); qb[k][5] = (_Float16) (b.y*s); qb[k][6] = (_Float16) (b.z*s); qb[k][7] = (_Float16) (b.w*s);
        }
    }

    const char * Kh   = K + seq*nb13 + int64_t(kvh)*nb12;
    const char * Vh   = V + seq*nb23 + int64_t(kvh)*nb22;
    const char * mrow = mask + seq*nb33 + int64_t(jt)*nb31;

    // Register staging of the next K/V tile as q8_0 (the rows are only 2 byte aligned, RDNA4 handles unaligned loads):
    // K: rows (tid >> 4) + 8 i, head dims [16 lq, 16 lq + 16): scale and 16 quants.
    // V: scale and 8 quants at the same head dimension of two adjacent rows.
    const int krow = tid >> 4;
    const int kd_o = (lq >> 1)*QB;
    const int kq_o = kd_o + 2 + 16*(lq & 1);
    struct stage {
        int4 m;
        int4 kq[4];
        half kd[4];
        int2 vq0[4];
        int2 vq1[4];
        half vd0[4];
        half vd1[4];
    };
    // In long five-token verification batches, four neighboring lanes load the
    // four 8-value slices of a q8_0 block from the same pair of V rows.
    const int v_pair = group_v_loads ? lane/4 + 8*(w & 1) : lq;
    auto v_group = [&](int i) {
        return group_v_loads ? lane%4 + 4*(w/2) + 8*i : 8*w + h + 2*i;
    };
    const int s0 = int(int64_t(part    )*nsteps/np);
    const int s1 = int(int64_t(part + 1)*nsteps/np);
    const int * list = packed ? lists + size_t(s0)*8 + part : nullptr;
    auto load_tile = [&](stage & st, const int kv0) {
        const int * rows = packed ? list + 1 + kv0/4 : nullptr;
        if constexpr (packed) {
            st.m = fattn_r4_group_mask(mrow, rows, 4*c + 2*h);
        } else {
            st.m = *(const int4 *) (mrow + int64_t(kv0 + 16*c + 8*h)*sizeof(half));
        }
        if (!loader) {
            return;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ki = packed ? max(0, rows[krow/4 + 2*i]) + krow%4 : kv0 + krow + 8*i;
            const char * kr = Kh + int64_t(ki)*nb11;
            st.kd[i] = *(const half *) (kr + kd_o);
            st.kq[i] = *(const int4 *) (kr + kq_o);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int cv = v_group(i);
            const int vi = packed ? max(0, rows[v_pair/2]) + 2*(v_pair%2) : kv0 + 2*v_pair;
            const char * vr = Vh + int64_t(vi)*nb21 + (cv >> 2)*QB;
            st.vd0[i] = *(const half *) (vr);
            st.vd1[i] = *(const half *) (vr + nb21);
            st.vq0[i] = *(const int2 *) (vr        + 2 + 8*(cv & 3));
            st.vq1[i] = *(const int2 *) (vr + nb21 + 2 + 8*(cv & 3));
        }
    };

    float8 O[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            O[dt][i] = 0.0f;
        }
    }
    float m = -1e30f;
    float l = 0.0f;
    constexpr float log2e = 1.4426950408889634f;

    auto step = [&](stage & st, const int kv0, const bool next) {
        fattn_r4_lds_barrier(); // previous step is done with K, V^T and S in SRAM

        if (loader) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            __align__(16) half2 v[8];
            fattn_r4d_dequant8(make_int2(st.kq[i].x, st.kq[i].y), st.kd[i], v);
            fattn_r4d_dequant8(make_int2(st.kq[i].z, st.kq[i].w), st.kd[i], v + 4);
            half * kd = sK + (krow + 8*i)*K_STRIDE + 16*lq;
            *(int4 *) (kd)     = *(const int4 *) (v);
            *(int4 *) (kd + 8) = *(const int4 *) (v + 4);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            // Pack the same head dimension from two adjacent rows into one 32-bit word.
            const int cv = v_group(i);
            half2 a[4];
            half2 b[4];
            fattn_r4d_dequant8(st.vq0[i], st.vd0[i], a);
            fattn_r4d_dequant8(st.vq1[i], st.vd1[i], b);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                *(half2 *) (sVT + (8*cv + 2*e    )*VT_STRIDE + 2*v_pair) = make_half2(__low2half(a[e]),  __low2half(b[e]));
                *(half2 *) (sVT + (8*cv + 2*e + 1)*VT_STRIDE + 2*v_pair) = make_half2(__high2half(a[e]), __high2half(b[e]));
            }
        }
        }
        fattn_r4_lds_barrier();

        const int4 mcur = st.m;
        if (next) {
            load_tile(st, kv0 + BC);
        }

        // S^T for KV rows [16 c, 16 c + 16): lane holds column jc, KV rows 16 c + 8 h + i.
        float8 s;
        float8 s1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i]  = 0.0f;
            s1[i] = 0.0f;
        }
        {
            const half * kr = sK + (16*c + lq)*K_STRIDE + 8*h;
            half8 a0n = *(const half8 *) (kr);
            half8 a1n = *(const half8 *) (kr + 16);
#pragma unroll
            for (int k = 0; k < D/16; k += 2) {
                const half8 a0 = a0n;
                const half8 a1 = a1n;
                if (k + 2 < D/16) {
                    a0n = *(const half8 *) (kr + 16*k + 32);
                    a1n = *(const half8 *) (kr + 16*k + 48);
                }
                s  = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, qb[k],     s);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, qb[k + 1], s1);
            }
            __builtin_amdgcn_sched_group_barrier(0x100, 4, 0); // DS read
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                __builtin_amdgcn_sched_group_barrier(0x008, 2, 0); // WMMA
                __builtin_amdgcn_sched_group_barrier(0x100, 2, 0); // DS read
            }
            __builtin_amdgcn_sched_group_barrier(0x008, 4, 0); // WMMA
        }
        {
            // Mask added before the conversion to base 2, as in the tile kernel.
            const half8 mk = *(const half8 *) &mcur;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float bias = packed ? (mcur.x & (1 << i) ? 0.0f : -INFINITY) : float(mk[i]);
                s[i] = (s[i] + s1[i] + bias)*log2e;
            }
        }

        float * sSw = sS + w*256;
        *(float4 *) (sSw +       4*lane) = make_float4(s[0], s[1], s[2], s[3]);
        *(float4 *) (sSw + 128 + 4*lane) = make_float4(s[4], s[5], s[6], s[7]);
        fattn_r4_lds_barrier();
        float8 sp;
        {
            const float * sSp = sS + (w ^ 1)*256;
            const float4 a = *(const float4 *) (sSp +       4*lane);
            const float4 b = *(const float4 *) (sSp + 128 + 4*lane);
            sp[0] = a.x; sp[1] = a.y; sp[2] = a.z; sp[3] = a.w;
            sp[4] = b.x; sp[5] = b.y; sp[6] = b.z; sp[7] = b.w;
        }

        float mx = s[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            mx = fmaxf(mx, s[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            mx = fmaxf(mx, sp[i]);
        }
        mx = fmaxf(mx, fattn_r4_xor16(mx));
        // Lazy rescaling as in fattn_rdna4_d256: the reference only moves when the maximum exceeds it by more than 2^8.
        const bool  grow  = mx > m + 8.0f;
        const float m_new = grow ? mx : m;
        const float alpha = __builtin_amdgcn_exp2f(m - m_new);
        m = m_new;
        const bool rescale = __builtin_amdgcn_ballot_w32(grow) != 0;

        half8 p_own;
        half8 p_oth;
        float ls = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float po = __builtin_amdgcn_exp2f(s[i]  - m_new);
            const float pp = __builtin_amdgcn_exp2f(sp[i] - m_new);
            ls += po + pp;
            p_own[i] = (_Float16) po;
            p_oth[i] = (_Float16) pp;
        }
        ls += fattn_r4_xor16(ls);
        l = l*alpha + ls;

        const half8 b0 = c == 0 ? p_own : p_oth; // KV rows [0, 16)
        const half8 b1 = c == 0 ? p_oth : p_own; // KV rows [16, 32)

        if (rescale) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    O[dt][i] *= alpha;
                }
            }
        }
        {
            const half * vt = sVT + (128*c + lq)*VT_STRIDE + 8*h;
            half8 a0n = *(const half8 *) (vt);
            half8 a1n = *(const half8 *) (vt + 16);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const half8 a0 = a0n;
                const half8 a1 = a1n;
                if (dt + 1 < 8) {
                    a0n = *(const half8 *) (vt + 16*(dt + 1)*VT_STRIDE);
                    a1n = *(const half8 *) (vt + 16*(dt + 1)*VT_STRIDE + 16);
                }
                O[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, O[dt]);
                O[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, O[dt]);
            }
            __builtin_amdgcn_sched_group_barrier(0x100, 4, 1); // DS read
#pragma unroll
            for (int dt = 0; dt < 6; ++dt) {
                __builtin_amdgcn_sched_group_barrier(0x008, 2, 1); // WMMA
                __builtin_amdgcn_sched_group_barrier(0x100, 2, 1); // DS read
            }
            __builtin_amdgcn_sched_group_barrier(0x008, 4, 1); // WMMA
        }
    };

    stage st;
    if constexpr (packed) {
        const int count = list[0];
        if (count > 0) {
            load_tile(st, 0);
        }
        for (int i = 0; i < count; ++i) {
            step(st, i*BC, i + 1 < count);
        }
    } else if constexpr (sparse_tiles) {
        // A wave tests eight 32-row tiles at a time, four lanes per tile.
        // Every wave sees the same query masks and reaches the block barriers together.
        constexpr int tiles_per_wave = WARP_SIZE/4;
        for (int first = s0; first < s1; first += tiles_per_wave) {
            const int tile = first + lane/4;
            uint32_t live = 0;
            if (tile < s1) {
                for (int t = 0; t < ne01; ++t) {
                    const char * row = mask + seq*nb33 + int64_t(t)*nb31;
                    const uint4 v = ((const uint4 *) row)[tile*4 + lane%4];
                    constexpr uint32_t drop = 0xfc00fc00u; // two fp16 negative infinities
                    live |= (v.x ^ drop) | (v.y ^ drop) | (v.z ^ drop) | (v.w ^ drop);
                }
            }
            uint32_t lanes = __builtin_amdgcn_ballot_w32(live != 0);
            while (lanes) {
                const int next_tile = __builtin_ctz(lanes)/4;
                const int kv0 = (first + next_tile)*BC;
                load_tile(st, kv0);
                step(st, kv0, false);
                lanes &= ~(0xfu << (4*next_tile));
            }
        }
    } else {
        if (s0 < s1) {
            load_tile(st, s0*BC);
        }
        for (int is = s0; is < s1; ++is) {
            step(st, is*BC, is + 1 < s1);
        }
    }

    if (!j_ok) {
        return;
    }
    const int64_t jd = (int64_t(seq)*ne01 + jt)*ne02 + head;
    if (np == 1) {
        const float inv_l = l > 0.0f ? 1.0f/l : 0.0f;
        float * out = dst + jd*D + 128*c + 8*h;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            *(float4 *) (out + 16*dt)     = make_float4(O[dt][0]*inv_l, O[dt][1]*inv_l, O[dt][2]*inv_l, O[dt][3]*inv_l);
            *(float4 *) (out + 16*dt + 4) = make_float4(O[dt][4]*inv_l, O[dt][5]*inv_l, O[dt][6]*inv_l, O[dt][7]*inv_l);
        }
        return;
    }
    // Unnormalized part and (maximum in natural log units, sum) for flash_attn_combine_results.
    const int64_t jp = jd*np + part;
    float * out = dst + jp*D + 128*c + 8*h;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        *(float4 *) (out + 16*dt)     = make_float4(O[dt][0], O[dt][1], O[dt][2], O[dt][3]);
        *(float4 *) (out + 16*dt + 4) = make_float4(O[dt][4], O[dt][5], O[dt][6], O[dt][7]);
    }
    if (c == 0 && h == 0) {
        dst_meta[jp] = make_float2(m*0.6931471805599453f, l);
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, dst, dst_meta, scale, ne01, ne02, gqa, nsteps, nb01, nb02, nb03,
        nb11, nb12, nb13, nb21, nb22, nb23, nb31, nb33, lists);
    NO_DEVICE_CODE;
#endif // FATTN_RDNA4_AVAILABLE
}

static int fattn_rdna4_dec_env(const char * name, const int def) {
    const char * env = getenv(name);
    return env ? std::atoi(env) : def;
}

bool ggml_cuda_flash_attn_ext_rdna4_dec_supported(int device, const ggml_tensor * dst, bool suffix_only) {
#if defined(GGML_USE_HIP)
    // GGML_HIP_FA_DEC=0 disables, GGML_HIP_FA_DEC_MIN_KV: minimum number of KV cells
    static const bool enabled = fattn_rdna4_dec_env("GGML_HIP_FA_DEC", 1) != 0;
    static const int  min_kv  = fattn_rdna4_dec_env("GGML_HIP_FA_DEC_MIN_KV", 0);
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!enabled || !GGML_CUDA_CC_IS_RDNA4(cc)) {
        return false;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    if (Q->ne[0] != fattn_r4d::D || K->ne[0] != fattn_r4d::D || V->ne[0] != fattn_r4d::D) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->src[5] || ggml_flash_attn_ext_has_bias(dst) || sinks || !mask) {
        return false;
    }
    if (K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0) {
        return false;
    }
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (K->ne[1] < min_kv || K->ne[1] % fattn_r4d::BC != 0 || K->ne[1] != V->ne[1] || K->ne[2] != V->ne[2] ||
            Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    // Short suffixes leave too few query tiles to fill the GPU on a deep cache.
    // Split over keys and groups of up to 64 (head, token) columns for this Qwen geometry.
    const bool suffix = Q->ne[3] == 1 && Q->ne[2] == 24 && K->ne[2] == 4 &&
            Q->ne[1] >= 9 && Q->ne[1] <= 64 && K->ne[1] >= 32768;
    if ((suffix_only || Q->ne[1]*(Q->ne[2]/K->ne[2]) > 64) && !suffix) {
        return false;
    }
    if (Q->nb[1] > INT_MAX || Q->nb[2] > INT_MAX || mask->nb[1] > INT_MAX) {
        return false;
    }
    if (K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3]) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || Q->nb[1] % 16 || Q->nb[2] % 16 || Q->nb[3] % 16 || (uintptr_t) Q->data % 16) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(ggml_fp16_t) || mask->ne[2] != 1 ||
            (mask->ne[3] != 1 && mask->ne[3] != Q->ne[3]) ||
            mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1] || mask->nb[1] % 16 || (uintptr_t) mask->data % 16) {
        return false;
    }
    // q8_0 rows: the scales are read as 2 byte values.
    for (const ggml_tensor * T : {K, V}) {
        if (T->nb[0] != ggml_type_size(T->type) || T->nb[1] % 2 || T->nb[2] % 2 || T->nb[3] % 2 || (uintptr_t) T->data % 2 ||
                T->nb[1] > INT_MAX || T->nb[2] > INT_MAX) {
            return false;
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(device, dst, suffix_only);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_flash_attn_ext_rdna4_dec(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool packed) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    cudaStream_t stream = ctx.stream();
    const int id  = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[id].nsm;

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int ne01   = Q->ne[1];
    const int ne02   = Q->ne[2];
    const int ne03   = Q->ne[3];
    const int gqa    = ne02 / K->ne[2];
    const int nsteps = K->ne[1] / fattn_r4d::BC;

    // KV parts per KV head: GGML_HIP_FA_DEC_PB fixes the number, otherwise blocks for GGML_HIP_FA_DEC_BPS blocks per SM
    // with at least 8 steps per part.
    static const int pb_env  = fattn_rdna4_dec_env("GGML_HIP_FA_DEC_PB", 0);
    static const int bps_env = fattn_rdna4_dec_env("GGML_HIP_FA_DEC_BPS", 2);
    const int ncols = ne01*gqa;
    const int query_groups = (ncols + 63)/64;
    const int ntiles = K->ne[2]*ne03*query_groups;
    int pb = pb_env > 0 ? pb_env : (bps_env*nsm + ntiles - 1)/ntiles;
    pb = std::max(1, std::min(pb, pb_env > 0 ? nsteps : nsteps/8));

    ggml_cuda_pool_alloc<float>  dst_tmp(ctx.pool());
    ggml_cuda_pool_alloc<float2> dst_meta(ctx.pool());
    float * out = (float *) dst->data;
    if (pb > 1) {
        out = dst_tmp.alloc(size_t(pb)*ggml_nelements(dst));
        dst_meta.alloc(size_t(pb)*ggml_nrows(dst));
    }

    const int64_t nb33 = mask->ne[3] > 1 ? mask->nb[3] : 0;
    int * lists = nullptr;
    if (packed) {
        lists = fattn_r4_qsa_workspace(mask, size_t(ne01)*nsteps, size_t(nsteps)*8 + pb);
        fattn_r4_dec_lists<<<pb, WARP_SIZE, 0, stream>>>((const uint32_t *) mask->data, lists, nsteps, ne01);
        CUDA_CHECK(cudaGetLastError());
    }
    const dim3 grid(K->ne[2], pb, ne03*query_groups);
    auto launch = [&](auto nwd) {
        constexpr int NWD = decltype(nwd)::value;
        auto kernel = fattn_rdna4_dec_q8<NWD>;
        if constexpr (NWD == 8) {
            if (query_groups > 1) {
                GGML_ASSERT(ne03 == 1);
                kernel = fattn_rdna4_dec_q8<NWD, false, true>;
            }
        }
        const int max_visible = ggml_get_op_params_i32(dst, 4);
        if (ne01 <= 8 && ne02 == 16 && gqa == 8 && K->ne[1] >= 32768 &&
                max_visible > 0 && max_visible <= K->ne[1]/8) {
            kernel = packed ? fattn_rdna4_dec_q8<NWD, false, false, true, true>
                            : fattn_rdna4_dec_q8<NWD, false, false, true>;
        }
        if constexpr (NWD == fattn_r4d::NW) {
            const size_t head_bytes = ggml_row_size(K->type, fattn_r4d::D);
            if (ne01 == 5 && gqa == 6 && K->ne[2] == 4 && K->ne[1] >= 131072 &&
                    K->nb[2] == head_bytes && V->nb[2] == head_bytes &&
                    K->nb[1] == 4*head_bytes && V->nb[1] == 4*head_bytes) {
                kernel = fattn_rdna4_dec_q8<NWD, true>;
            }
        }
        kernel<<<grid, dim3(WARP_SIZE, NWD), fattn_r4d::smem(NWD), stream>>>(
            (const char *) Q->data, (const char *) K->data, (const char *) V->data, (const char *) mask->data, out, dst_meta.ptr,
            scale, ne01, ne02, gqa, nsteps, Q->nb[1], Q->nb[2], Q->nb[3],
            K->nb[1], K->nb[2], K->nb[3], V->nb[1], V->nb[2], V->nb[3], packed ? K->ne[1]/8 : mask->nb[1], nb33, lists);
    };
    if (ncols <= 32) {
        launch(std::integral_constant<int, fattn_r4d::NW>{});
    } else if (ncols <= 48) {
        launch(std::integral_constant<int, 6>{});
    } else {
        launch(std::integral_constant<int, 8>{});
    }
    CUDA_CHECK(cudaGetLastError());

    if (pb > 1) {
        const ggml_cuda_kernel_launch_params params(dim3(ne01, ne02, ne03), fattn_r4d::D, pb*sizeof(float2), stream);
        launch_fattn_combine_results<fattn_r4d::D>(params,
            dst_tmp.ptr, dst_meta.ptr, (float *) dst->data, pb);
        CUDA_CHECK(cudaGetLastError());
    }
}

#if defined(GGML_USE_HIP)
// With a zero base mask the selection is binary. Write one bit per cell in the
// existing selection buffer. Both kernels still visit the live tiles in KV order.
static __global__ void fattn_r4_qsa_bits(
        const int32_t * picks, const float * scores, const int32_t * blocks, const int32_t * tail,
        uint32_t * words, const int nkv, const int n_top, const int n_pool) {
    const int row = blockIdx.x;
    uint32_t * out = words + size_t(row)*(nkv/32);
    for (int j = threadIdx.x; j < nkv/32; j += blockDim.x) {
        out[j] = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_top + 3; i += blockDim.x) {
        if (i >= n_top) {
            const int c = tail[3*row + i - n_top];
            if (unsigned(c) < unsigned(nkv)) {
                atomicOr(out + c/32, 1u << (c%32));
            }
            continue;
        }
        const int p = picks[size_t(row)*n_top + i];
        if (unsigned(p) >= unsigned(n_pool) || !(scores[size_t(row)*n_pool + p] > -INFINITY)) {
            continue;
        }
        const int4 ids = ((const int4 *) blocks)[p];
        if (unsigned(ids.x) < unsigned(nkv) && ids.x%4 == 0 &&
                ids.y == ids.x + 1 && ids.z == ids.x + 2 && ids.w == ids.x + 3) {
            atomicOr(out + ids.x/32, 15u << (ids.x%32));
        } else {
            const int cells[4] = {ids.x, ids.y, ids.z, ids.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c = cells[k];
                if (unsigned(c) < unsigned(nkv)) {
                    atomicOr(out + c/32, 1u << (c%32));
                }
            }
        }
    }
}

bool ggml_cuda_fattn_qsa_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * sel, bool decode) {
    // Bit 0 enables decode and bit 1 enables prefill. Zero keeps the unfused path.
    static const int mode = fattn_r4_env("GGML_HIP_QSA_BITS", 3);
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    const auto * base = sel->src[0];
    const auto * top = sel->src[1];
    const auto * score = sel->src[2];
    const auto * blocks = sel->src[3];
    const auto * tail = sel->src[4];
    const int64_t n = q->ne[1];
    const int64_t nkv = k->ne[1];
    const int budget = ggml_get_op_params_i32(dst, 4);
    if (!(mode & (decode ? 1 : 2)) || !mask || !base || !top || !score || !blocks || !tail ||
            k->type != GGML_TYPE_Q8_0 || v->type != GGML_TYPE_Q8_0 || q->ne[2] != 16 || k->ne[2] != 2 ||
            q->ne[3] != 1 || n < 1 || n > 65535 || nkv > INT_MAX || nkv%32 != 0 ||
            budget <= 0 || nkv < 8LL*budget || (decode && n > 8) ||
            !ggml_is_matrix(sel) || sel->type != GGML_TYPE_F16 || sel->ne[0] != nkv || sel->ne[1] != n ||
            !ggml_is_contiguous(sel) || (uintptr_t) sel->data%4 || sel->data != mask->data ||
            !ggml_are_same_shape(sel, mask) || !ggml_is_contiguous(mask) ||
            base->op != GGML_OP_FILL || ggml_get_op_params_f32(base, 0) != 0.0f ||
            top->type != GGML_TYPE_I32 || !ggml_is_matrix(top) || !ggml_is_contiguous(top) ||
            top->ne[0] < 1 || top->ne[0] > 65536 || top->ne[1] != n ||
            !ggml_is_matrix(score) || !ggml_is_contiguous(score) || score->type != GGML_TYPE_F32 ||
            score->ne[1] != n || score->ne[0] > INT_MAX ||
            !ggml_is_matrix(blocks) || !ggml_is_contiguous(blocks) || blocks->type != GGML_TYPE_I32 ||
            blocks->ne[0] != 4 || blocks->ne[1] != score->ne[0] || (uintptr_t) blocks->data%16 ||
            !ggml_is_matrix(tail) || !ggml_is_contiguous(tail) || tail->type != GGML_TYPE_I32 ||
            tail->ne[0] != 3 || tail->ne[1] != n) {
        return false;
    }
    // Require the 16-query sparse prefill path. Other layouts need the normal F16 mask.
    if (!decode && (fattn_r4_env("GGML_HIP_FA_R4_NW", 16) != 16 || fattn_r4_env("GGML_HIP_FA_R4_HP", 64) < 8 ||
            fattn_r4_env("GGML_HIP_FA_R4_VARIANT", 0) || !fattn_r4_env("GGML_HIP_FA_R4_SPARSE", 1))) {
        return false;
    }
    fattn_r4_qsa_bits<<<n, 512, 0, ctx.stream()>>>((const int32_t *) top->data, (const float *) score->data,
        (const int32_t *) blocks->data, (const int32_t *) tail->data, (uint32_t *) sel->data, nkv, top->ne[0], score->ne[0]);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif
