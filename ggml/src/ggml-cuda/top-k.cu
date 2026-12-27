#include "common-launch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

struct top_k_pair {
    uint32_t index;
    uint32_t key;
};

template<bool first, bool last>
static __global__ void top_k_tournament(
        const float * src, const top_k_pair * input, top_k_pair * output, int * dst,
        int ncols, int output_cols, int k) {
    constexpr int BLOCK = 256;
    constexpr int WAVE = 32;
    const int tid = threadIdx.x;
    const int lane = tid % WAVE;
    const int warp = tid / WAVE;
    const int col = blockIdx.x * BLOCK + tid;
    const int row = blockIdx.y;
    const bool valid = col < ncols;
    const int limit = min(k, ncols - int(blockIdx.x) * BLOCK);
    top_k_pair value = {};
    if (valid) {
        if constexpr (first) {
            value = {uint32_t(col), top_k_float_to_ordered(src[size_t(row) * ncols + col])};
        } else {
            value = input[size_t(row) * ncols + col];
        }
    }
    __shared__ int histogram[256];
    __shared__ int wave_counts[BLOCK / WAVE];
    __shared__ int equal_counts[BLOCK / WAVE];
    __shared__ int next_bin, next_rank, complete;
    uint32_t prefix = 0, mask = 0;
    int rank = limit;
    for (int shift = 24; shift >= 0; shift -= 8) {
        histogram[tid] = 0;
        __syncthreads();
        if (valid && (value.key & mask) == prefix) {
            atomicAdd(&histogram[(value.key >> shift) & 255], 1);
        }
        __syncthreads();
        const int count = histogram[255 - tid];
        int inclusive = count;
#pragma unroll
        for (int delta = 1; delta < WAVE; delta *= 2) {
            const int previous = ggml_cuda_shfl_up(inclusive, delta, WAVE);
            if (lane >= delta) {
                inclusive += previous;
            }
        }
        if (lane == WAVE - 1) {
            wave_counts[warp] = inclusive;
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < BLOCK / WAVE; ++w) {
            if (w < warp) {
                inclusive += wave_counts[w];
            }
        }
        const int higher = inclusive - count;
        if (higher < rank && inclusive >= rank) {
            next_bin = 255 - tid;
            next_rank = rank - higher;
            complete = count == rank - higher;
        }
        __syncthreads();
        prefix |= uint32_t(next_bin) << shift;
        mask |= uint32_t(255) << shift;
        rank = next_rank;
        if (complete) {
            break;
        }
    }

    const bool greater = valid && value.key > prefix;
    const bool equal = valid && value.key == prefix;
    const uint32_t greater_mask = ggml_cuda_ballot(greater);
    const uint32_t equal_mask = ggml_cuda_ballot(equal);
    if (lane == 0) {
        wave_counts[warp] = __popc(greater_mask);
        equal_counts[warp] = __popc(equal_mask);
    }
    __syncthreads();
    int before_greater = 0, before_equal = 0, total_greater = 0;
#pragma unroll
    for (int w = 0; w < BLOCK / WAVE; ++w) {
        total_greater += wave_counts[w];
        if (w < warp) {
            before_greater += wave_counts[w];
            before_equal += equal_counts[w];
        }
    }
    const uint32_t lower_lanes = (uint32_t(1) << lane) - 1;
    int pos = limit;
    if (greater) {
        pos = before_greater + __popc(greater_mask & lower_lanes);
    } else if (equal) {
        pos = total_greater + before_equal + __popc(equal_mask & lower_lanes);
    }
    if (pos < limit) {
        const size_t offset = size_t(row) * output_cols + blockIdx.x * k + pos;
        if constexpr (last) {
            dst[offset] = value.index;
        } else {
            output[offset] = value;
        }
    }
}

static void top_k_tournament_cuda(
        ggml_cuda_pool & pool, const float * src, int * dst,
        int ncols, int nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK = 256;
    const int first_count = (ncols / BLOCK) * k + std::min(k, ncols % BLOCK);
    ggml_cuda_pool_alloc<top_k_pair> scratch0(pool, size_t(first_count) * nrows);
    ggml_cuda_pool_alloc<top_k_pair> scratch1(pool, size_t(first_count) * nrows);
    top_k_pair * buffers[] = {scratch0.get(), scratch1.get()};
    bool first = true;
    int buffer = 0;
    while (ncols > k) {
        const int next_count = (ncols / BLOCK) * k + std::min(k, ncols % BLOCK);
        const ggml_cuda_kernel_launch_params params(dim3((ncols + BLOCK - 1) / BLOCK, nrows), dim3(BLOCK), 0, stream);
        if (first) {
            ggml_cuda_kernel_launch(top_k_tournament<true, false>, params,
                src, buffers[buffer], buffers[buffer ^ 1], dst, ncols, next_count, k);
        } else if (next_count == k) {
            ggml_cuda_kernel_launch(top_k_tournament<false, true>, params,
                src, buffers[buffer], buffers[buffer ^ 1], dst, ncols, next_count, k);
        } else {
            ggml_cuda_kernel_launch(top_k_tournament<false, false>, params,
                src, buffers[buffer], buffers[buffer ^ 1], dst, ncols, next_count, k);
        }
        ncols = next_count;
        buffer ^= 1;
        first = false;
    }
}

#if defined(GGML_USE_HIP)
// Qwen4 sparse attention needs the set of 512 winning pools. One block
// owns a row, so the four radix digits share keys in registers, avoiding
// scratch buffers and per-digit kernel launches.
template<int threads, int items>
static __global__ void __launch_bounds__(threads)
top_k_local_rdna4(const float * __restrict__ src, int * __restrict__ dst, int ncols, int k) {
#if defined(RDNA4)
    constexpr int nw = threads/32;
    static_assert(threads >= 256 && threads <= 1024 && threads % 32 == 0);
    constexpr int shards = nw;
    const int tid = threadIdx.x;
    const int wave = tid/32;
    const int lane = tid%32;
    const int first = wave*(32*items) + lane;
    const auto * row = src + size_t(blockIdx.x)*ncols;
    auto * out = dst + size_t(blockIdx.x)*k;
    uint32_t keys[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int col = first + i*32;
        keys[i] = col < ncols ? top_k_float_to_ordered(row[col]) : 0;
    }
    // Replicate hot bins across LDS banks, with a one-word skew.
    __shared__ int hist[shards][257];
    __shared__ int totals[nw];
    __shared__ int ties[nw];
    __shared__ uint32_t next;
    __shared__ int nth;
    __shared__ bool done;
    int rank = k;
    uint32_t prefix = 0;
    uint32_t mask = 0;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int j = tid; j < shards*256; j += threads) {
            hist[j/256][j%256] = 0;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < items; ++i) {
            if ((keys[i] & mask) == prefix && first + 32*i < ncols) {
                atomicAdd(&hist[tid % shards][(keys[i] >> shift) & 255], 1);
            }
        }
        __syncthreads();
        int count = 0;
        int greater = 0;
        if (tid < 256) {
#pragma unroll
            for (int j = 0; j < shards; ++j) {
                count += hist[j][tid];
            }
            // The butterfly accumulates only higher bins into the exclusive suffix.
            int total = count;
#pragma unroll
            for (int bit = 1; bit < 32; bit *= 2) {
                const int other = ggml_cuda_shfl_xor(total, bit);
                greater += (lane & bit) ? 0 : other;
                total += other;
            }
            if (lane == 0) {
                totals[wave] = total;
            }
        }
        __syncthreads();
        if (tid < 256) {
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                greater += wave < w ? totals[w] : 0;
            }
            if (greater < rank && rank <= greater + count) {
                nth = rank - greater;
                done = rank == greater + count;
                next = prefix | (uint32_t(tid) << shift);
            }
        }
        __syncthreads();
        rank = nth;
        prefix = next;
        mask |= 255u << shift;
        // If the entire boundary bin wins, its lower bits cannot change
        // membership. Treat all its keys as equal in the gather below.
        if (done) {
            break;
        }
    }

    // A wave owns consecutive columns. Prefix sums in wave order and
    // ballots in column order give ties to the lowest column indices.
    // Two bit sets per 32 keys keep the gather loop small for long rows.
    constexpr int groups = (items + 31)/32;
    uint32_t gt_bits[groups] = {};
    uint32_t eq_bits[groups] = {};
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const auto key = keys[i] & mask;
        gt_bits[i/32] |= uint32_t(key > prefix) << (i%32);
        eq_bits[i/32] |= uint32_t(key == prefix && first + 32*i < ncols) << (i%32);
    }
    int ng = 0;
    int nt = 0;
#pragma unroll
    for (int g = 0; g < groups; ++g) {
        ng += __popc(gt_bits[g]);
        nt += __popc(eq_bits[g]);
    }
    ng = warp_reduce_sum<32>(ng);
    nt = warp_reduce_sum<32>(nt);
    if (lane == 0) {
        totals[wave] = ng;
        ties[wave] = nt;
    }
    __syncthreads();
    int pos = 0;
    int tie = 0;
#pragma unroll
    for (int w = 0; w < nw-1; ++w) {
        pos += w < wave ? totals[w] : 0;
        tie += w < wave ? ties[w] : 0;
    }
    const uint32_t before = (1u << lane) - 1;
#pragma unroll
    for (int j = 0; j < groups; ++j) {
        const int stop = min(32, items - 32*j);
#pragma unroll 4
        for (int i = 0; i < stop; ++i) {
            const bool greater = (gt_bits[j] >> i) & 1;
            const bool equal = (eq_bits[j] >> i) & 1;
            const uint32_t gt = ggml_cuda_ballot(greater);
            const uint32_t eq = ggml_cuda_ballot(equal);
            const int g = pos + __popc(gt & before);
            const int t = tie + __popc(eq & before);
            if (greater || (equal && t < rank)) {
                out[greater ? g : k - rank + t] = first + (32*j + i)*32;
            }
            pos += __popc(gt);
            tie += __popc(eq);
        }
    }
#else
    GGML_UNUSED_VARS(src, dst, ncols, k);
    NO_DEVICE_CODE;
#endif
}

static void top_k_local_cuda(const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    // Small batches need more waves per row. In prefill many rows run
    // together, so use smaller blocks for short rows.
    const auto select = [&](auto kernel, int threads) {
        ggml_cuda_kernel_launch_params params(dim3(nrows), dim3(threads), 0, stream);
        ggml_cuda_kernel_launch(kernel, params, src, dst, ncols, k);
    };
    if (ncols <= 2048) {
        select(top_k_local_rdna4<256, 8>, 256);
    } else if (ncols <= 4096 && nrows > 8) {
        select(top_k_local_rdna4<256, 16>, 256);
    } else if (ncols <= 4096) {
        select(top_k_local_rdna4<512, 8>, 512);
    } else if (ncols <= 8192 && nrows > 8) {
        select(top_k_local_rdna4<256, 32>, 256);
    } else if (ncols <= 8192) {
        select(top_k_local_rdna4<1024, 8>, 1024);
    } else if (ncols <= 16384) {
        select(top_k_local_rdna4<1024, 16>, 1024);
    } else if (ncols <= 24576) {
        select(top_k_local_rdna4<1024, 24>, 1024);
    } else if (ncols <= 32768) {
        select(top_k_local_rdna4<1024, 32>, 1024);
    } else if (ncols <= 40960) {
        select(top_k_local_rdna4<1024, 40>, 1024);
    } else if (ncols <= 65536) {
        select(top_k_local_rdna4<1024, 64>, 1024);
    } else {
        select(top_k_local_rdna4<1024, 80>, 1024);
    }
}
#endif

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    int count = 0;
#if defined(GGML_USE_HIP) && defined(RDNA4)
#pragma unroll 8
#endif
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
#if defined(GGML_USE_HIP) && defined(RDNA4)
    // Each lane counts the bins above it. At each butterfly step, the lower half of a group
    // adds the total of its upper half. Only the bin containing the requested rank writes the state.
    static_assert(BLOCK_SIZE == NBINS && BLOCK_SIZE % WARP_SIZE == 0);
    constexpr int nw = BLOCK_SIZE/WARP_SIZE;
    __shared__ int totals[nw];
    const int wave = tid/WARP_SIZE;
    const int lane = tid%WARP_SIZE;
    top_k_radix_state state = states[row];
    int total = count;
    int greater = 0;
#pragma unroll
    for (int bit = 1; bit < WARP_SIZE; bit *= 2) {
        const int other = ggml_cuda_shfl_xor(total, bit);
        greater += (lane & bit) ? 0 : other;
        total += other;
    }
    if (lane == 0) {
        totals[wave] = total;
    }
    __syncthreads();
#pragma unroll
    for (int w = 1; w < nw; ++w) {
        greater += wave < w ? totals[w] : 0;
    }
    if (greater < state.rank && state.rank <= greater + count) {
        state.rank -= greater;
        state.prefix |= uint32_t(tid) << shift;
        state.prefix_mask |= uint32_t(NBINS - 1) << shift;
        states[row] = state;
    }
#else
    __shared__ int histogram[NBINS];
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
#endif
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

#if defined(GGML_USE_HIP)
    // RDNA4: sparse attention pools use a local radix selection. For a few long rows of
    // small top-k logits (speculative verify and DFlash2) use the tournament kernel.
    {
        static const bool tournament = []() {
            const char * env = getenv("GGML_HIP_TOPK_TOURNAMENT");
            return !env || std::atoi(env) != 0;
        }();
        const int cc = ggml_cuda_info().devices[device].cc;
        if (GGML_CUDA_CC_IS_RDNA4(cc) && k == 512 && ncols > 1024 && ncols <= 81920 &&
                (nrows > 8 || ncols <= 40960)) {
            top_k_local_cuda(src0_d, dst_d, ncols, nrows, k, stream);
            return;
        }
        if (tournament && GGML_CUDA_CC_IS_RDNA4(cc) && ncols > 1024 && k >= 1 && k <= 32 && nrows <= 8 && ncols <= (1 << 20)) {
            top_k_tournament_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
            return;
        }
    }
#endif // defined(GGML_USE_HIP)

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
