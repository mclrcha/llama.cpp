#pragma once

#include "common.cuh"

#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000 || defined(GGML_USE_HGGC)

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present
    int driver_version;         // can be older than CUDART_VERSION; 0 with HIP and MUSA
    int runtime_version;        // 0 with HIP and MUSA

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// CUDA graphs are cached per first node and number of tokens (the token count separates decode/verify graphs that
// start with the same node)
struct ggml_cuda_graph_key {
    const void * first_node = nullptr;
    int64_t n_tokens = 0;

    bool operator==(const ggml_cuda_graph_key & other) const {
        return first_node == other.first_node && n_tokens == other.n_tokens;
    }
};

struct ggml_cuda_graph_key_hash {
    size_t operator()(const ggml_cuda_graph_key & key) const {
        const size_t seed = std::hash<const void *>{}(key.first_node);
        return seed ^ (std::hash<int64_t>{}(key.n_tokens) + 0x9e3779b9 + (seed << 6) + (seed >> 2));
    }
};

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

#if defined(GGML_USE_HIP)
// Q8_1 copies of recent matrix-vector inputs. Two slots keep an activation that feeds several projections
// (e.g. MoE shared expert and routed experts) while a smaller intermediate is quantized in between.
struct ggml_hip_mmvq_cache {
    // The same activation can feed both MMVQ and WMMA. Their packed Q8_1 bytes are incompatible.
    enum class layout : uint8_t { mmvq, wmma_ds4 };
    static constexpr size_t capacity  = 1 << 20; // per slot
    static constexpr int    nslots    = 2;
    static constexpr int    ncounters = 4096;    // zero-initialized, reset by their users
    void * data = nullptr;                       // nslots*capacity bytes followed by the counters
    const ggml_tensor * src[nslots] = {nullptr};
    int last = 0;
    bool enabled = false;
    layout packed[nslots] = {};

    char * slot(const int k) const {
        return static_cast<char *>(data) + k*capacity;
    }

    unsigned int * counters() const {
        return reinterpret_cast<unsigned int *>(static_cast<char *>(data) + nslots*capacity);
    }

    // counters for single-kernel users (e.g. the fused router + top-k), after the group counters
    static constexpr int nextra = 16;
    unsigned int * extra_counter(const int k) const {
        return counters() + ncounters + k;
    }

    static constexpr size_t alloc_size() {
        return nslots*capacity + (ncounters + nextra)*sizeof(unsigned int);
    }

    // Views and reshapes of the same data share a Q8_1 copy; writes are tracked by address in invalidate_write.
    static bool same_data(const ggml_tensor * a, const ggml_tensor * b) {
        if (a == b) {
            return true;
        }
        if (!a || !b || a->data != b->data || a->type != b->type) {
            return false;
        }
        // The Q8_1 layout of a contiguous tensor only depends on the row length and the number of rows.
        if (a->ne[0] == b->ne[0] && ggml_nelements(a) == ggml_nelements(b) && ggml_is_contiguous(a) && ggml_is_contiguous(b)) {
            return true;
        }
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (a->ne[d] != b->ne[d] || a->nb[d] != b->nb[d]) {
                return false;
            }
        }
        return true;
    }

    char * acquire(const ggml_tensor * source, bool & reuse, layout format = layout::mmvq) {
        for (int k = 0; k < nslots; ++k) {
            if (packed[k] == format && same_data(src[k], source)) {
                reuse = true;
                last  = k;
                return slot(k);
            }
        }
        reuse = false;
        last = (last + 1) % nslots; // least recently used for two slots
        src[last] = source;
        packed[last] = format;
        return slot(last);
    }

    // A producer can write the Q8_1 copy of its own output: reserve a slot while computing the node and commit it
    // after the graph loop has invalidated the slots that overlap the node's outputs.
    const ggml_tensor * pending = nullptr;
    int pending_slot = 0;

    char * reserve(const ggml_tensor * source) {
        last = (last + 1) % nslots;
        src[last] = nullptr;
        pending = source;
        pending_slot = last;
        return slot(last);
    }

    void commit() {
        if (pending) {
            src[pending_slot] = pending;
            packed[pending_slot] = layout::mmvq;
            last = pending_slot;
            pending = nullptr;
        }
    }

    void reset() {
        for (int k = 0; k < nslots; ++k) {
            src[k] = nullptr;
        }
        last = 0;
        pending = nullptr;
    }

    void invalidate_write(const ggml_tensor * dst) {
        const uintptr_t b = reinterpret_cast<uintptr_t>(dst->data);
        for (int k = 0; k < nslots; ++k) {
            if (!src[k]) {
                continue;
            }
            const uintptr_t a = reinterpret_cast<uintptr_t>(src[k]->data);
            if (a < b + ggml_nbytes(dst) && b < a + ggml_nbytes(src[k])) {
                src[k] = nullptr;
            }
        }
    }
};
#endif

#if defined(GGML_USE_HIP)
// MMQ q8_1 copies of recent prefill matrix inputs, keyed by source data and scale layout: an activation that feeds several
// projections (q/k/v, GDN qkv/z/alpha/beta, FFN gate/up) is quantized once per layout. Writes are tracked like above.
struct ggml_hip_mmq_cache {
    static constexpr int    nslots   = 2;
    const size_t max_size; // per slot
    void *              data  [nslots] = {nullptr};
    size_t              size  [nslots] = {0};
    const ggml_tensor * src   [nslots] = {nullptr};
    int                 layout[nslots] = {0};
    int last = 0;

    explicit ggml_hip_mmq_cache(size_t max_size = size_t(64) << 20) : max_size(max_size) {}

    // Returns nullptr if the input is too large or the slot cannot grow (stream capture).
    char * acquire(const ggml_tensor * source, const int ds_layout, const size_t nbytes, cudaStream_t stream, bool & reuse) {
        reuse = false;
        for (int k = 0; k < nslots; ++k) {
            if (layout[k] == ds_layout && ggml_hip_mmvq_cache::same_data(src[k], source) && size[k] >= nbytes) {
                reuse = true;
                last  = k;
                return static_cast<char *>(data[k]);
            }
        }
        if (nbytes > max_size) {
            return nullptr;
        }
        const int k = (last + 1) % nslots;
        if (size[k] < nbytes) {
            hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
            CUDA_CHECK(hipStreamIsCapturing(stream, &status));
            if (status != hipStreamCaptureStatusNone) {
                return nullptr;
            }
            if (data[k]) {
                CUDA_CHECK(cudaFree(data[k]));
            }
            CUDA_CHECK(cudaMalloc(&data[k], nbytes));
            size[k] = nbytes;
        }
        last      = k;
        src[k]    = source;
        layout[k] = ds_layout;
        return static_cast<char *>(data[k]);
    }

    // A producer writes the quantized copy of its own output: the slot becomes valid in commit(), after the graph loop has
    // invalidated the slots that overlap the fused nodes. Returns nullptr like acquire.
    const ggml_tensor * pending[nslots] = {nullptr};
    char * reserve(const int k, const ggml_tensor * source, const int ds_layout, const size_t nbytes, cudaStream_t stream) {
        if (nbytes > max_size) {
            return nullptr;
        }
        if (size[k] < nbytes) {
            hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
            CUDA_CHECK(hipStreamIsCapturing(stream, &status));
            if (status != hipStreamCaptureStatusNone) {
                return nullptr;
            }
            if (data[k]) {
                CUDA_CHECK(cudaFree(data[k]));
            }
            CUDA_CHECK(cudaMalloc(&data[k], nbytes));
            size[k] = nbytes;
        }
        src[k]     = nullptr;
        pending[k] = source;
        layout[k]  = ds_layout;
        return static_cast<char *>(data[k]);
    }

    void commit() {
        for (int k = 0; k < nslots; ++k) {
            if (pending[k]) {
                src[k]     = pending[k];
                pending[k] = nullptr;
            }
        }
    }

    void reset() {
        for (int k = 0; k < nslots; ++k) {
            src[k]     = nullptr;
            pending[k] = nullptr;
        }
    }

    void invalidate_write(const ggml_tensor * dst) {
        const uintptr_t b = reinterpret_cast<uintptr_t>(dst->data);
        for (int k = 0; k < nslots; ++k) {
            if (!src[k]) {
                continue;
            }
            const uintptr_t a = reinterpret_cast<uintptr_t>(src[k]->data);
            if (a < b + ggml_nbytes(dst) && b < a + ggml_nbytes(src[k])) {
                src[k] = nullptr;
            }
        }
    }
};
#endif

#if defined(GGML_USE_HIP)
// MUL_MAT_ID prefill: the gate and up projections of a MoE layer share the expert routing and the broadcast activations,
// so the second one reuses the expert maps and the quantized activations of the first (GGML_HIP_MMQ_IDS_CACHE=0 off).
struct ggml_hip_mmq_ids_cache {
    void *  data = nullptr;
    size_t  size = 0;
    bool    valid = false;
    const ggml_tensor * ids  = nullptr;
    const ggml_tensor * src1 = nullptr;
    int64_t key[8] = {0};
    int     J      = 0; // tile width of the cached tile_spec (it depends on J, the other buffers do not)

    // returns nullptr when the buffer cannot grow (stream capture)
    char * get(size_t nbytes, cudaStream_t stream) {
        if (size < nbytes) {
            hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
            CUDA_CHECK(hipStreamIsCapturing(stream, &status));
            if (status != hipStreamCaptureStatusNone) {
                return nullptr;
            }
            if (data) {
                CUDA_CHECK(cudaFree(data));
            }
            CUDA_CHECK(cudaMalloc(&data, nbytes));
            size = nbytes;
        }
        return static_cast<char *>(data);
    }

    bool hit(const ggml_tensor * ids_, const ggml_tensor * src1_, const int64_t (&key_)[8]) const {
        if (!valid || !ggml_hip_mmvq_cache::same_data(ids, ids_) || !ggml_hip_mmvq_cache::same_data(src1, src1_)) {
            return false;
        }
        for (int i = 0; i < 8; ++i) {
            if (key[i] != key_[i]) {
                return false;
            }
        }
        return true;
    }

    void set(const ggml_tensor * ids_, const ggml_tensor * src1_, const int64_t (&key_)[8]) {
        ids  = ids_;
        src1 = src1_;
        for (int i = 0; i < 8; ++i) {
            key[i] = key_[i];
        }
        valid = true;
    }

    void reset() {
        valid = false;
    }

    void invalidate_write(const ggml_tensor * dst) {
        if (!valid) {
            return;
        }
        const uintptr_t b = reinterpret_cast<uintptr_t>(dst->data);
        for (const ggml_tensor * t : {ids, src1}) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(t->data);
            if (a < b + ggml_nbytes(dst) && b < a + ggml_nbytes(t)) {
                valid = false;
            }
        }
    }
};
#endif

#if defined(GGML_USE_HIP)
// KV bounds of the RDNA4 prefill FlashAttention (fattn-rdna4.cu) depend only on the mask, so the attention layers of a graph
// share them: valid within one graph evaluation until a node writes over the mask (GGML_HIP_FA_BOUNDS_CACHE=0 off).
struct ggml_hip_fa_bounds_cache {
    static constexpr int    n_slots  = 2;
    static constexpr size_t capacity = 1 << 16; // int2 entries per slot

    void *       data[n_slots]       = {nullptr};
    const char * mask[n_slots]       = {nullptr};
    size_t       mask_bytes[n_slots] = {0};
    int64_t      key[n_slots][6]     = {};
    bool         valid[n_slots]      = {};
    int          next = 0;

    int find(const char * mask_, const int64_t (&key_)[6]) const {
        for (int k = 0; k < n_slots; ++k) {
            if (valid[k] && mask[k] == mask_ && std::equal(key_, key_ + 6, key[k])) {
                return k;
            }
        }
        return -1;
    }

    // Returns the buffer of a slot for these bounds, or nullptr if it cannot be allocated (stream capture).
    int2 * acquire(const char * mask_, const size_t mask_bytes_, const int64_t (&key_)[6], cudaStream_t stream) {
        const int k = next;
        if (!data[k]) {
            hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
            CUDA_CHECK(hipStreamIsCapturing(stream, &status));
            if (status != hipStreamCaptureStatusNone) {
                return nullptr;
            }
            CUDA_CHECK(cudaMalloc(&data[k], capacity*sizeof(int2)));
        }
        next          = (k + 1) % n_slots;
        mask[k]       = mask_;
        mask_bytes[k] = mask_bytes_;
        std::copy(key_, key_ + 6, key[k]);
        valid[k]      = true;
        return (int2 *) data[k];
    }

    void reset() {
        for (int k = 0; k < n_slots; ++k) {
            valid[k] = false;
        }
    }

    void invalidate_write(const ggml_tensor * dst) {
        const uintptr_t b = reinterpret_cast<uintptr_t>(dst->data);
        for (int k = 0; k < n_slots; ++k) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(mask[k]);
            if (valid[k] && a < b + ggml_nbytes(dst) && b < a + mask_bytes[k]) {
                valid[k] = false;
            }
        }
    }
};

// Host inputs of a graph split, uploaded by one kernel instead of one copy each (ggml_backend_cuda_set_tensors_gather_async).
// The data are copied to a slot of mapped, coherent pinned memory first, so the caller can overwrite them right away and
// the scheduler does not wait for the upload; a slot is reused once its kernel has finished (GGML_HIP_INPUT_GATHER=0 off).
struct ggml_hip_input_gather {
    static constexpr int    n_slots    = 4;
    static constexpr size_t slot_bytes = 1u << 20;

    uint8_t *   host = nullptr;
    uint8_t *   dev  = nullptr;
    cudaEvent_t done[n_slots] = {};
    bool        busy[n_slots] = {};
    int         next   = 0;
    bool        failed = false;
};
#endif

struct ggml_cuda_gdn_journal;

// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS = 0, // rows written in the current graph_compute call, 0: none
    GGML_CUDA_CONVERT_PARAM_TYPE  = 1, // ggml_type of the rows
};

// the convert scratch of a producer, or nullptr; only the MUL of a fused RMS_NORM -> MUL has one
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if (producer->op != GGML_OP_MUL || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
    return scratch;
}

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

#if defined(GGML_USE_HIP)
    ggml_hip_mmvq_cache mmvq_cache;
    ggml_hip_mmq_cache  mmq_cache;
    // Separate slots reuse the saturating f16 conversion of dense prefill inputs.
    ggml_hip_mmq_cache  mmdq_cache{size_t(80) << 20};
    ggml_hip_mmq_ids_cache mmq_ids_cache;
    ggml_hip_fa_bounds_cache fa_bounds_cache;
    ggml_hip_input_gather  input_gather;
    // prefill f32 projections run as one batched GEMM with a later sibling (see ggml_cuda_mul_mat_f32_pair)
    struct {
        void *              data    = nullptr;
        size_t              size    = 0;
        const ggml_tensor * partner = nullptr; // node whose result waits in data + offset
        size_t              offset  = 0;
    } f32_pair;
    // GATED_DELTA_NET nodes whose initial state gather (GET_ROWS of the recurrent cache) was skipped: the op reads the
    // state from the cache row instead. Filled and consumed during one graph evaluation.
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> gdn_deferred_gather;
    std::shared_ptr<ggml_cuda_gdn_journal> gdn_journal;
#endif

    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            memset(scratch->op_params, 0, sizeof(scratch->op_params));
        }
        convert_written.clear();
    }

#ifdef USE_CUDA_GRAPH
    // Cache each first node and optional short-graph token count separately.
    std::unordered_map<ggml_cuda_graph_key, std::unique_ptr<ggml_cuda_graph>, ggml_cuda_graph_key_hash> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(const ggml_cuda_graph_key & graph_key, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }
};
