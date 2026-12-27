#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/convert.cuh"
#include "graph.cuh" // ggml_cuda_stream_context (the journal checks for concurrent streams)
#include "mma.cuh"
#include "ggml-cuda/norm.cuh"

#include <cstdint>

struct ggml_cuda_gdn_journal_record {
    const float * state_in;
    float * state_out;
    float * log;
    int64_t slot_stride;
    int heads;
    int tokens;
    int slots;
    int valid;
};

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

#if defined(GGML_USE_HIP)
struct ggml_cuda_gdn_journal {
    struct entry {
        size_t offset;
        int index;
    };
    int device = 0;
    bool enabled = false;
    bool recording = false;
    bool graph_recording = false;
    bool pending = false;
    size_t capacity = 0;
    float * log = nullptr;
    ggml_cuda_gdn_journal_record * records = nullptr;
    int count = 0;
    int heads = 0;
    int tokens = 0;
    std::unordered_map<const ggml_tensor *, entry> entries;

    ~ggml_cuda_gdn_journal() {
        ggml_cuda_set_device(device);
        if (log) { CUDA_CHECK(cudaFree(log)); }
        if (records) { CUDA_CHECK(cudaFree(records)); }
    }
};
#endif

// the scale of rms_norm_f32<T, 32, 1, true> for a row of 128 values, with the same order of the sums
template <typename T>
static __device__ __forceinline__ float gdn_rms_norm_scale(const T * row, const int lane, const float eps) {
    const float4 x = rms_norm_load4(row, lane % 32);
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

// T: type of q, k and v
// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <typename T, int S_v, bool KDA, bool keep_rs_t, int columns_per_block = 4, int column_lanes = 0, bool indexed = false, bool deferred = false, bool replay = false, bool prologue = false>
__global__ void __launch_bounds__((column_lanes ? column_lanes : (ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v)) * columns_per_block, 2)
gated_delta_net_cuda(const T *     q,
                                     const T *     k,
                                     const T *     v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const int32_t * state_indices, int64_t state_row_stride,
                                     ggml_cuda_gdn_journal_record * record = nullptr, float * journal = nullptr, const gdn_replay_args rep = {}) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128), "the prologue is for S_v 128 without KDA");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    // Each lane group owns one column.
    const int      lane     = threadIdx.x;
    const int      col      = blockIdx.z * blockDim.y + threadIdx.y;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = (indexed ? int64_t(state_indices[sequence]) * state_row_stride : sequence * H * S_v * S_v) + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    if constexpr (deferred) {
        static_assert(S_v == 128 && !KDA && keep_rs_t && column_lanes == 8 && indexed, "GDN journal requires the indexed scalar decode kernel");
        if (h_idx == 0 && col == 0 && lane == 0) {
            *record = {curr_state + state_in_offset, state, journal, state_slot_stride, int(H), int(n_tokens), K, 1};
        }
    }
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int warp_size = column_lanes ? column_lanes : (ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v);
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * warp_size + lane;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * warp_size + lane];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * warp_size + lane] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<warp_size>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * warp_size + lane] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const T * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;
        if constexpr (deferred) {
            float * log_t = journal + (int64_t(t)*H + h_idx)*(2*S_v + 2);
            if (col == 0) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    const int i = r*warp_size + lane;
                    log_t[i] = k_t[i];
                }
            }
        }

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            k_reg[r] = ggml_cuda_cast<float>(k_t[i]);
            q_reg[r] = ggml_cuda_cast<float>(q_t[i]);
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for, to T
            const auto round_t = [](const float x) { return ggml_cuda_cast<float>(ggml_cuda_cast<T>(x)); };
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            const float scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = round_t(scale_k * k_reg[r]);
                k_reg[r] = round_t(k_reg[r] * rep.qk_scale);
                q_reg[r] = round_t(scale_q * q_reg[r]);
                q_reg[r] = round_t(q_reg[r] * rep.qk_scale);
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * warp_size + lane] = k_reg[r];
                    }
                }
                if (lane == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = ggml_cuda_cast<float>(v_t[col]);
                }
                if (first && lane == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
            if constexpr (column_lanes == 8) {
                static_assert(S_v == 128, "Virtual wave reduction requires S_v=128");
                float partial[4] = {};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        partial[v] += s_shard[4 * r + v] * k_reg[4 * r + v];
                    }
                }
                // Preserve the original XOR-16 and XOR-8 reduction stages.
                kv_shard = (partial[0] + partial[2]) + (partial[1] + partial[3]);
            } else {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    kv_shard += s_shard[r] * k_reg[r];
                }
            }
            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - g_val * kv_col) * beta_val;
            if constexpr (deferred) {
                if (lane == 0) {
                    float * log_t = journal + (int64_t(t)*H + h_idx)*(2*S_v + 2);
                    log_t[S_v + col] = delta_col;
                    if (col == 0) { log_t[2*S_v] = g_val; }
                }
            }

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
            float partial[4] = {};
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                if constexpr (column_lanes == 8) {
                    partial[r % 4] += s_shard[r] * q_reg[r];
                } else {
                    attn_partial += s_shard[r] * q_reg[r];
                }
            }
            if constexpr (column_lanes == 8) {
                attn_partial = (partial[0] + partial[2]) + (partial[1] + partial[3]);
            }

            float attn_col = warp_reduce_sum<warp_size, true>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * warp_size + lane]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<warp_size, true>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t && !deferred) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * warp_size + lane;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * warp_size + lane;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

#if defined(GGML_USE_HIP)
static __global__ void __launch_bounds__(64)
gated_delta_net_journal_commit(const ggml_cuda_gdn_journal_record * records, int rollback, bool all_snapshots) {
    const ggml_cuda_gdn_journal_record record = records[blockIdx.z];
    const int h = blockIdx.x, col = 8*blockIdx.y + threadIdx.y, lane = threadIdx.x;
    if (!record.valid || h >= record.heads) { return; }
    const int accepted = all_snapshots ? record.tokens : record.tokens - rollback;
    float s[16];
    const int64_t offset = (int64_t(h)*128 + col)*128;
#pragma unroll
    for (int r = 0; r < 16; ++r) { s[r] = record.state_in[offset + 8*r + lane]; }
    for (int t = 0; t < accepted; ++t) {
        const float * input = record.log + (int64_t(t)*record.heads + h)*258;
        // Replay the original F32 update factors; no reduction or decay is recomputed.
        const float decay = input[256];
        const float delta = input[128 + col];
#pragma unroll
        for (int r = 0; r < 16; ++r) { s[r] = decay*s[r] + input[8*r + lane]*delta; }
        if (all_snapshots) {
            const int slot = record.tokens - 1 - t;
            if (slot < record.slots) {
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    record.state_out[int64_t(slot)*record.slot_stride + offset + 8*r + lane] = s[r];
                }
            }
        }
    }
    if (!all_snapshots) {
#pragma unroll
        for (int r = 0; r < 16; ++r) { record.state_out[offset + 8*r + lane] = s[r]; }
    }
}

bool ggml_cuda_gdn_journal_pending(const ggml_backend_cuda_context & ctx) {
    return ctx.gdn_journal && ctx.gdn_journal->pending;
}

bool ggml_cuda_gdn_journal_commit(ggml_backend_cuda_context & ctx, int rollback, bool all_snapshots) {
    if (!ggml_cuda_gdn_journal_pending(ctx)) { return false; }
    auto & journal = *ctx.gdn_journal;
    if (rollback < 0 || rollback > journal.tokens) { return false; }
    ggml_cuda_set_device(ctx.device);
    gated_delta_net_journal_commit<<<dim3(journal.heads, 16, journal.count), dim3(8, 8), 0, ctx.stream()>>>(
        journal.records, rollback, all_snapshots);
    CUDA_CHECK(cudaGetLastError());
    journal.pending = false;
    return true;
}

bool ggml_cuda_gdn_journal_enable(ggml_backend_cuda_context & ctx, bool enabled) {
    if (!ctx.gdn_journal) {
        if (!enabled) { return true; }
        ctx.gdn_journal = std::make_shared<ggml_cuda_gdn_journal>();
        ctx.gdn_journal->device = ctx.device;
    }
    auto & journal = *ctx.gdn_journal;
    if (journal.enabled != enabled) {
        ggml_cuda_gdn_journal_commit(ctx, 0, true);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
#ifdef USE_CUDA_GRAPH
        ctx.cuda_graphs.clear();
#endif
        journal.enabled = enabled;
    }
    return true;
}

static bool ggml_cuda_gdn_journal_prepare_impl(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, bool all_fused) {
    if (!ctx.gdn_journal) { return false; }
    // A missed caller barrier must retain the complete snapshot contract.
    ggml_cuda_gdn_journal_commit(ctx, 0, true);
    auto & journal = *ctx.gdn_journal;
    journal.recording = false;
    journal.entries.clear();
    journal.count = 0;
    journal.heads = 0;
    journal.tokens = 0;
    if (!journal.enabled || !all_fused || !ctx.stream_context().concurrent_events.empty() ||
            !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) { return false; }
    size_t floats = 0;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (node->op != GGML_OP_GATED_DELTA_NET) { continue; }
        const ggml_tensor * v = node->src[2];
        const int slots = ggml_get_op_params_i32(node, 0);
        if (node->type != GGML_TYPE_F32 || v->ne[0] != 128 || v->ne[1] < 1 || v->ne[1] > 128 ||
                v->ne[2] < 1 || v->ne[2] > 4 || v->ne[3] != 1 || node->src[3]->ne[0] != 1 ||
                slots < v->ne[2] || slots <= 1 || journal.count >= 256 ||
                (journal.tokens != 0 && journal.tokens != v->ne[2])) {
            journal.entries.clear();
            return false;
        }
        journal.entries.emplace(node, ggml_cuda_gdn_journal::entry{floats, journal.count++});
        floats += size_t(4)*v->ne[1]*258;
        journal.heads = std::max(journal.heads, int(v->ne[1]));
        journal.tokens = int(v->ne[2]);
    }
    if (journal.count == 0) { return false; }
    if (floats > journal.capacity) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
#ifdef USE_CUDA_GRAPH
        ctx.cuda_graphs.clear();
#endif
        if (journal.log) { CUDA_CHECK(cudaFree(journal.log)); }
        CUDA_CHECK(cudaMalloc(&journal.log, floats*sizeof(float)));
        journal.capacity = floats;
    }
    if (!journal.records) {
        CUDA_CHECK(cudaMalloc(&journal.records, 256*sizeof(ggml_cuda_gdn_journal_record)));
    }
    CUDA_CHECK(cudaMemsetAsync(journal.records, 0, journal.count*sizeof(ggml_cuda_gdn_journal_record), ctx.stream()));
    journal.recording = true;
    return true;
}

bool ggml_cuda_gdn_journal_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, bool all_fused) {
    const bool recording = ggml_cuda_gdn_journal_prepare_impl(ctx, graph, all_fused);
    if (ctx.gdn_journal && ctx.gdn_journal->graph_recording != recording) {
        // Captured kernels must agree with the preflight result even when graph shapes are unchanged.
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
#ifdef USE_CUDA_GRAPH
        ctx.cuda_graphs.clear();
#endif
        ctx.gdn_journal->graph_recording = recording;
    }
    return recording;
}

void ggml_cuda_gdn_journal_finish(ggml_backend_cuda_context & ctx) {
    if (ctx.gdn_journal && ctx.gdn_journal->recording) {
        ctx.gdn_journal->pending = true;
        ctx.gdn_journal->recording = false;
    }
}

// Chunked prefill (RDNA4, S_v = 128, scalar log decay g <= 0, final state only). Per chunk of C = 64 tokens and head:
//   gamma_t = exp(b_t), b = inclusive cumsum of g in the chunk; A[t][s] = beta_t gamma_t/gamma_s k_t.k_s (s < t).
//   U = (I + A)^-1 [beta gamma K | beta V] = [-W' | U0] (forward substitution, f32).
//   Per column group of the state: U = U0 - W S, O = (gamma Q) S + P U with P[t][s] = gamma_t/gamma_s q_t.k_s (s <= t),
//   S' = gamma_C S + Kt^T U with Kt[s] = gamma_C/gamma_s k_s. Matrix products use f16 WMMA with f32 accumulation.
namespace gdn_chunk {
constexpr int C  = 64;
constexpr int D  = 128;
// Per (chunk, head) scratch, halves unless noted.
constexpr size_t off_W   = 0;                         // -W'   [C][D]  f16 row-major
constexpr size_t off_Q   = off_W + C*D*2;             // gamma Q [C][D] f16 row-major
constexpr size_t off_KT  = off_Q + C*D*2;             // Kt^T  [D][C]  f16 row-major
constexpr size_t off_P   = off_KT + D*C*2;            // P, lower triangle of 16x16 tiles
constexpr size_t p_tiles = (C/16)*(C/16 + 1)/2;
constexpr size_t off_U0  = off_P + p_tiles*16*16*2;     // U0^T  [D][C]  f32
constexpr size_t off_G   = off_U0 + D*C*4;            // gamma_C f32
constexpr size_t off_KT_lo = off_G + 256;            // Kt^T residual [D][C] f16
constexpr size_t stride    = off_KT_lo + D*C*2;

// The scan never reads tiles above the diagonal. Keep each diagonal tile
// intact, including its individually masked elements.
static __device__ __forceinline__ int p_offset(int row, int col) {
    return (row*(row + 1)/2 + col)*16*16;
}
}

template <int tile_mode, bool similarity>
static __global__ void __launch_bounds__(256)
gated_delta_net_chunk_prepare(const float * q, const float * k, const float * v, const float * g, const float * beta,
        char * scratch, int64_t H, int64_t n_tokens, int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3, const uint3 neqk1_magic, const uint3 rq3_magic, int n_chunks, int * growth_flag) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    using namespace ggml_cuda_mma;
    using namespace gdn_chunk;
    typedef tile<16,  8, half2, DATA_LAYOUT_I_MAJOR> tile_AB;
    typedef tile<16, 16, float, DATA_LAYOUT_J_MAJOR> tile_D;
    constexpr int LK = D + 8; // row stride of [C][D] f16 tiles
    constexpr int LT = C + 8; // row stride of [D][C] and [C][C] f16 tiles

    const int chunk = blockIdx.x, h = blockIdx.y, seq = blockIdx.z;
    // The mma tile helpers index lanes by threadIdx.x: 32 x 8 block, one warp per threadIdx.y.
    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp*32 + lane;
    const uint32_t iq1 = fastmodulo(h, neqk1_magic);
    const uint32_t iq3 = fastdiv(seq, rq3_magic);
    const int64_t t0 = int64_t(chunk)*C;

    // Region 0: K [C][LK] f16, later V^T [D][LT] f16.   Region 1: Q [C][LK] f16, later K^T [D][LT] f16.
    // Region 2: A [C][C+4] f32, later T diag(beta gamma) and T diag(beta) as [C][LT] f16.
    constexpr int bytes0 = (C*LK > D*LT ? C*LK : D*LT) * 2;
    constexpr int bytes2 = (C*(C + 4)*4 > 2*C*LT*2 ? C*(C + 4)*4 : 2*C*LT*2);
    __shared__ __attribute__((aligned(16))) char smem[2*bytes0 + bytes2];
    half  * sK  = (half  *) smem;
    half  * sVT = (half  *) smem;
    half  * sQ  = (half  *) (smem + bytes0);
    half  * sKT = (half  *) (smem + bytes0);
    float * sA  = (float *) (smem + 2*bytes0);
    half  * sT1 = (half  *) (smem + 2*bytes0);
    half  * sT2 = sT1 + C*LT;
    __shared__ float sb[C], sgam[C], sbeta[C];
    __shared__ float sratio[similarity ? 2*C : 1];
    __shared__ int use_similarity;

    char * out = scratch + (int64_t(seq)*H + h)*n_chunks*stride + int64_t(chunk)*stride;

    if (tid < C) {
        const int64_t t = t0 + tid;
        const bool valid = t < n_tokens;
        sbeta[tid] = valid ? beta[seq*sb3 + t*sb2 + h*sb1] : 0.0f;
        sb[tid]    = valid ? g   [seq*sb3 + t*sb2 + h*sb1] : 0.0f;
    }
    // Rows past the end read the last token and are zeroed: branch free loads the compiler can batch.
    const int64_t t_last = n_tokens - 1;
#pragma unroll 8
    for (int e = tid; e < C*D; e += 256) {
        const int t = e / D, i = e % D;
        const int64_t tt = t0 + t;
        const int64_t tc = tt < n_tokens ? tt : t_last;
        const float m  = tt < n_tokens ? 1.0f : 0.0f;
        const float kv = k[iq3*sq3 + tc*sq2 + iq1*sq1 + i];
        const float qv = q[iq3*sq3 + tc*sq2 + iq1*sq1 + i];
        sK[t*LK + i] = __float2half(m*kv);
        sQ[t*LK + i] = __float2half(m*qv);
    }
    __syncthreads();
    if (tid == 0) {
        // The chunked form multiplies by exp(b_t - b_s), s < t: it is only used for decaying gates (g <= 0, as in the models).
        // A head whose gates grow in any chunk takes the recurrent fallback in the scan kernel.
        float acc = 0.0f, lowest = 0.0f, growth = 0.0f;
        for (int t = 0; t < C; ++t) {
            acc += sb[t];
            sb[t] = acc;
            growth = fmaxf(growth, acc - lowest);
            lowest = fminf(lowest, acc);
        }
        if (growth > 0.0f) {
            atomicOr(growth_flag + seq*H + h, 1);
        }
        if constexpr (similarity) {
            // Bound both diagonal factors. Growing or strongly decaying chunks use the original solve.
            use_similarity = growth == 0.0f && isfinite(acc) && acc >= -16.0f;
        }
    }
    __syncthreads();
    if (tid < C) {
        sgam[tid] = expf(sb[tid]);
        if constexpr (similarity) {
            const float centered = sb[tid] - 0.5f*sb[C - 1];
            sratio[tid] = use_similarity ? expf(centered) : 1.0f;
            sratio[C + tid] = use_similarity ? expf(-centered) : 1.0f;
        }
    }
    __syncthreads();

    // Whole tiles above the diagonal have no consumers. Diagonal tiles retain their element masks.
    half * P = (half *) (out + off_P);
    constexpr int n_tiles = tile_mode == 0 ? 32 : tile_mode == 1 ? 20 : 10;
    for (int tile_idx = warp; tile_idx < n_tiles; tile_idx += 8) {
        const bool is_q = tile_mode == 0 ? tile_idx >= 16 : tile_idx >= 10;
        const int triangular_idx = tile_idx % 10;
        const int triangular_row = triangular_idx < 1 ? 0 : triangular_idx < 3 ? 1 : triangular_idx < 6 ? 2 : 3;
        const int tb = tile_mode == 0 ? (tile_idx % 16) / 4 : triangular_row;
        const int sbk = tile_mode == 0 ? tile_idx % 4 : triangular_idx - triangular_row*(triangular_row + 1)/2;
        tile_D acc;
        tile_D acc_q;
#pragma unroll
        for (int kb = 0; kb < D/16; ++kb) {
            tile_AB a, bt;
            const half2 * pa = (const half2 *) (((tile_mode != 2 && is_q) ? sQ : sK) + (16*tb + lane % 16)*LK + 16*kb + 8*(lane / 16));
            const half2 * pb = (const half2 *) (sK + (16*sbk + lane % 16)*LK + 16*kb + 8*(lane / 16));
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                a.x[l]  = pa[l];
                bt.x[l] = pb[l];
            }
            mma(acc, a, bt);
            if constexpr (tile_mode == 2) {
                const half2 * pq = (const half2 *) (sQ + (16*tb + lane % 16)*LK + 16*kb + 8*(lane / 16));
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    a.x[l] = pq[l];
                }
                mma(acc_q, a, bt);
            }
        }
#pragma unroll
        for (int l = 0; l < tile_D::ne; ++l) {
            const int t = 16*tb + tile_D::get_i(l), s = 16*sbk + tile_D::get_j(l);
            const float decay = s <= t ? expf(sb[t] - sb[s]) : 0.0f;
            if ((tile_mode == 2 || is_q) && sbk <= tb) {
                const int idx = p_offset(tb, sbk) + tile_D::get_i(l)*16 + tile_D::get_j(l);
                P[idx] = __float2half(decay * (tile_mode == 2 ? acc_q.x[l] : acc.x[l]));
            }
            if (tile_mode == 2 || !is_q) {
                const float solve_decay = similarity && use_similarity ? 1.0f : decay;
                sA[t*(C + 4) + s] = s < t ? sbeta[t] * solve_decay * acc.x[l] : 0.0f;
            }
        }
    }
    // gamma Q to global while Q is still in SRAM.
    half * Qg = (half *) (out + off_Q);
#pragma unroll 8
    for (int e = tid; e < C*D; e += 256) {
        const int t = e / D, i = e % D;
        Qg[t*D + i] = __float2half(sgam[t] * __half2float(sQ[t*LK + i]));
    }
    __syncthreads();

    // T = (I + A)^-1 column by column, 4 lanes per column split the sums: lane p keeps xs[m] = T[4m + p][col].
    float xs[C/4];
    const int col = tid / 4, p = tid % 4;
#pragma unroll
    for (int m = 0; m < C/4; ++m) {
        xs[m] = 4*m + p == col ? 1.0f : 0.0f;
    }
#pragma unroll
    for (int t = 1; t < C; ++t) {
        float part = 0.0f;
#pragma unroll
        for (int m = 0; m < (t + 3)/4; ++m) {
            if (4*m + p < t) {
                part += sA[t*(C + 4) + 4*m + p] * xs[m];
            }
        }
        part += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(part);
        part += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(part);
        if (t > col && (t % 4) == p) {
            xs[t/4] = -part;
        }
    }
    // K^T into region 1 (Q is no longer needed), with the Kt^T store to global.
    half * KT    = (half *) (out + off_KT);
    half * KT_lo = (half *) (out + off_KT_lo);
    const float gC = sgam[C - 1];
    // All reads of A have finished at this barrier. Reuse its region and K's
    // for the two halves of the decayed key. Read consecutive channels and
    // transpose in LDS so both global loads and stores are contiguous.
    __syncthreads();
#pragma unroll 8
    for (int e = tid; e < C*D; e += 256) {
        const int t = e / D, i = e % D;
        const int64_t tt = t0 + t;
        const float kv = k[iq3*sq3 + (tt < n_tokens ? tt : t_last)*sq2 + iq1*sq1 + i];
        const float k0 = tt < n_tokens ? kv : 0.0f;
        const float kt = expf(sb[C - 1] - sb[t])*k0;
        const half hi = __float2half(kt);
        sKT[i*LT + t] = __float2half((tt < n_tokens ? 1.0f : 0.0f)*kv);
        sK[i*LT + t] = hi;
        sT1[i*LT + t] = __float2half(kt - __half2float(hi));
    }
    __syncthreads();
#pragma unroll
    for (int e = 8*tid; e < C*D; e += 8*256) {
        const int t = e % C, i = e / C;
        ggml_cuda_memcpy_1<16>(KT + e, sK + i*LT + t);
        ggml_cuda_memcpy_1<16>(KT_lo + e, sT1 + i*LT + t);
    }
    __syncthreads();
    // V^T into region 0 (K is no longer needed); T diag(beta gamma) and T diag(beta) into region 2 (A is no longer needed).
#pragma unroll 8
    for (int e = tid; e < C*D; e += 256) {
        const int t = e / D, j = e % D;
        const int64_t tt = t0 + t;
        const int64_t tc = tt < n_tokens ? tt : t_last;
        const float m = tt < n_tokens ? 1.0f : 0.0f;
        sVT[j*LT + t] = __float2half(m*v[seq*sv3 + tc*sv2 + h*sv1 + j]);
    }
#pragma unroll
    for (int m = 0; m < C/4; ++m) {
        const int t = 4*m + p;
        if (similarity && use_similarity) {
            const float xbeta = xs[m] * sbeta[col];
            sT1[t*LT + col] = __float2half(xbeta * sgam[t]);
            sT2[t*LT + col] = __float2half(t == col ? 0.0f : xbeta * sratio[t] * sratio[C + col]);
        } else {
            sT1[t*LT + col] = __float2half(xs[m] * sbeta[col] * sgam[col]);
            sT2[t*LT + col] = __float2half(t == col ? 0.0f : xs[m] * sbeta[col]);
        }
    }
    __syncthreads();

    // W' = -T diag(beta gamma) K and U0 = T diag(beta) V: 32 output tiles each, 8 per warp.
    half  * W   = (half  *) (out + off_W);
    float * U0T = (float *) (out + off_U0);
    for (int tile_idx = warp; tile_idx < 64; tile_idx += 8) {
        const bool is_v = tile_idx >= 32;
        const int tb = (tile_idx % 32) / 8, nb = (tile_idx % 32) % 8;
        const half * TA = is_v ? sT2 : sT1;
        const half * BT = is_v ? sVT : sKT;
        tile_D acc;
#pragma unroll
        for (int kb = 0; kb <= tb; ++kb) { // T is lower triangular
            tile_AB a, bt;
            const half2 * pa = (const half2 *) (TA + (16*tb + lane % 16)*LT + 16*kb + 8*(lane / 16));
            const half2 * pb = (const half2 *) (BT + (16*nb + lane % 16)*LT + 16*kb + 8*(lane / 16));
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                a.x[l]  = pa[l];
                bt.x[l] = pb[l];
            }
            mma(acc, a, bt);
        }
        const int n = 16*nb + tile_D::get_j(0);
        if (is_v) {
            // The unit diagonal dominates U0. Accumulate beta*V without rounding both operands to f16.
#pragma unroll
            for (int l = 0; l < tile_D::ne; ++l) {
                const int t = 16*tb + tile_D::get_i(l);
                const int64_t tt = t0 + t;
                if (tt < n_tokens) {
                    acc.x[l] += sbeta[t]*v[seq*sv3 + tt*sv2 + h*sv1 + n];
                }
            }
            // 8 consecutive t per lane.
            float4 * dst4 = (float4 *) (U0T + n*C + 16*tb + tile_D::get_i(0));
            dst4[0] = make_float4(acc.x[0], acc.x[1], acc.x[2], acc.x[3]);
            dst4[1] = make_float4(acc.x[4], acc.x[5], acc.x[6], acc.x[7]);
        } else {
#pragma unroll
            for (int l = 0; l < tile_D::ne; ++l) {
                W[(16*tb + tile_D::get_i(l))*D + n] = __float2half(-acc.x[l]);
            }
        }
    }
    if (tid == 0) {
        *(float *) (out + off_G) = gC;
    }
#else
    GGML_UNUSED_VARS(q, k, v, g, beta, scratch, H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, n_chunks,
        growth_flag);
    NO_DEVICE_CODE;
#endif
}

// One wave per (head, group of 16 state columns); the state stays in registers as f32 tiles.
static __global__ void __launch_bounds__(32)
gated_delta_net_chunk_scan(const char * scratch, const float * curr_state, float * dst, float * state,
        int64_t H, int64_t n_tokens, int n_chunks, float scale, const int * growth_flag,
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1, int64_t sv2, int64_t sv3, int64_t sb1, int64_t sb2, int64_t sb3,
        const uint3 neqk1_magic, const uint3 rq3_magic) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    using namespace ggml_cuda_mma;
    using namespace gdn_chunk;
    typedef tile<16,  8, half2, DATA_LAYOUT_I_MAJOR> tile_AB;
    typedef tile<16, 16, float, DATA_LAYOUT_J_MAJOR> tile_D;

    const int h = blockIdx.x, J0 = 16*blockIdx.y, seq = blockIdx.z;
    const int lane = threadIdx.x;
    const int j = lane % 16, ihalf = 8*(lane / 16);

    // S[b] holds rows i = 16b + ihalf + l of column J0 + j (state stored transposed: M[col][i] = S[i][col]).
    tile_D S[D/16];
    const float * s_in = curr_state + (int64_t(seq)*H + h)*D*D + int64_t(J0 + j)*D;
#pragma unroll
    for (int b = 0; b < D/16; ++b) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            S[b].x[l] = s_in[16*b + ihalf + l];
        }
    }

    if (growth_flag[seq*H + h]) {
        // Recurrent fallback: lanes j and j+16 hold 64 rows each of column J0 + j.
        const uint32_t iq1 = fastmodulo(h, neqk1_magic);
        const uint32_t iq3 = fastdiv(seq, rq3_magic);
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float * k_t = k + iq3*sq3 + t*sq2 + iq1*sq1;
            const float * q_t = q + iq3*sq3 + t*sq2 + iq1*sq1;
            const int64_t gb = seq*sb3 + t*sb2 + h*sb1;
            const float g_val = expf(g[gb]);
            const float beta_val = beta[gb];
            float kv = 0.0f;
#pragma unroll
            for (int b = 0; b < D/16; ++b) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    kv += S[b].x[l] * k_t[16*b + ihalf + l];
                }
            }
            kv += ggml_cuda_shfl_xor(kv, 16, WARP_SIZE);
            const float delta = (v[seq*sv3 + t*sv2 + h*sv1 + J0 + j] - g_val*kv) * beta_val;
            float o = 0.0f;
#pragma unroll
            for (int b = 0; b < D/16; ++b) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    S[b].x[l] = g_val*S[b].x[l] + k_t[16*b + ihalf + l]*delta;
                    o += S[b].x[l] * q_t[16*b + ihalf + l];
                }
            }
            o += ggml_cuda_shfl_xor(o, 16, WARP_SIZE);
            if (lane < 16) {
                dst[((int64_t(seq)*n_tokens + t)*H + h)*D + J0 + j] = o * scale;
            }
        }
        float * s_out = state + (int64_t(seq)*H + h)*D*D + int64_t(J0 + j)*D;
#pragma unroll
        for (int b = 0; b < D/16; ++b) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                s_out[16*b + ihalf + l] = S[b].x[l];
            }
        }
        return;
    }

    const auto to_B = [](const tile_D & t) {
        tile_AB r;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            r.x[l] = make_half2(t.x[2*l], t.x[2*l + 1]);
        }
        return r;
    };
    const auto load_A = [&](const half * M, const int ld, const int r0, const int k0) {
        tile_AB a;
        const half2 * p = (const half2 *) (M + (r0 + lane % 16)*ld + k0 + ihalf);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            a.x[l] = p[l];
        }
        return a;
    };

    for (int c = 0; c < n_chunks; ++c) {
        const char * in = scratch + (int64_t(seq)*H + h)*n_chunks*stride + int64_t(c)*stride;
        const half  * W   = (const half  *) (in + off_W);
        const half  * Qg  = (const half  *) (in + off_Q);
        const half  * KT  = (const half  *) (in + off_KT);
        const half  * KT_lo = (const half *) (in + off_KT_lo);
        const half  * P   = (const half  *) (in + off_P);
        const float * U0T = (const float *) (in + off_U0) + (J0 + j)*C;
        const float gC = *(const float *) (in + off_G);

        tile_AB SB[D/16];
#pragma unroll
        for (int b = 0; b < D/16; ++b) {
            SB[b] = to_B(S[b]);
        }

        // U = U0 - W S
        tile_D U[C/16];
#pragma unroll
        for (int tb = 0; tb < C/16; ++tb) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                U[tb].x[l] = U0T[16*tb + ihalf + l];
            }
#pragma unroll
            for (int b = 0; b < D/16; ++b) {
                mma(U[tb], load_A(W, D, 16*tb, 16*b), SB[b]);
            }
        }
        tile_AB UB[C/16];
#pragma unroll
        for (int sb = 0; sb < C/16; ++sb) {
            UB[sb] = to_B(U[sb]);
        }

        // O = gamma Q S + P U, causal: P tiles above the diagonal are zero.
#pragma unroll
        for (int tb = 0; tb < C/16; ++tb) {
            tile_D O;
#pragma unroll
            for (int b = 0; b < D/16; ++b) {
                mma(O, load_A(Qg, D, 16*tb, 16*b), SB[b]);
            }
#pragma unroll
            for (int sb = 0; sb <= tb; ++sb) {
                mma(O, load_A(P + p_offset(tb, sb), 16, 0, 0), UB[sb]);
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int64_t t = int64_t(c)*C + 16*tb + ihalf + l;
                if (t < n_tokens) {
                    dst[((int64_t(seq)*n_tokens + t)*H + h)*D + J0 + j] = O.x[l] * scale;
                }
            }
        }

        // Correct both first-order f16 rounding terms in the state shared by subsequent chunks.
        tile_AB UB_lo[C/16];
#pragma unroll
        for (int sb = 0; sb < C/16; ++sb) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const float2 hi = __half22float2(UB[sb].x[l]);
                UB_lo[sb].x[l] = make_half2(U[sb].x[2*l] - hi.x, U[sb].x[2*l + 1] - hi.y);
            }
        }
        // S' = gamma_C S + Kt^T U
#pragma unroll
        for (int b = 0; b < D/16; ++b) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                S[b].x[l] *= gC;
            }
#pragma unroll
            for (int sb = 0; sb < C/16; ++sb) {
                const tile_AB kt = load_A(KT, C, 16*b, 16*sb);
                mma(S[b], kt, UB[sb]);
                mma(S[b], kt, UB_lo[sb]);
                mma(S[b], load_A(KT_lo, C, 16*b, 16*sb), UB[sb]);
            }
        }
    }

    float * s_out = state + (int64_t(seq)*H + h)*D*D + int64_t(J0 + j)*D;
#pragma unroll
    for (int b = 0; b < D/16; ++b) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            s_out[16*b + ihalf + l] = S[b].x[l];
        }
    }
#else
    GGML_UNUSED_VARS(scratch, curr_state, dst, state, H, n_tokens, n_chunks, scale, growth_flag, q, k, v, g, beta,
        sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic);
    NO_DEVICE_CODE;
#endif
}
#endif

template <typename T, bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const T *     q_d, const T *     k_d, const T *     v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, cudaStream_t stream,
        const int32_t * state_indices, int64_t state_row_stride, const gdn_replay_args & rep = {}, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int num_warps = 4;
    dim3      grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (!KDA && !keep_rs_t) {
        if (prologue) {
            GGML_ASSERT(S_v == 128);
            auto launch = [&](auto indexed) {
                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, 4, 0, indexed.value, false, replay, true>, launch_params,
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_indices, state_row_stride, nullptr, nullptr, rep);
            };
            if (state_indices) {
                launch(std::true_type{});
            } else {
                launch(std::false_type{});
            }
            return;
        }
    }
    GGML_ASSERT(!prologue);

    // Use smaller workgroups for state updates during decode on RDNA4.
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
#if defined(GGML_USE_HIP)
    static const bool prefill_clustered = []() {
        const char * env = getenv("GGML_HIP_GDN_PREFILL_GEOMETRY");
        return !env || std::atoi(env) == 3;
    }();
    if constexpr (!KDA) {
        if (prefill_clustered && GGML_CUDA_CC_IS_RDNA4(cc) && S_v == 128 && n_tokens >= 32 && !state_indices) {
            const ggml_cuda_kernel_launch_params params(dim3(H,n_seqs,16),dim3(8,8),0,stream);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128,false,keep_rs_t,8,8,false,false,replay>,params,
                q_d,k_d,v_d,g_d,b_d,s_d,dst_d,state_d,H,
                n_tokens,n_seqs,sq1,sq2,sq3,sv1,sv2,sv3,
                sb1,sb2,sb3,neqk1_magic,rq3_magic,scale,state_slot_stride,K,state_indices,state_row_stride,nullptr,nullptr,rep);
            return;
        }
    }
#endif
    if (GGML_CUDA_CC_IS_RDNA4(cc) && S_v == 128 && n_tokens <= 8) {
#if defined(GGML_USE_HIP)
        static const bool clustered = []() {
            const char * env = getenv("GGML_HIP_GDN_CLUSTER_EXACT");
            return !env || std::atoi(env) != 0;
        }();
        if constexpr (!KDA) {
            if ((clustered || state_indices) && n_tokens >= 1 && n_tokens <= 8) {
                const ggml_cuda_kernel_launch_params params(dim3(H, n_seqs, S_v / 8), dim3(8, 8, 1), 0, stream);
                if (state_indices) {
                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, keep_rs_t, 8, 8, true, false, replay>, params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_indices, state_row_stride, nullptr, nullptr, rep);
                } else {
                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, keep_rs_t, 8, 8, false, false, replay>, params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_indices, state_row_stride, nullptr, nullptr, rep);
                }
                return;
            }
        }
#endif
        const ggml_cuda_kernel_launch_params decode_params(dim3(H, n_seqs, S_v / 2), dim3(32, 2, 1), 0, stream);
        ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, KDA, keep_rs_t, 2, 0, false, false, replay>, decode_params,
            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
            n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_indices, state_row_stride, nullptr, nullptr, rep);
        return;
    }

    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 16, KDA, keep_rs_t, 4, 0, false, false, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_indices, state_row_stride, nullptr, nullptr, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 32, KDA, keep_rs_t, 4, 0, false, false, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_indices, state_row_stride, nullptr, nullptr, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 64, KDA, keep_rs_t, 4, 0, false, false, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_indices, state_row_stride, nullptr, nullptr, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, KDA, keep_rs_t, 4, 0, false, false, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_indices, state_row_stride, nullptr, nullptr, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T>
static ggml_cuda_gdn_mma_args<T> ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const T *) q->data,
        (const T *) k->data,
        (const T *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(T)),
        (int64_t) (q->nb[2] / sizeof(T)),
        (int64_t) (q->nb[3] / sizeof(T)),
        (int64_t) (v->nb[1] / sizeof(T)),
        (int64_t) (v->nb[2] / sizeof(T)),
        (int64_t) (v->nb[3] / sizeof(T)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    const auto mma_runs = [&](auto type_tag) {
        using T = decltype(type_tag);
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state_out = cache.data;
        return ggml_cuda_gdn_mma_supported(device, args);
    };
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:  return !mma_runs(float{});
        case GGML_TYPE_BF16: return !mma_runs(nv_bfloat16{});
        default:             return false;
    }
}

template <typename T>
static void ggml_cuda_op_gated_delta_net_t(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_tensor * gathered = nullptr, const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    // with a prologue the kernel reads what the q, k, g and beta nodes read
    const ggml_tensor * q_rows = pro ? pro->q : src_q;
    const ggml_tensor * k_rows = pro ? pro->k : src_k;
    GGML_ASSERT(q_rows->type == src_q->type && k_rows->type == src_q->type);
    const T *     q_d = (const T *) q_rows->data;
    const T *     k_d = (const T *) k_rows->data;
    const T *     v_d = (const T *) src_v->data;
    const float * g_d = pro ? pro->alpha : (const float *) src_g->data;
    const float * b_d = pro ? pro->beta  : (const float *) src_beta->data;

#if defined(GGML_USE_HIP)
    // the graph skipped the state gather of this op (ggml_cuda_gdn_gather_consumer): read the cache row directly
    if (!gathered) {
        const auto it = ctx.gdn_deferred_gather.find(dst);
        if (it != ctx.gdn_deferred_gather.end()) {
            gathered = it->second;
        }
    }
#endif
    const float * s_d = static_cast<const float *>(gathered ? gathered->src[0]->data : src_state->data);
    const int32_t * state_indices = gathered ? static_cast<const int32_t *>(gathered->src[1]->data) : nullptr;
    const int64_t state_row_stride = gathered ? gathered->src[0]->nb[1] / sizeof(float) : 0;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(q_rows));
    GGML_ASSERT(ggml_is_contiguous_rows(k_rows));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(q_rows, k_rows));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in elements (beta strides used for both g and beta offset computation)
    const int64_t sq1 = q_rows->nb[1] / sizeof(T);
    const int64_t sq2 = q_rows->nb[2] / sizeof(T);
    const int64_t sq3 = q_rows->nb[3] / sizeof(T);
    const int64_t sv1 = nbv1 / sizeof(T);
    const int64_t sv2 = nbv2 / sizeof(T);
    const int64_t sv3 = nbv3 / sizeof(T);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#if defined(GGML_USE_HIP)
    if (!dst->src[6] && ctx.gdn_journal && ctx.gdn_journal->recording) {
        const auto entry = ctx.gdn_journal->entries.find(dst);
        if (entry != ctx.gdn_journal->entries.end()) {
            // Graph preflight must guarantee these fusions for every recurrent layer.
            GGML_ASSERT(cache && state_indices && !kda && n_seqs == 1 && S_v == 128 && keep_rs);
            const ggml_cuda_kernel_launch_params params(dim3(H, 1, 16), dim3(8, 8), 0, stream);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, true, 8, 8, true, true>, params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, init_fastdiv_values(neqk1), init_fastdiv_values(rq3),
                scale, state_slot_stride, K, state_indices, state_row_stride,
                ctx.gdn_journal->records + entry->second.index, ctx.gdn_journal->log + entry->second.offset, gdn_replay_args{});
            return;
        }
    }
    if constexpr (std::is_same_v<T, float>) {
        // Chunked prefill: final state only, one state per sequence, scalar decay.
        static const bool chunked = [] {
            const char * env = getenv("GGML_HIP_GDN_CHUNKED");
            return !env || std::atoi(env) != 0;
        }();
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        // With snapshots (speculative decoding keeps the last K states) the chunks stop at a chunk boundary before the last
        // K tokens and the recurrent kernel finishes the tail from the intermediate state.
        const int64_t T1 = keep_rs ? ((n_tokens - K) / gdn_chunk::C) * gdn_chunk::C : n_tokens;
        // In replay mode, materialize the accepted prefix once before the parallel scan.
        // Verification needs deferred updates and must stay on the recurrent kernel.
        const bool can_replay = !rep.keep && !rep.st[0];
        if (!pro && (!src_pend || can_replay) && chunked && !kda && (!keep_rs || (n_seqs == 1 && T1 >= gdn_chunk::C)) && !state_indices && S_v == gdn_chunk::D &&
                n_tokens >= 256 && GGML_CUDA_CC_IS_RDNA4(cc)) {
            const int n_chunks = int((T1 + gdn_chunk::C - 1) / gdn_chunk::C);
            ggml_cuda_pool_alloc<char> scratch(ctx.pool(), size_t(n_seqs)*H*n_chunks*gdn_chunk::stride);
            ggml_cuda_pool_alloc<int>  growth_flag(ctx.pool(), n_seqs*H);
            CUDA_CHECK(cudaMemsetAsync(growth_flag.get(), 0, n_seqs*H*sizeof(int), stream));
            const uint3 neqk1_magic = init_fastdiv_values(neqk1);
            const uint3 rq3_magic   = init_fastdiv_values(rq3);
            ggml_cuda_pool_alloc<float> mid_state(ctx.pool(), keep_rs ? size_t(S_v)*S_v*H : 0);
            static const int prepare_mode = [] {
                const char * env = getenv("GGML_HIP_GDN_PREPARE");
                // Reuse the key fragment for both products on each of the ten causal tiles.
                const int mode = env ? std::atoi(env) : 2;
                return mode >= 0 && mode <= 2 ? mode : 0;
            }();
            static const bool similarity = [] {
                const char * env = getenv("GGML_HIP_GDN_SIMILARITY");
                return env && std::atoi(env) == 1;
            }();
    #define GGML_GDN_PREPARE(mode, sim) \
            gated_delta_net_chunk_prepare<mode, sim><<<dim3(n_chunks, H, n_seqs), dim3(32, 8), 0, stream>>>( \
                q_d, k_d, v_d, g_d, b_d, scratch.get(), H, T1, sq1, sq2, sq3, sv1, sv2, sv3, \
                sb1, sb2, sb3, neqk1_magic, rq3_magic, n_chunks, growth_flag.get())
            if (similarity) {
                if (prepare_mode == 2) { GGML_GDN_PREPARE(2, true); }
                else if (prepare_mode == 1) { GGML_GDN_PREPARE(1, true); }
                else { GGML_GDN_PREPARE(0, true); }
            } else {
                if (prepare_mode == 2) { GGML_GDN_PREPARE(2, false); }
                else if (prepare_mode == 1) { GGML_GDN_PREPARE(1, false); }
                else { GGML_GDN_PREPARE(0, false); }
            }
    #undef GGML_GDN_PREPARE
            CUDA_CHECK(cudaGetLastError());
            ggml_cuda_pool_alloc<float> replayed(ctx.pool());
            if (src_pend) {
                replayed.alloc(size_t(S_v)*S_v*H*n_seqs);
                gdn_replay_args rep_only = rep;
                rep_only.keep = true;
                launch_gated_delta_net<T, false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, replayed.get(),
                    S_v, H, 0, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3, scale,
                    state_slot_stride, K, stream, nullptr, 0, rep_only);
                CUDA_CHECK(cudaGetLastError());
            }
            gated_delta_net_chunk_scan<<<dim3(H, gdn_chunk::D/16, n_seqs), 32, 0, stream>>>(
                scratch.get(), src_pend ? replayed.get() : s_d, dst_d,
                keep_rs ? mid_state.get() : state_d, H, T1, n_chunks, scale, growth_flag.get(), q_d, k_d, v_d, g_d, b_d,
                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic);
            CUDA_CHECK(cudaGetLastError());
            if (keep_rs) {
                // One sequence: token offsets only.
                launch_gated_delta_net<T, false, true>(q_d + T1*sq2, k_d + T1*sq2, v_d + T1*sv2, g_d + T1*sb2, b_d + T1*sb2,
                    mid_state.get(), dst_d + T1*S_v*H, state_d, S_v, H, n_tokens - T1, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream, nullptr, 0);
            }
            return;
        }
    }
#endif

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<T, KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream, state_indices, state_row_stride, REP)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
        if (src_pend) {
            launch_gated_delta_net<T, false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream, state_indices, state_row_stride, rep, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<T, false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream, state_indices, state_row_stride, rep, /*prologue =*/ true);
        }
        return;
    }

    if (!src_pend && !state_indices) {
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (src_pend && !state_indices && !rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_tensor * gathered = nullptr, const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_gated_delta_net_t<float>(ctx, dst, cache, gathered, pro);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_gated_delta_net_t<nv_bfloat16>(ctx, dst, cache, gathered, pro);
            break;
        default:
            GGML_ABORT("unsupported type %s", ggml_type_name(dst->src[0]->type));
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

#if defined(GGML_USE_HIP)
void ggml_cuda_op_gdn_indexed(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gathered, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, cache, gathered);
}
#endif

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, nullptr, &pro);
}
