#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-model.h"
#include "llama-graph.h"

#include <algorithm>
#include <numeric>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

static void test_muse_nvfp4_cache() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_MUSE_GLIMMER, llama_model_default_params()));
    init_model(*model, 4);
    auto & hp = model->hparams;
    hp.n_embd_head_k_full = hp.n_embd_head_k_swa = 128;
    hp.n_embd_head_v_full = hp.n_embd_head_v_swa = 128;
    hp.n_head_arr.fill(32);
    hp.n_head_kv_arr.fill(2);
    hp.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hp.n_swa = 128;
    hp.set_swa_pattern(4);
    for (auto type : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_NVFP4 }) {
        llama_kv_cache_iswa cache(*model, false, type, type, false, false, false, true,
                1024, 1, 128, nullptr, nullptr, nullptr, nullptr);
        auto * base = cache.get_base();
        auto * swa  = cache.get_swa();
        const auto local_type = type == GGML_TYPE_NVFP4 ? GGML_TYPE_F16 : type;
        GGML_ASSERT(base->type_k() == type && base->type_v() == type);
        GGML_ASSERT(swa->type_k() == local_type && swa->type_v() == local_type);
        GGML_ASSERT(base->get_size() == 1024 && swa->get_size() == 256);
    }
}

static void test_muse_masks() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_MUSE_GLIMMER, llama_model_default_params()));
    init_model(*model, 1);
    constexpr int n = 96;
    constexpr int nk = 128;
    constexpr int window = 23;
    ggml_context_ptr ctx(ggml_init({ 4096, nullptr, true }));
    llm_attn_mask dense, reference, compact;
    dense.raw           = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, nk, n);
    reference.raw       = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, nk, n);
    compact.first_query = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, nk + 1);
    const auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(cpu)));
    GGML_ASSERT(buf);

    for (bool sliding : { false, true }) {
        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, nk, 2, sliding ? window : 0, sliding ? LLAMA_SWA_TYPE_STANDARD : LLAMA_SWA_TYPE_NONE,
                nullptr, nullptr, nullptr, nullptr);
        llama_batch_allocr alloc(1);
        auto batch = alloc.ubatch_reserve(n, 1);
        for (int i = 0; i < n; ++i) {
            batch.n_seq_id[i] = 1;
            batch.seq_id[i] = batch.seq_id_unq;
            batch.pos[i] = i;
        }
        const auto info = kv.find_slot(batch, false);
        GGML_ASSERT(!info.empty());
        kv.apply_ubatch(info, batch);
        if (!sliding) {
            auto tail = batch;
            tail.n_seq_tokens = tail.n_tokens = 8;
            for (int start : { 0, 32, 88 }) {
                tail.pos = batch.pos + start;
                kv.set_input_attn_mask(compact, &tail, true);
                const auto * first = static_cast<const int32_t *>(compact.first_query->data);
                for (int j = 0; j < nk; ++j) {
                    const int expected = j < n ? std::min(8, std::max(0, j - start)) : 8;
                    GGML_ASSERT(first[j] == expected);
                }
                GGML_ASSERT(first[nk] == start + 1);
            }
            // Some cells are now only in a different sequence. A dense set of
            // physical slots alone must never make that sequence visible.
            kv.seq_cp(0, 1, 0, 19);
            GGML_ASSERT(kv.seq_rm(0, 0, 19));
            kv.set_input_attn_mask(compact, &tail, true);
            const auto * first = static_cast<const int32_t *>(compact.first_query->data);
            for (int j = 0; j < nk; ++j) {
                GGML_ASSERT(first[j] == (j < 19 || j >= n ? 8 : std::max(0, j - 88)));
            }
            GGML_ASSERT(first[nk] == 0);
            kv.seq_cp(1, 0, 0, 19);
            int32_t positions[] = { 0, 13, 16, 23, 35, 44, 60, 92 };
            tail.pos = positions;
            kv.set_input_attn_mask(compact, &tail, true);
            for (int j = 0; j < nk; ++j) {
                const int expected = std::lower_bound(positions, positions + 8, j) - positions;
                GGML_ASSERT(first[j] == expected);
            }
            GGML_ASSERT(first[nk] == 1);
        }
        for (int trial = 0; trial < 4; ++trial) {
            if (trial == 1) {
                GGML_ASSERT(kv.seq_rm(0, 17, 26));
            } else if (trial == 2) {
                for (int i = 0; i < n; ++i) {
                    batch.pos[i] = i*2 + 3;
                }
            } else if (trial == 3) {
                for (int i = 1; i < n; i += 2) {
                    GGML_ASSERT(kv.seq_rm(0, i, i+1));
                }
            }
            kv.set_input_attn_mask(reference, &batch, true);
            kv.set_input_attn_mask(sliding ? dense : compact, &batch, true);
            const auto * f32   = static_cast<const float *>(reference.raw->data);
            const auto * f16   = static_cast<const ggml_fp16_t *>(dense.raw->data);
            const auto * first = static_cast<const int32_t *>(compact.first_query->data);
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < nk; ++j) {
                    const int index = i*nk + j;
                    const float got = sliding ? ggml_fp16_to_fp32(f16[index]) : first[j] <= i ? 0.f : -INFINITY;
                    GGML_ASSERT(got == f32[index]);
                }
            }
        }
    }
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    {
        llama_kv_cells cells;
        cells.resize(128);
        auto add = [&](uint32_t i, llama_pos pos, llama_seq_id seq) {
            cells.pos_set(i, pos);
            cells.seq_add(i, seq);
        };

        add(70, 10, 0);
        cells.seq_add(70, 1);
        add(71, 11, 0);
        add( 2, 12, 0);
        add( 5, 10, 1);
        add( 4, 12, 1);

        std::vector<int32_t> rows(5*5);
        cells.get_seq_cells({ {{0}, -1}, {{1}, -1}, {{0}, 11}, {{2}, -1}, {{0, 1}, -1} }, rows.data(), 5);
        const std::vector<int32_t> expected = {
            70, 71,  2, -1, -1,
             5, 70,  4, -1, -1,
            71,  2, -1, -1, -1,
            -1, -1, -1, -1, -1,
             2,  4,  5, 70, 71,
        };
        GGML_ASSERT(rows == expected);
    }

    llama_backend_init();
    test_muse_nvfp4_cache();
    test_muse_masks();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        // A mixed pair, an unsupported head width or an incompatible draft must
        // fail before the scheduler tries to dispatch an unsupported kernel.
        for (llm_arch arch : { LLM_ARCH_MUSE_GLIMMER, LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            for (const auto & types : { std::pair{GGML_TYPE_NVFP4, GGML_TYPE_F16},
                                        std::pair{GGML_TYPE_F16, GGML_TYPE_NVFP4},
                                        std::pair{GGML_TYPE_NVFP4, GGML_TYPE_NVFP4} }) {
                auto params = llama_context_default_params();
                params.type_k = types.first;
                params.type_v = types.second;
                errors.clear();
                GGML_ASSERT(llama_init_from_model(model.get(), params) == nullptr);
                GGML_ASSERT(errors.find("NVFP4 KV cache requires") != std::string::npos);
            }
        }

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM_LOOP, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    llama_backend_free();
    return 0;
}
