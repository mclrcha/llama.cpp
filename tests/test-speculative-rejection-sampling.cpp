#include "sampling.h"
#include "sampling-topk.h"
#include "speculative.h"
#include "speculative-dflash2-probs.h"
#include "llama.h"
#include "ggml-cpp.h"
#include "common.h"
#include "arg.h"
#include "log.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <unordered_map>

static bool test_dflash2_proposals() {
    const auto dflash = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
    const auto ngram  = COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
    if (common_speculative_needs_draft_prompt({dflash}) ||
        common_speculative_needs_draft_prompt({COMMON_SPECULATIVE_TYPE_DRAFT_MTP}) ||
        !common_speculative_needs_draft_prompt({ngram}) ||
        !common_speculative_needs_draft_prompt({dflash, ngram}) ||
        !common_speculative_needs_draft_prompt({})) {
        return false;
    }

    const float tail = std::log(0.04f);
    const float scores[] = {0.0f, tail, tail, tail};
    const float large = std::numeric_limits<float>::max();
    const float extreme[] = {0.0f, -large};
    const float tiny = std::numeric_limits<float>::denorm_min();
    const float unusable[] = {-INFINITY, -INFINITY};
    std::vector<float> q;
    if (common_dflash2_proposal_probs(scores, 4, 4, 1, 1, 0, 0, q) ||
        common_dflash2_proposal_probs(scores, 4, 0, -1, 1, 0, 0, q) ||
        common_dflash2_proposal_probs(scores, 4, 0, INFINITY, 1, 0, 0, q) ||
        common_dflash2_proposal_probs(scores, 4, 0, 1, 1, 0, 1.1f, q) ||
        common_dflash2_proposal_probs(scores, 4, 0, 1, 1, NAN, 0, q) ||
        !common_dflash2_proposal_probs(scores, 4, 0, 1, 1, 0, 1, q) ||
        q != std::vector<float>({1, 0, 0, 0})) {
        return false;
    }
    if (common_dflash2_proposal_probs(scores, 4, 0, 1.0f, 1.0f, 0.9f, 0.05f, q) ||
            !common_dflash2_proposal_probs(scores, 4, 0, 1.0f, 1.0f, 0.8f, 0.05f, q) ||
            q != std::vector<float>({1, 0, 0, 0})) {
        return false;
    }
    if (!common_dflash2_proposal_probs(scores, 4, 0, tiny, 0.45f, 0, 0, q) ||
            q != std::vector<float>({1, 0, 0, 0})) {
        return false;
    }
    if (!common_dflash2_proposal_probs(extreme, 2, 0, large, 2.0f, 0, 0, q) ||
            !(std::abs(q[0] - 1.0 / (1.0 + std::exp(-0.5))) < 1e-6) ||
            !(std::abs(q[0] + q[1] - 1.0f) < 1e-6f)) {
        return false;
    }
    return !common_dflash2_proposal_probs(unusable, 2, 0, 1, 1, 0, 0, q);
}

static void test_prompt_replay(llama_model * model, llama_context * ctx) {
    common_params_sampling params;
    params.n_prev = 47;
    params.seed = 13;
    common_sampler_ptr full(common_sampler_init(model, params));
    common_sampler_ptr tail(common_sampler_init(model, params));
    const size_t history = common_sampler_prompt_history(tail.get());
    GGML_ASSERT(history == 47);
    const int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (size_t n : { 1, 46, 47, 48, 4097 }) {
        common_sampler_reset(full.get());
        common_sampler_reset(tail.get());
        for (size_t i = 0; i < n; ++i) {
            const llama_token id = (i*37 + 3) % vocab_size;
            common_sampler_accept(full.get(), id, false);
            if (n - i <= history) {
                common_sampler_accept(tail.get(), id, false);
            }
        }
        GGML_ASSERT(common_sampler_prev_str(full.get(), ctx, 128) == common_sampler_prev_str(tail.get(), ctx, 128));
        GGML_ASSERT(common_sampler_last(full.get()) == common_sampler_last(tail.get()));
        for (int i = 0; i < 16; ++i) {
            const auto id = common_sampler_sample(full.get(), ctx, -1);
            GGML_ASSERT(common_sampler_sample(tail.get(), ctx, -1) == id);
            common_sampler_accept(full.get(), id, true);
            common_sampler_accept(tail.get(), id, true);
        }
    }
    params.penalty_repeat = 1.1f;
    common_sampler_ptr penalized(common_sampler_init(model, params));
    GGML_ASSERT(common_sampler_prompt_history(penalized.get()) == SIZE_MAX);
    params.penalty_repeat = 1.0f;
    params.dry_multiplier = 0.1f;
    common_sampler_ptr dry(common_sampler_init(model, params));
    GGML_ASSERT(common_sampler_prompt_history(dry.get()) == SIZE_MAX);
}

// XTC can advance the active candidates inside the sampler's backing vector.
static bool test_snapshot_candidates(llama_model * model, llama_context * ctx) {
    common_params_sampling params;
    params.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_XTC };
    params.seed = 18;
    params.top_k = 8;
    params.min_keep = 1;
    params.xtc_probability = 1.0f;
    params.xtc_threshold = 0.0f;
    common_sampler_ptr src(common_sampler_init(model, params));
    auto empty = [](common_sampler * smpl) {
        const auto * a = common_sampler_get_candidates(smpl, true);
        return a->size == 0 && a->selected == -1 && a->sorted && !a->data;
    };
    GGML_ASSERT(empty(src.get()));
    common_sampler_sample(src.get(), ctx, -1);
    const auto * active = common_sampler_get_candidates(src.get(), false);
    common_sampler_ptr clone(common_sampler_clone(src.get()));
    common_sampler_ptr copy(common_sampler_init(model, params));
    common_sampler_copy(src.get(), copy.get());
    bool ok = active->size == 1;
    for (auto * smpl : { clone.get(), copy.get() }) {
        const auto * snapshot = common_sampler_get_candidates(smpl, false);
        const bool independent = snapshot->data != active->data;
        const bool same = snapshot->size == 1 && snapshot->data[0].id == active->data[0].id &&
                snapshot->data[0].logit == active->data[0].logit && snapshot->selected == active->selected;
        if (!independent || !same) {
            LOG_ERR("%s: %s independent=%d same=%d\n", __func__, smpl == clone.get() ? "clone" : "copy", independent, same);
            ok = false;
        }
        common_sampler_reset(smpl);
        GGML_ASSERT(empty(smpl));
    }
    common_sampler_copy(copy.get(), src.get());
    GGML_ASSERT(empty(src.get()));

    // Refill and resample after copying a single active candidate. The original
    // backing array was larger, and its discarded prefix must not be required.
    common_sampler_sample(src.get(), ctx, -1);
    common_sampler_copy(src.get(), copy.get());
    common_sampler_ptr again(common_sampler_clone(src.get()));
    const auto id = common_sampler_sample(src.get(), ctx, -1);
    GGML_ASSERT(common_sampler_sample(copy.get(), ctx, -1) == id);
    GGML_ASSERT(common_sampler_sample(again.get(), ctx, -1) == id);
    return ok;
}

// Tests that common_sampler_sample_and_accept_n_rejection preserves the target
// distribution regardless of what the draft distribution Q looks like.

static int test_speculative_rejection_sampling(common_params & params, int n_trials, bool sparse) {
    params.sampling.backend_sampling = false;
    auto llama_init = common_init_from_params(params);

    auto * model_tgt = llama_init->model();
    auto * ctx_tgt   = llama_init->context();
    if (!model_tgt || !ctx_tgt) {
        LOG_ERR("failed to initialize target model and context\n");
        return 1;
    }

    const llama_tokens prompt = { 1, 2, 3, 1, 2 };

    // Process the prompt with the target model to get its true distribution for
    // the position right after the prompt.
    common_batch batch = common_batch_get_one(ctx_tgt, prompt);
    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        LOG_ERR("failed to decode the test prompt\n");
        return 1;
    }

    test_prompt_replay(model_tgt, ctx_tgt);
    if (!test_dflash2_proposals() || !test_snapshot_candidates(model_tgt, ctx_tgt)) {
        return 1;
    }

    common_params_sampling sampling;
    sampling.seed     = 18;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.temp     = 1.0f;

    // Initialize the sampler for the target model.
    common_sampler_ptr smpl(common_sampler_init(model_tgt, sampling));
    if (!smpl) {
        LOG_ERR("failed to initialize target sampler\n");
        return 1;
    }

    // Sample once so the sampler chain runs and populates cur_p. We don't need
    // the returned token id itself so the return value is ignored.
    common_sampler_sample(smpl.get(), ctx_tgt, -1);

    // Get the target candidates distribution in sorted order.
    const llama_token_data_array * dist_tgt = common_sampler_get_candidates(smpl.get(), true);

    // Clone smpl before the trial loop starts. We need the dist_tgt pointer to stay valid.
    common_sampler_ptr smpl_verify(common_sampler_clone(smpl.get()));
    if (!smpl_verify) {
        LOG_ERR("failed to clone target sampler\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::mt19937 rng(18);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::unordered_map<llama_token, int> token_counts;

    // A selector only returns a short list. Exercise tokens outside its support
    // and repeatedly reuse the verifier after a rejection.
    const int n_proposals = sparse ? std::min(n_vocab, 8) : n_vocab;
    std::vector<llama_token_data> q(n_proposals);
    for (int i = 0; i < n_proposals; ++i) {
        q[i].id = i;
        q[i].logit = 0.0f;
    }

    for (int trial = 0; trial < n_trials; ++trial) {
        float q_sum = 0.0f;

        for (auto & td : q) {
            td.p = uni(rng);
            q_sum += td.p;
        }

        const float inv_sum = 1.0f / q_sum;
        for (auto & td : q) {
            td.p *= inv_sum;
        }

        float u = uni(rng);

        // Fallback to the last bucket to absorb residual probability from FP precision loss
        llama_token draft_tok = q.back().id;
        for (const auto & e : q) {
            u -= e.p;
            if (u <= 0.0f) {
                draft_tok = e.id;
                break;
            }
        }

        // Both indices reuse the prompt's last output logits. The second entry
        // is the bonus draw slot; it is always stale and its result is ignored.
        const llama_tokens draft = { draft_tok };
        const std::vector<std::vector<llama_token_data>> draft_q = { q };
        const std::vector<int> idxs = { -1, -1 };

        const std::vector<llama_token> result =
            common_sampler_sample_and_accept_n_rejection(smpl_verify.get(), ctx_tgt, idxs, draft, draft_q, false);

        token_counts[result[0]]++;
    }

    LOG("\n");
    LOG("Empirical vs target distribution after %d trials:\n", n_trials);

    bool   ok      = true;
    size_t covered = 0;

    auto get_count_for = [&](llama_token id) -> int {
        const auto it = token_counts.find(id);
        return it != token_counts.end() ? it->second : 0;
    };

    // Iterate over the target distribution
    for (size_t i = 0; i < dist_tgt->size; ++i) {
        const llama_token id  = dist_tgt->data[i].id;
        const float       p_t = dist_tgt->data[i].p;

        const int   count = get_count_for(id);
        const float p_e   = (float) count / n_trials;
        const float diff  = std::fabs(p_t - p_e);

        // We only deal with ids in dist_tgt, and if each trial result was one
        // of dist_tgt's candidates then covered ends up equal to the number of
        // trials. If not this inconsistency tells us how many trials produced
        // a token outside of the target's distribution.
        covered += count;

        const float standard_error = std::sqrt(p_t * (1.0f - p_t) / n_trials);
        const float tolerance      = 6.0f * standard_error;

        LOG("token %3d : target = %f, empirical = %f, diff = %f, tol = %f\n", id, p_t, p_e, diff, tolerance);

        if (diff > tolerance) {
            LOG_ERR("token %d: empirical probability %f too far from target %f (diff %f > tol %f)\n",
                    id, p_e, p_t, diff, tolerance);
            ok = false;
        }
    }

    if (covered != (size_t) n_trials) {
        LOG_ERR("%zu of %d trials produced a token outside dist_tgt's candidates\n",
                (size_t) n_trials - covered, n_trials);
        ok = false;
    }

    if (!ok) {
        return 1;
    }

    return 0;
}

struct parsed_args {
    int n_trials;
    std::vector<char *> argv;
};

static std::optional<parsed_args> parse_n_trials_arg(int argc, char ** argv, int default_n_trials) {
    parsed_args result;
    result.n_trials = default_n_trials;
    result.argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--n-trials") == 0) {
            if (i + 1 >= argc) {
                LOG_ERR("%s: --n-trials requires a number argument\n", __func__);
                return std::nullopt;
            }
            int value = std::atoi(argv[i + 1]);
            if (value <= 0) {
                LOG_ERR("%s: --n-trials requires a positive number argument\n", __func__);
                return std::nullopt;
            }
            result.n_trials = value;
            i++;
        } else {
            result.argv.push_back(argv[i]);
        }
    }
    result.argv.push_back(nullptr);

    return result;
}

// The standard rejection fixture has 128 tokens, below the SIMD threshold.
// Use controlled logits so that the only token allowed by the grammar would
// be discarded by an unconstrained top-k prefilter.
static void test_top_k_grammar() {
#if defined(__x86_64__) && defined(__GNUC__) && !defined(_WIN32)
    if (!__builtin_cpu_supports("avx2")) {
        return;
    }
    constexpr uint32_t n_vocab = 8192;
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                   "llama");
    gguf_set_val_u32(meta.get(), "llama.vocab_size",                       n_vocab);
    gguf_set_val_u32(meta.get(), "llama.context_length",                   64);
    gguf_set_val_u32(meta.get(), "llama.embedding_length",                 64);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length",              128);
    gguf_set_val_u32(meta.get(), "llama.block_count",                      1);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count",             1);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count_kv",          1);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                   "test");
    std::vector<std::string> tokens(n_vocab);
    std::vector<const char *> ptrs(n_vocab);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
        ptrs[i] = tokens[i].c_str();
    }
    gguf_set_arr_str(meta.get(), "tokenizer.ggml.tokens", ptrs.data(), n_vocab);
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devs[] = { nullptr };
    mp.devices = devs;
    auto zero = [](ggml_tensor * t, void *) { ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t)); };
    llama_model_ptr model(llama_model_init_from_user(meta.get(), zero, nullptr, mp));
    GGML_ASSERT(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 1;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);
    const llama_tokens prompt = { 1 };
    auto batch = common_batch_get_one(ctx.get(), prompt);
    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    float * logits = llama_get_logits_ith(ctx.get(), -1);
    GGML_ASSERT(logits);
    std::fill_n(logits, n_vocab, 0.0f);
    logits[42]   =  1.0f;
    logits[8191] = -1.0f;

    const char * prior = std::getenv("LAB_TOPK_CPU");
    const std::string saved = prior ? prior : "";
    const bool had_value = prior != nullptr;
    GGML_ASSERT(setenv("LAB_TOPK_CPU", "1", 1) == 0);

    // Observe the candidate count without changing top-k or the draw.
    llama_sampler_i probe = {};
    probe.apply = [](llama_sampler * smpl, llama_token_data_array * cur) {
        static_cast<std::vector<size_t> *>(smpl->ctx)->push_back(cur->size);
    };
    for (bool lazy : { false, true }) {
        for (bool first : { false, true }) {
            common_params_sampling params;
            params.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            params.top_k = 1;
            params.seed = 18;
            params.grammar_lazy = lazy;
            params.grammar = { COMMON_GRAMMAR_TYPE_USER, lazy ? "root ::= <[42]> <[8191]>" : "root ::= <[8191]>" };
            if (lazy) {
                params.grammar_triggers = {{ COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN, "", 42 }};
            }
            std::vector<size_t> sizes;
            common_sampler_ptr smpl(common_sampler_init(model.get(), params));
            auto * chain = common_sampler_get(smpl.get());
            const int count = llama_sampler_chain_n(chain);
            llama_sampler_chain_add(chain, llama_sampler_init(&probe, &sizes));
            for (int i = 0; i < count; ++i) {
                llama_sampler_chain_add(chain, llama_sampler_chain_remove(chain, 0));
            }
            if (lazy) {
                GGML_ASSERT(common_sampler_sample(smpl.get(), ctx.get(), -1, first) == 42);
                GGML_ASSERT(sizes.size() == 1 && (first ? sizes[0] == n_vocab : sizes[0] < n_vocab));
                common_sampler_accept(smpl.get(), 42, true);
                sizes.clear();
            }
            GGML_ASSERT(common_sampler_sample(smpl.get(), ctx.get(), -1, first) == 8191);
            GGML_ASSERT(sizes.size() == (first ? 1u : 2u));
            GGML_ASSERT(sizes.back() == n_vocab && (first || sizes.front() < n_vocab));
        }
    }
    GGML_ASSERT((had_value ? setenv("LAB_TOPK_CPU", saved.c_str(), 1) : unsetenv("LAB_TOPK_CPU")) == 0);
#endif
}

static void test_top_k_candidates() {
#if defined(__x86_64__) && defined(__GNUC__)
    if (!__builtin_cpu_supports("avx2")) {
        return;
    }
    std::mt19937 rng(401);
    std::vector<llama_token_data> dense, filtered, avx2;
    const float dummy = 0;
    GGML_ASSERT(!collect_top_k_candidates(&dummy, 1, 1, filtered));
    GGML_ASSERT(!collect_top_k_candidates(&dummy, 8192, 0, filtered));
    GGML_ASSERT(!collect_top_k_candidates(&dummy, 8192, 2048, filtered));
    for (int n : { 8192, 8199, 32769, 201856 }) {
        std::vector<float> logits(n);
        dense.resize(n);
        const llama_logit_bias bias[] = { {0, -INFINITY}, {n-1, -INFINITY}, {5021, -INFINITY} };
        auto * suppress = llama_sampler_init_logit_bias(n, 3, bias);
        for (int k : { 1, 7, 64, 128 }) {
            auto * top_k = llama_sampler_init_top_k(k);
            for (int trial = 0; trial < 16; ++trial) {
                for (int i = 0; i < n; ++i) {
                    // Exercise ties, entirely masked prefixes and hits on suppressed tokens.
                    logits[i] = trial == 0 ? 1.f : trial == 1 && i < 2048 ? -INFINITY :
                                float(rng() % (trial < 8 ? 32 : 100000));
                    dense[i] = { i, logits[i], 0.f };
                }
                GGML_ASSERT(collect_top_k_candidates(logits.data(), n, k + 3, filtered));
                GGML_ASSERT(collect_top_k_candidates(logits.data(), n, k + 3, avx2, false));
                GGML_ASSERT(avx2.size() == filtered.size());
                for (size_t i = 0; i < avx2.size(); ++i) {
                    GGML_ASSERT(avx2[i].id == filtered[i].id && avx2[i].logit == filtered[i].logit);
                }
                llama_token_data_array a = { dense.data(), dense.size(), -1, false };
                llama_token_data_array b = { filtered.data(), filtered.size(), -1, false };
                for (auto * data : { &a, &b }) {
                    llama_sampler_apply(suppress, data);
                    llama_sampler_apply(top_k, data);
                }
                GGML_ASSERT(a.size == b.size);
                for (size_t i = 0; i < a.size; ++i) {
                    GGML_ASSERT(a.data[i].id == b.data[i].id && a.data[i].logit == b.data[i].logit);
                }
            }
            llama_sampler_free(top_k);
        }
        llama_sampler_free(suppress);
        for (int id : { 0, 2048, n-1 }) {
            logits[id] = NAN;
            GGML_ASSERT(!collect_top_k_candidates(logits.data(), n, 67, filtered));
            logits[id] = INFINITY;
            GGML_ASSERT(!collect_top_k_candidates(logits.data(), n, 67, filtered));
            logits[id] = 0;
        }
    }
#endif
}

int main(int argc, char ** argv) {
    test_top_k_candidates();
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.n_ctx = 256;

    common_init();

    auto parsed = parse_n_trials_arg(argc, argv, 5000);
    if (!parsed) {
        return 1;
    }
    const int fargc = (int) parsed->argv.size() - 1;

    if (!common_params_parse(fargc, parsed->argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    LOG("Using target model '%s'\n", params.model.path.c_str());

    llama_backend_init();
    test_top_k_grammar();

    int result = test_speculative_rejection_sampling(params, parsed->n_trials, false);
    if (result == 0) {
        result = test_speculative_rejection_sampling(params, parsed->n_trials, true);
    }
    if (result == 0) {
        LOG("\nAll tests passed.\n");
    } else {
        LOG("\nSome tests failed.\n");
    }

    llama_backend_free();
    return result;
}
