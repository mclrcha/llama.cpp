#include "sampling.h"
#include "llama.h"
#include "common.h"
#include "arg.h"
#include "log.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <random>
#include <unordered_map>

// Tests that common_sampler_sample_and_accept_n_rejection preserves the target
// distribution regardless of what the draft distribution Q looks like.

static bool test_sampler_feedback(llama_context * ctx, const llama_model * model) {
    auto * logits = llama_get_logits_ith(ctx, -1);
    const auto n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    GGML_ASSERT(n_vocab > 15);
    const std::vector<float> saved(logits, logits + n_vocab);
    std::fill_n(logits, n_vocab, -INFINITY);
    logits[10] = std::log(0.65f);
    logits[11] = std::log(0.25f);
    logits[12] = std::log(0.10f);
    int failures = 0;
    for (uint32_t seed = 1; seed <= 64; ++seed) {
        common_params_sampling params;
        params.seed = seed;
        params.temp = 1.0f;
        params.mirostat = 2;
        params.mirostat_tau = 1.5f;
        params.mirostat_eta = 1.5f;
        common_sampler_ptr smpl(common_sampler_init(model, params));
        const auto result = common_sampler_sample_and_accept_n_rejection(smpl.get(), ctx, {-1, -1},
                                                                          {15}, {{{15, 0.0f, 1.0f}}});
        GGML_ASSERT(result.size() == 1 && (result[0] == 10 || result[0] == 11));
        common_sampler_sample(smpl.get(), ctx, -1);
        // Initially mu=3 retains tokens 10 and 11. The surprise of emitting 10 raises
        // mu above -log2(0.10), admitting token 12 next time; emitting 11 keeps it out.
        const size_t expected = result[0] == 10 ? 3 : 2;
        failures += common_sampler_get_candidates(smpl.get(), false)->size != expected;
    }
    LOG("Mirostat feedback: wrong next distribution for %d of 64 seeds\n", failures);

    // With fixed logits and one emitted token, the next adaptive-p distribution
    // depends only on which token was emitted. Collect that reference by ordinary sampling.
    std::unordered_map<llama_token, float> expected;
    std::vector<std::pair<llama_token, float>> observed;
    common_params_sampling adaptive;
    adaptive.samplers = { COMMON_SAMPLER_TYPE_ADAPTIVE_P };
    adaptive.adaptive_target = 0.42f;
    adaptive.adaptive_decay = 0.25f;
    auto next_p10 = [&](common_sampler * smpl) {
        common_sampler_sample(smpl, ctx, -1);
        const auto * dist = common_sampler_get_candidates(smpl, false);
        for (size_t i = 0; i < dist->size; ++i) {
            if (dist->data[i].id == 10) {
                return dist->data[i].p;
            }
        }
        return 0.0f;
    };
    for (uint32_t seed = 1; seed <= 512; ++seed) {
        adaptive.seed = seed;
        common_sampler_ptr ref(common_sampler_init(model, adaptive));
        const auto id = common_sampler_sample(ref.get(), ctx, -1);
        common_sampler_accept(ref.get(), id, true);
        expected[id] = next_p10(ref.get());
        if (seed <= 64) {
            common_sampler_ptr smpl(common_sampler_init(model, adaptive));
            const auto result = common_sampler_sample_and_accept_n_rejection(smpl.get(), ctx, {-1, -1},
                                                                              {15}, {{{15, 0.0f, 1.0f}}});
            GGML_ASSERT(result.size() == 1);
            observed.emplace_back(result.front(), next_p10(smpl.get()));
        } else if (expected.size() == 3) {
            break;
        }
    }
    int adaptive_failures = 0;
    for (const auto & [id, p] : observed) {
        auto it = expected.find(id);
        adaptive_failures += it == expected.end() || std::abs(p - it->second) > 1e-6f;
    }
    std::copy(saved.begin(), saved.end(), logits);
    LOG("Adaptive-p feedback: wrong next distribution for %d of 64 seeds\n", adaptive_failures);
    return failures == 0 && adaptive_failures == 0 && expected.size() == 3;
}

static bool test_stateful_match(llama_context * ctx, const llama_model * model, int mirostat) {
    common_params_sampling params;
    params.seed = 705;
    params.temp = 1.0f;
    params.mirostat = mirostat;
    params.samplers = { COMMON_SAMPLER_TYPE_ADAPTIVE_P };
    params.adaptive_target = 0.3f;
    const llama_token excluded = 15;
    params.logit_bias.push_back({ excluded, -INFINITY });
    const std::vector<std::vector<llama_token_data>> q = { { { excluded, 0.0f, 1.0f } } };
    common_sampler_ptr verify(common_sampler_init(model, params));
    common_sampler_ptr reference(common_sampler_init(model, params));
    int mismatches = 0;
    for (int i = 0; i < 64; ++i) {
        const llama_token expected = common_sampler_sample(reference.get(), ctx, -1);
        common_sampler_accept(reference.get(), expected, true);
        const auto result = common_sampler_sample_and_accept_n_rejection(verify.get(), ctx, {-1, -1}, {excluded}, q);
        mismatches += result.size() != 1 || result.front() != expected;
    }
    LOG("%s: %d of 64 tokens differ from the fixed-seed target\n",
        mirostat == 1 ? "Mirostat v1" : "Adaptive-p", mismatches);
    return mismatches == 0;
}

static bool test_rejection_reset(llama_context * ctx, const llama_model * model) {
    common_params_sampling params;
    params.seed = 705;
    params.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    params.temp = 1.0f;
    // A rejected proposal forces the verifier to draw from the residual distribution.
    const llama_token excluded = 1;
    params.logit_bias.push_back({ excluded, -INFINITY });
    common_sampler_ptr smpl(common_sampler_init(model, params));
    const std::vector<std::vector<llama_token_data>> q = { { { excluded, 0.0f, 1.0f } } };
    auto draw = [&]() {
        llama_tokens tokens;
        for (int i = 0; i < 64; ++i) {
            auto result = common_sampler_sample_and_accept_n_rejection(smpl.get(), ctx, {-1, -1}, {excluded}, q);
            GGML_ASSERT(result.size() == 1 && result.front() != excluded);
            tokens.push_back(result.front());
        }
        return tokens;
    };
    const auto first = draw();
    common_sampler_reset(smpl.get());
    const auto * candidates = common_sampler_get_candidates(smpl.get(), false);
    const size_t stale = candidates->size;
    const bool empty = stale == 0 && candidates->selected == -1 &&
                       common_sampler_get_candidates(smpl.get(), true)->size == 0;
    const auto second = draw();
    LOG("rejection reset: candidates after reset = %zu, fixed-seed sequence matches = %d\n", stale, first == second);
    return empty && first == second;
}

static bool test_greedy_verification(llama_context * ctx, const llama_model * model) {
    common_params_sampling params;
    params.temp = 1.0f;
    params.top_k = 1;
    params.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
    for (int n_probs : { 0, 2 }) {
        params.n_probs = n_probs;
        common_sampler_ptr smpl(common_sampler_init(model, params));
        const auto token = common_sampler_sample(smpl.get(), ctx, -1);
        const auto result = common_sampler_sample_and_accept_n_rejection(smpl.get(), ctx, {-1, -1},
                                                                          {token}, {{{token, 0.0f, 1.0f}}});
        LOG("top-k 1, n_probs %d: %zu tokens from a matching proposal and bonus\n", n_probs, result.size());
        if (result != llama_tokens{token, token}) {
            return false;
        }
    }
    return true;
}

static bool test_constraint_reset(llama_context * ctx, const llama_model * model) {
    auto resets_to = [&](common_params_sampling params, llama_token expected) {
        common_sampler_ptr sampler(common_sampler_init(model, params));
        const auto first = common_sampler_sample(sampler.get(), ctx, -1, true);
        if (first != expected) {
            return false;
        }
        common_sampler_accept(sampler.get(), first, true);
        common_sampler_ptr clone(common_sampler_clone(sampler.get()));
        common_sampler_ptr copied(common_sampler_init(model, params));
        common_sampler_copy(sampler.get(), copied.get());
        for (auto * instance : { sampler.get(), clone.get(), copied.get() }) {
            common_sampler_reset(instance);
            if (common_sampler_sample(instance, ctx, -1, true) != expected) {
                return false;
            }
        }
        return true;
    };

    common_params_sampling p;
    p.temp = 0.0f;
    p.logit_bias = { { 10, 100.0f } };
    p.generation_prompt = " x";
    const auto prefix = common_tokenize(llama_model_get_vocab(model), p.generation_prompt, false, true);
    GGML_ASSERT(!prefix.empty());

    p.grammar = { COMMON_GRAMMAR_TYPE_USER, "root ::= <[10]> <[11]>" };
    const bool user = resets_to(p, 10);
    std::string rule = "root ::=";
    for (const auto id : prefix) {
        rule += " <[" + std::to_string(id) + "]>";
    }
    p.grammar = { COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, rule + " <[10]> <[11]>" };
    const bool templated = resets_to(p, 10);

    p.grammar = {};
    p.reasoning_budget_tokens = 0;
    p.reasoning_budget_start = prefix;
    p.reasoning_budget_end = {{11}};
    p.reasoning_budget_forced = {11};
    const bool reasoning = resets_to(p, 11);
    LOG("constraint reset: user grammar %d, template prefix %d, reasoning prefix %d\n", user, templated, reasoning);
    return user && templated && reasoning;
}

static int test_speculative_rejection_sampling(common_params & params, int n_trials) {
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

    const bool feedback    = test_sampler_feedback(ctx_tgt, model_tgt);
    const bool mirostat_v1 = test_stateful_match(ctx_tgt, model_tgt, 1);
    const bool adaptive_p  = test_stateful_match(ctx_tgt, model_tgt, 0);
    const bool reset       = test_rejection_reset(ctx_tgt, model_tgt);
    const bool greedy      = test_greedy_verification(ctx_tgt, model_tgt);
    const bool constraints = test_constraint_reset(ctx_tgt, model_tgt);
    if (!feedback || !mirostat_v1 || !adaptive_p || !reset || !greedy || !constraints) {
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

    std::vector<llama_token_data> q(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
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

int main(int argc, char ** argv) {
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

    const int result = test_speculative_rejection_sampling(params, parsed->n_trials);
    if (result == 0) {
        LOG("\nAll tests passed.\n");
    } else {
        LOG("\nSome tests failed.\n");
    }

    llama_backend_free();
    return result;
}
