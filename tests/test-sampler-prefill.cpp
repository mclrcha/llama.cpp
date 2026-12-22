#include "common.h"
#include "llama-cpp.h"
#include "sampling.h"

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    auto params = llama_model_default_params();
    params.vocab_only = true;
    llama_model_ptr model(llama_model_load_from_file(argv[1], params));
    GGML_ASSERT(model);
    const auto * vocab = llama_model_get_vocab(model.get());

    // Select a bare closing brace, independent of the tokenizer's space prefix.
    llama_token close = LLAMA_TOKEN_NULL;
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
        if (common_token_to_piece(vocab, id, true) == "}") {
            close = id;
            break;
        }
    }
    GGML_ASSERT(close != LLAMA_TOKEN_NULL);

    for (const std::string prefix : { "{", " {", "\n{", "  {" }) {
        for (auto type : { COMMON_GRAMMAR_TYPE_USER, COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, COMMON_GRAMMAR_TYPE_TOOL_CALLS }) {
            common_params_sampling p;
            p.generation_prompt = prefix;
            const std::string expected = type == COMMON_GRAMMAR_TYPE_USER ? "" : (prefix == "\n{" ? "\\n{" : prefix);
            p.grammar = { type, "root ::= \"" + expected + "}\"" };
            common_sampler_ptr sampler(common_sampler_init(model.get(), p));
            GGML_ASSERT(sampler);

            // The grammar throws on an unexpected token. A template brace must
            // already have been consumed, both initially and after a reset.
            common_sampler_accept(sampler.get(), close, true);
            common_sampler_ptr clone(common_sampler_clone(sampler.get()));
            common_sampler_ptr copy(common_sampler_init(model.get(), p));
            common_sampler_copy(sampler.get(), copy.get());
            for (auto * current : { sampler.get(), clone.get(), copy.get() }) {
                common_sampler_reset(current);
                common_sampler_accept(current, close, true);
            }
        }
    }
    return 0;
}
