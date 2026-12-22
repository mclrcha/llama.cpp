#include "llama.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <optional>

static bool check_block(std::optional<int64_t> override_size, int32_t expected) {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                   "dflash");
    gguf_set_val_u32(meta.get(), "dflash.vocab_size",                      128);
    gguf_set_val_u32(meta.get(), "dflash.context_length",                  256);
    gguf_set_val_u32(meta.get(), "dflash.embedding_length",                64);
    gguf_set_val_u32(meta.get(), "dflash.feed_forward_length",             128);
    gguf_set_val_u32(meta.get(), "dflash.block_count",                     1);
    gguf_set_val_u32(meta.get(), "dflash.attention.head_count",            2);
    gguf_set_val_u32(meta.get(), "dflash.attention.head_count_kv",         2);
    gguf_set_val_f32(meta.get(), "dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                   "none");
    const int32_t layers[] = { 0 };
    gguf_set_arr_data(meta.get(), "dflash.target_layers", GGUF_TYPE_INT32, layers, 1);

    llama_model_kv_override kv[2] = {};
    auto params = llama_model_default_params();
    params.no_alloc = true;
    params.n_gpu_layers = 0;
    if (override_size) {
        gguf_set_val_u32(meta.get(), "dflash.block_size", 16);
        std::strcpy(kv[0].key, "dflash.block_size");
        kv[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        kv[0].val_i64 = *override_size;
        params.kv_overrides = kv;
    }

    llama_model_ptr model(llama_model_init_from_user(meta.get(), nullptr, nullptr, params));
    const int32_t size = model ? llama_model_dflash_block_size(model.get()) : 0;
    if (size != expected || bool(model) != (expected != 0)) {
        fprintf(stderr, "DFlash block size %d, expected %d (loaded %d)\n", size, expected, int(bool(model)));
        return false;
    }
    return true;
}

int main() {
    llama_backend_init();
    // A legacy model defaults to 16. An override must take precedence over
    // the serialized value, and an invalid size must fail during loading.
    const bool ok = check_block(std::nullopt, 16) && check_block(8, 8) && check_block(2, 2) &&
                    check_block(1, 0) && check_block(0, 0) && check_block(-1, 0) &&
                    check_block(INT64_C(2147483648), 0) && check_block(UINT32_MAX, 0) &&
                    check_block((INT64_C(1) << 32) + 8, 0) && check_block(8 - (INT64_C(1) << 32), 0);
    llama_backend_free();
    return ok ? 0 : 1;
}
