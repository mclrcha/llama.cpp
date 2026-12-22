#include "llama.h"

#include <cstdio>
#include <initializer_list>

// A metadata-only memory estimate must not wrap or pin tensor data even
// if the caller kept the default load mode or explicitly requested mmap.
int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    llama_backend_init();

    for (auto mode : { LLAMA_LOAD_MODE_AUTO, LLAMA_LOAD_MODE_NONE, LLAMA_LOAD_MODE_MMAP, LLAMA_LOAD_MODE_MMAP_MLOCK }) {
        auto params = llama_model_default_params();
        params.no_alloc = true;
        params.n_gpu_layers = 0;
        params.load_mode = mode;

        llama_model * model = llama_model_load_from_file(argv[1], params);
        if (!model || llama_model_n_params(model) == 0 || llama_model_size(model) == 0) {
            fprintf(stderr, "missing model metadata for mode %s\n", llama_load_mode_name(mode));
            if (model) {
                llama_model_free(model);
            }
            llama_backend_free();
            return 1;
        }
        llama_model_free(model);
    }
    llama_backend_free();
    return 0;
}
