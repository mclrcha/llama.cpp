#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// Compare the vector dispatch boundaries to a double precision reference.
// The optional dump permits bitwise comparison between CUDA builds.
static void check(ggml_backend_t backend, int cols, int rows, int fused, FILE * dump) {
    auto * ctx = ggml_init({ 1024*1024, nullptr, true });
    GGML_ASSERT(ctx);
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
    auto * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cols);
    auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
    const float eps = 1e-5f;
    auto * y = ggml_rms_norm(ctx, x, eps);
    if (fused >= 1) {
        y = ggml_mul(ctx, y, w);
    }
    if (fused == 2) {
        y = ggml_add(ctx, y, a);
    }
    ggml_build_forward_expand(graph, y);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::mt19937 rng(43);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    auto fill = [&](ggml_tensor * t) {
        std::vector<float> vals(ggml_nelements(t));
        for (auto & v : vals) {
            v = dist(rng);
        }
        ggml_backend_tensor_set(t, vals.data(), 0, ggml_nbytes(t));
        return vals;
    };
    const auto input = fill(x);
    const auto weight = fill(w);
    const auto residual = fill(a);
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> result(ggml_nelements(y));
    ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
    for (int i = 0; i < rows; ++i) {
        double sum = 0;
        for (int j = 0; j < cols; ++j) {
            const double v = input[i*cols + j];
            sum += v*v;
        }
        const double scale = 1.0/std::sqrt(sum/cols + eps);
        for (int j = 0; j < cols; ++j) {
            const int k = i*cols + j;
            const double ref = input[k]*scale*(fused >= 1 ? weight[j] : 1.f) + (fused == 2 ? residual[k] : 0.f);
            GGML_ASSERT(std::abs(result[k] - ref) < 2e-6);
        }
    }
    if (dump) {
        GGML_ASSERT(std::fwrite(result.data(), sizeof(float), result.size(), dump) == result.size());
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("ok cols=%d rows=%d fused=%d\n", cols, rows, fused);
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    auto * backend = ggml_backend_init_by_name("CUDA0", nullptr);
    GGML_ASSERT(backend);
    FILE * dump = argc == 2 ? std::fopen(argv[1], "wb") : nullptr;
    GGML_ASSERT(argc == 1 || (argc == 2 && dump));
    for (int cols : { 4096, 4100, 6656, 8192, 8196 }) {
        for (int rows : { 1, 8, 129 }) {
            for (int f = 0; f <= 2; ++f) {
                check(backend, cols, rows, f, dump);
            }
        }
    }
    if (dump) {
        GGML_ASSERT(std::fclose(dump) == 0);
    }
    ggml_backend_free(backend);
}
