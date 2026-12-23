#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// Optional binary output for comparison against a separate CUDA build.
static FILE * dump = nullptr;

// Compare a graph of adjacent projections with separate submissions of the
// very same nodes. Different widths and scales catch stale per-weight values.
static void check(ggml_backend_t backend, int n, int count, bool mixed, bool fp4 = false,
                  int k = 2560, const int * rows = nullptr, bool norm = false) {
    constexpr int defaults[] = { 512, 128, 256, 384 };
    if (!rows) {
        rows = defaults;
    }
    auto * ctx = ggml_init({ 4*1024*1024, nullptr, true });
    GGML_ASSERT(ctx);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    auto * y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto * raw = y;
    auto * w = norm ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k) : nullptr;
    if (norm) {
        y = ggml_mul(ctx, ggml_rms_norm(ctx, raw, 1e-5f), w);
    }
    auto * z = mixed ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n) : y;
    ggml_tensor * outputs[4] = {};
    ggml_tensor * scales[4] = {};
    for (int j = 0; j < count; ++j) {
        auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_NVFP4, k, rows[j]);
        scales[j] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        auto * out = ggml_mul_mat_ext(ctx, x, j == 3 ? z : y, scales[j], nullptr);
        GGML_ASSERT(ggml_prec_set_src(out, fp4 || (mixed && j == 2) ? GGML_PREC_Q4 : GGML_PREC_Q8, 1));
        ggml_set_output(out);
        ggml_build_forward_expand(graph, out);
        outputs[j] = out;
    }

    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::mt19937 rng(3417);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto random_values = [&](int64_t size) {
        std::vector<float> vals(size);
        for (auto & v : vals) {
            v = dist(rng);
        }
        return vals;
    };
    auto fill = [&](ggml_tensor * input) {
        auto vals = random_values(ggml_nelements(input));
        ggml_backend_tensor_set(input, vals.data(), 0, ggml_nbytes(input));
    };
    fill(raw);
    if (norm) {
        fill(w);
        // Include one all-zero row to exercise the zero-scale branch.
        ggml_backend_tensor_memset(raw, 0, 0, k*sizeof(float));
    }
    if (z != y) {
        fill(z);
    }

    std::vector<std::vector<float>> reference(count);
    for (int j = 0; j < count; ++j) {
        auto * out = outputs[j];
        auto * x = out->src[0];
        auto weights = random_values(ggml_nelements(x));
        std::vector<uint8_t> data(ggml_nbytes(x));
        GGML_ASSERT(ggml_quantize_chunk(x->type, weights.data(), data.data(), 0, rows[j], k, nullptr) == data.size());
        ggml_backend_tensor_set(x, data.data(), 0, data.size());
        const float scale = 0.125f*(j + 1);
        ggml_backend_tensor_set(scales[j], &scale, 0, sizeof(scale));
        auto * single = ggml_new_graph_custom(ctx, 64, false);
        ggml_build_forward_expand(single, out);
        GGML_ASSERT(ggml_backend_graph_compute(backend, single) == GGML_STATUS_SUCCESS);
        reference[j].resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, reference[j].data(), 0, ggml_nbytes(out));
        // A missing projection must not pass by reading the previous run.
        ggml_backend_tensor_memset(out, 0, 0, ggml_nbytes(out));
    }

    ggml_backend_t cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    if (norm) {
        // Only the scheduler reserves the fused conversion scratch. Compare
        // against the direct submissions above, which quantize separately.
        cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        GGML_ASSERT(cpu);
        ggml_backend_t backends[] = { backend, cpu };
        sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
    } else {
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    }
    for (int j = 0; j < count; ++j) {
        auto * out = outputs[j];
        std::vector<float> result(ggml_nelements(out));
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        bool nonzero = false;
        for (const float v : result) {
            GGML_ASSERT(std::isfinite(v));
            nonzero |= v != 0.0f;
        }
        GGML_ASSERT(nonzero);
        GGML_ASSERT(std::memcmp(reference[j].data(), result.data(), ggml_nbytes(out)) == 0);
        if (dump) {
            GGML_ASSERT(std::fwrite(result.data(), sizeof(float), result.size(), dump) == result.size());
        }
    }
    if (sched) {
        ggml_backend_sched_free(sched);
        ggml_backend_free(cpu);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("ok k=%d cols=%d projections=%d mixed=%d fp4=%d\n", k, n, count, mixed, fp4);
}

int main(int argc, char ** argv) {
    if (argc > 1) {
        GGML_ASSERT(argc == 3 && std::strcmp(argv[1], "--dump") == 0);
        dump = std::fopen(argv[2], "wb");
        GGML_ASSERT(dump);
    }
    ggml_backend_load_all();
    auto * backend = ggml_backend_init_by_name("CUDA0", nullptr);
    GGML_ASSERT(backend);
    for (int n : { 6, 7, 8, 9, 16, 24, 25, 127, 128, 129, 1024 }) {
        check(backend, n, 2, false);
        check(backend, n, 3, false);
        check(backend, n, 4, false);
        check(backend, n, 4, true);
        check(backend, n, 4, false, true);
        check(backend, n, 4, true, true);
    }
    // Partially filled row tiles and the actual Muse Q/K/V/gate widths.
    constexpr int edge[] = { 257, 47, 31, 129 };
    constexpr int muse[] = { 4096, 256, 256, 4096 };
    for (int n : { 6, 7, 8, 9, 16, 24 }) {
        for (int count : { 2, 3, 4 }) {
            check(backend, n, count, false, false, 2560, edge);
        }
    }
    check(backend, 8, 4, false, false, 6656, muse);
    constexpr int ffn[] = { 19968, 19968 };
    check(backend, 8, 2, false, false, 6656, ffn);
    // Both sides of the prefill dispatch boundaries, plus the FFN down projection.
    constexpr int prefill[] = { 256, 128 };
    for (int k : { 5888, 6144, 6656, 19968 }) {
        for (int n : { 127, 128, 1024 }) {
            check(backend, n, 2, false, true, k, prefill);
        }
    }
    // Narrow K/V projections. Several Stream-K blocks contribute to one
    // output tile, with a different number of contributors per tile.
    for (bool fp4 : { false, true }) {
        for (int n : { 128, 384, 512, 768, 1024, 2048 }) {
            check(backend, n, 2, false, fp4, 6656, prefill);
        }
        check(backend, 2048, 2, false, fp4, 19968, prefill);
    }
    // Full 128-column tiles with more than 170 output tiles on the RTX 5090.
    // The second pair straddles the one-tile-per-block Stream-K threshold.
    constexpr int wide[] = { 4096, 6656 };
    constexpr int edge_k[] = { 2304, 2816 };
    for (bool fp4 : { false, true }) {
        check(backend, 1024, 2, false, fp4, 6656, wide);
        check(backend, 1024, 2, false, fp4, 6656, edge_k);
    }
    // Muse verification batch, adjacent batch sizes and both activation precisions.
    for (int n : { 7, 8, 9 }) {
        for (int count : { 1, 2, 4 }) {
            check(backend, n, count, false, false, 6656, nullptr, true);
        }
    }
    check(backend, 8, 2, false, true, 6656, nullptr, true);
    check(backend, 8, 4, true, false, 6656, nullptr, true);
    if (dump) {
        GGML_ASSERT(std::fclose(dump) == 0);
    }
    ggml_backend_free(backend);
}
