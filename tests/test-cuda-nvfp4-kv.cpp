#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// Submit to CUDA directly. A scheduler could move unsupported operations to the CPU.
static void execute(ggml_backend_t backend, ggml_context * ctx, ggml_tensor * out) {
    GGML_ASSERT(ggml_backend_supports_op(backend, out));
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, out);
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
}

static void check_set_rows(ggml_backend_t backend, int width, ggml_type index_type) {
    constexpr int n_cache = 521;
    constexpr int n_write = 257;
    ggml_context_ptr ctx(ggml_init({ 1024*1024, nullptr, true }));
    GGML_ASSERT(ctx);
    auto * cache = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_NVFP4, width, n_cache);
    auto * src   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, n_write);
    auto * idx   = ggml_new_tensor_1d(ctx.get(), index_type, n_write);
    auto * out   = ggml_set_rows(ctx.get(), cache, src, idx);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);

    const auto * traits = ggml_get_type_traits(GGML_TYPE_NVFP4);
    GGML_ASSERT(traits->blck_size == 64 && traits->type_size == 36 && traits->from_float_ref);
    const size_t stride = ggml_row_size(GGML_TYPE_NVFP4, width);
    std::vector<uint8_t> expected(ggml_nbytes(cache), 0xa5);
    std::vector<uint8_t> actual(expected.size());
    ggml_backend_tensor_set(cache, expected.data(), 0, expected.size());

    std::mt19937 rng(419);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> data(ggml_nelements(src));
    std::vector<int64_t> rows(n_write);
    for (int pass = 0; pass < 2; ++pass) {
        // Unique destinations per submission. Pass two overwrites 130 rows
        // from the first pass, including replacing a nonzero row with zeros.
        for (int i = 0; i < n_write; ++i) {
            rows[i] = (73*(i + 127*pass) + 520) % n_cache;
            float * row = data.data() + i*width;
            for (int j = 0; j < width; ++j) {
                // Independent dynamic range for every 16-value sub-block.
                row[j] = i == 0 ? 0.0f : std::ldexp(dist(rng), (i + j/16) % 12 - 8);
            }
            if (i == 1) {
                // Ties between E2M1 levels, signed zeros and a saturated scale.
                const float ties[] = { 6, -6, 0.25f, -0.25f, 0.75f, -0.75f, 1.25f, -1.25f,
                                       1.75f, -1.75f, 2.5f, -2.5f, 3.5f, -3.5f, 5, -0.0f };
                std::copy_n(ties, 16, row);
                row[16] = -3200.0f;
                std::fill_n(row + 32, 16, 0.0f);
            }
            traits->from_float_ref(row, expected.data() + rows[i]*stride, width);
        }
        ggml_backend_tensor_set(src, data.data(), 0, ggml_nbytes(src));
        if (index_type == GGML_TYPE_I64) {
            ggml_backend_tensor_set(idx, rows.data(), 0, ggml_nbytes(idx));
        } else {
            const std::vector<int32_t> rows32(rows.begin(), rows.end());
            ggml_backend_tensor_set(idx, rows32.data(), 0, ggml_nbytes(idx));
        }
        execute(backend, ctx.get(), out);
        ggml_backend_tensor_get(cache, actual.data(), 0, actual.size());
        for (size_t j = 0; j < actual.size(); ++j) {
            if (actual[j] != expected[j]) {
                GGML_ABORT("NVFP4 SET_ROWS width=%d idx=%s pass=%d row=%zu byte=%zu got=%u expected=%u",
                        width, ggml_type_name(index_type), pass, j/stride, j%stride, unsigned(actual[j]), unsigned(expected[j]));
            }
        }
    }
    std::printf("ok SET_ROWS width=%d idx=%s passes=2\n", width, ggml_type_name(index_type));
}

// Key shifts cast the packed cache to F32 and copy back across a head reshape.
static void check_copy(ggml_backend_t backend) {
    constexpr int n = 257;
    ggml_context_ptr ctx(ggml_init({ 1024*1024, nullptr, true }));
    GGML_ASSERT(ctx);
    auto * src = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 128, 2, n);
    auto * dst = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_NVFP4, 256, n);
    auto * packed = ggml_cpy(ctx.get(), src, dst);
    auto * unpacked = ggml_cast(ctx.get(), packed, GGML_TYPE_F32);
    GGML_ASSERT(ggml_backend_supports_op(backend, packed));
    auto * square = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_NVFP4, 128, 128);
    auto * bad = ggml_cast(ctx.get(), ggml_transpose(ctx.get(), square), GGML_TYPE_F32);
    GGML_ASSERT(!ggml_backend_supports_op(backend, bad));
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);

    const auto * traits = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<float> x(ggml_nelements(src)), actual(x.size()), expected(x.size());
    std::vector<uint8_t> bytes(ggml_nbytes(dst)), reference(bytes.size());
    std::mt19937 rng(761);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = std::ldexp(dist(rng), int(i/16 % 19) - 8);
    }
    traits->from_float_ref(x.data(), reference.data(), x.size());
    traits->to_float(reference.data(), expected.data(), x.size());
    ggml_backend_tensor_set(src, x.data(), 0, ggml_nbytes(src));
    execute(backend, ctx.get(), unpacked);
    ggml_backend_tensor_get(dst, bytes.data(), 0, bytes.size());
    ggml_backend_tensor_get(unpacked, actual.data(), 0, ggml_nbytes(unpacked));
    GGML_ASSERT(bytes == reference && actual == expected);
    std::printf("ok CPY F32 -> NVFP4 -> F32 with head reshape\n");
}

static void check_attention(ggml_backend_t backend, int n_q, int n_kv, bool masked) {
    constexpr int d = 128;
    constexpr int hq = 32;
    constexpr int hkv = 2;
    ggml_context_ptr ctx(ggml_init({ 1024*1024, nullptr, true }));
    GGML_ASSERT(ctx);
    auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, d, hq, n_q);
    auto * mask = masked ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n_kv, n_q) : nullptr;
    auto * qp = ggml_permute(ctx.get(), q, 0, 2, 1, 3);

    // Mirror the cache layout used by llama_kv_cache: both heads of a
    // position are adjacent. Each NVFP4 head occupies 72 bytes.
    auto make_cache = [&](ggml_type type) {
        auto * data = ggml_new_tensor_3d(ctx.get(), type, d, hkv, n_kv);
        return ggml_permute(ctx.get(), data, 0, 2, 1, 3);
    };
    auto * k = make_cache(GGML_TYPE_NVFP4);
    auto * v = make_cache(GGML_TYPE_NVFP4);
    auto * k16 = make_cache(GGML_TYPE_F16);
    auto * v16 = make_cache(GGML_TYPE_F16);
    auto attention = [&](ggml_tensor * keys, ggml_tensor * values) {
        auto * out = ggml_flash_attn_ext(ctx.get(), qp, keys, values, mask, 1.0f/std::sqrt(float(d)), 0.0f, 0.0f);
        GGML_ASSERT(ggml_prec_set_acc(out, GGML_PREC_F32));
        GGML_ASSERT(ggml_backend_supports_op(backend, out));
        return out;
    };
    auto * actual = attention(k, v);
    auto * reference = attention(k16, v16);
    // Decode must not reserve space to expand the cache. Large prefill
    // batches can reuse one layer of dense K/V in per-op scratch space.
    auto * buft = ggml_backend_get_default_buffer_type(backend);
    const size_t extra = ggml_backend_buft_get_alloc_size(buft, actual) - ggml_nbytes(actual);
    const size_t dense_bytes = ggml_nbytes(k16) + ggml_nbytes(v16);
    GGML_ASSERT(n_q < 128 ? extra == 0 : (extra >= dense_bytes && extra <= dense_bytes + 256));
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);

    std::mt19937 rng(917 + n_q);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> query(ggml_nelements(q));
    for (float & x : query) {
        x = dist(rng);
    }
    ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));
    if (mask) {
        std::vector<ggml_fp16_t> m(ggml_nelements(mask));
        for (int i = 0; i < n_q; ++i) {
            // Causal rows with a masked tail even for the final query.
            for (int j = 0; j < n_kv; ++j) {
                m[i*n_kv + j] = ggml_fp32_to_fp16(j <= n_kv - n_q + i - 37 ? 0.0f : -INFINITY);
            }
        }
        ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    }
    auto fill_cache = [&](ggml_tensor * packed, ggml_tensor * dense) {
        const auto * traits = ggml_get_type_traits(GGML_TYPE_NVFP4);
        std::vector<float> x(ggml_nelements(packed));
        std::vector<uint8_t> bytes(ggml_nbytes(packed));
        std::vector<ggml_fp16_t> half(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = (i/16)%31 == 0 ? 0.0f : dist(rng);
        }
        // CPU reference uses exactly the values representable in the cache.
        traits->from_float_ref(x.data(), bytes.data(), x.size());
        traits->to_float(bytes.data(), x.data(), x.size());
        ggml_fp32_to_fp16_row(x.data(), half.data(), x.size());
        ggml_backend_tensor_set(packed->src[0], bytes.data(), 0, bytes.size());
        ggml_backend_tensor_set(dense->src[0], half.data(), 0, ggml_nbytes(dense));
    };
    fill_cache(k, k16);
    fill_cache(v, v16);

    auto run = [&](ggml_tensor * out) {
        std::vector<float> y(ggml_nelements(out));
        ggml_backend_tensor_memset(out, 0xff, 0, ggml_nbytes(out));
        execute(backend, ctx.get(), out);
        ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
        return y;
    };
    const auto expected = run(reference);
    const auto result = run(actual);
    double error = 0.0, energy = 0.0;
    float peak = 0.0f;
    for (size_t i = 0; i < result.size(); ++i) {
        GGML_ASSERT(std::isfinite(expected[i]) && std::isfinite(result[i]));
        const float delta = result[i] - expected[i];
        peak = std::max(peak, std::abs(delta));
        error += double(delta)*delta;
        energy += double(expected[i])*expected[i];
    }
    GGML_ASSERT(energy > 0.0);
    std::printf("FLASH_ATTN_EXT D=%d GQA=%d:%d q=%d kv=%d mask=%d max_abs=%.8g nmse=%.8g\n",
            d, hq, hkv, n_q, n_kv, masked, peak, error/energy);
    std::fflush(stdout);
    // The F16 path may choose a different reduction order for single-token decode.
    GGML_ASSERT(peak < 1e-3f && error/energy < 2e-6);
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_name("CUDA0", nullptr));
    GGML_ASSERT(backend);
    for (int width : { 64, 128, 256 }) {
        check_set_rows(backend.get(), width, GGML_TYPE_I64);
        check_set_rows(backend.get(), width, GGML_TYPE_I32);
    }
    check_copy(backend.get());
    for (bool masked : { false, true }) {
        check_attention(backend.get(),    1,  512, masked);
        check_attention(backend.get(),    2, masked ? 256 : 257, masked);
        check_attention(backend.get(),    4, masked ? 512 : 259, masked);
        check_attention(backend.get(),    8,  256, masked);
        check_attention(backend.get(),    8, 8192, masked);
        check_attention(backend.get(),  127,  512, masked);
        check_attention(backend.get(),  128,  512, masked);
        check_attention(backend.get(),  129,  512, masked);
        check_attention(backend.get(), 1024, 1536, masked);
    }
}
