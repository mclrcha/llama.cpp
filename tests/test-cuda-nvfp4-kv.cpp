#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// Submit to CUDA directly. A scheduler could move unsupported operations to the CPU.
static void execute(ggml_backend_t backend, ggml_context * ctx, ggml_tensor * out) {
    GGML_ASSERT(ggml_backend_supports_op(backend, out));
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, out);
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
}

// Check each midpoint and its immediate FP32 neighbors on both sides.
static float adjacent(float x, int side) {
    return side == 0 ? x : std::nextafter(x, side < 0 ? 0.0f : INFINITY);
}

static void set_rounding_cases(float * row, int width, int i) {
    if (i >= 1 && i <= 3) {
        constexpr float ties[] = { 0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f };
        constexpr int exponents[] = { 0, -9, -6, -2, 3, 7 };
        for (int j = 0; j < width; j += 16) {
            const float scale = std::ldexp(1.0f, exponents[(j/16) % 6]);
            row[j] = 6.0f*scale;
            row[j + 8] = -0.0f;
            for (int t = 0; t < 7; ++t) {
                const float value = adjacent(ties[t]*scale, i - 2);
                row[j + 1 + t] =  value;
                row[j + 9 + t] = -value;
            }
        }
    } else if (i >= 4 && i <= 6) {
        // UE4M3 underflow, subnormal carry, normal rounding, exponent
        // carry, saturation and an extreme input with equal FP32 distances.
        constexpr float scales[] = { 0.5f/512, 7.5f/512, 1.0625f, 1.9375f, 248.0f, 448.0f, 0.0f, 1.0e12f };
        for (int j = 0; j < width; j += 16) {
            const float amax = 6.0f*scales[(j/16) % 8];
            std::fill_n(row + j, 16, 0.0f);
            row[j] = amax == 0.0f ? 0.0f : adjacent(amax, i - 5);
            row[j + 15] = -row[j];
        }
    }
}

static void check_set_rows(ggml_backend_t backend, int width, ggml_type index_type, int n_write = 257, bool padded = false) {
    constexpr int n_cache = 521;
    ggml_context_ptr ctx(ggml_init({ 1024*1024, nullptr, true }));
    GGML_ASSERT(ctx);
    // Poison the whole allocation, including one guard block per padded row.
    const size_t offset = padded ? ggml_row_size(GGML_TYPE_NVFP4, 64) : 0;
    auto * storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_NVFP4, width + (padded ? 64 : 0), n_cache);
    const size_t stride = storage->nb[1];
    auto * cache = padded ? ggml_view_2d(ctx.get(), storage, width, n_cache, stride, offset) : storage;
    auto * src   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, n_write);
    auto * idx   = ggml_new_tensor_1d(ctx.get(), index_type, n_write);
    auto * out   = ggml_set_rows(ctx.get(), cache, src, idx);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);

    const auto * traits = ggml_get_type_traits(GGML_TYPE_NVFP4);
    GGML_ASSERT(traits->blck_size == 64 && traits->type_size == 36 && traits->from_float_ref);
    std::vector<uint8_t> expected(ggml_nbytes(storage), 0xa5);
    std::vector<uint8_t> actual(expected.size());
    ggml_backend_tensor_set(storage, expected.data(), 0, expected.size());

    std::mt19937 rng(419);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> data(ggml_nelements(src));
    std::vector<int64_t> rows(n_write);
    for (int pass = 0; pass < 2; ++pass) {
        // Distinct indices per submission, overlapping across submissions.
        for (int i = 0; i < n_write; ++i) {
            rows[i] = (73*(i + (n_write/2)*pass) + 520) % n_cache;
            float * row = data.data() + i*width;
            const bool zero = i == 0 && (pass == 0 || n_write > 1);
            for (int j = 0; j < width; ++j) {
                // Independent dynamic range for every 16-value sub-block.
                row[j] = zero ? 0.0f : std::ldexp(dist(rng), (i + j/16) % 12 - 8);
            }
            set_rounding_cases(row, width, i);
            traits->from_float_ref(row, expected.data() + rows[i]*stride + offset, width);
        }
        ggml_backend_tensor_set(src, data.data(), 0, ggml_nbytes(src));
        if (index_type == GGML_TYPE_I64) {
            ggml_backend_tensor_set(idx, rows.data(), 0, ggml_nbytes(idx));
        } else {
            const std::vector<int32_t> rows32(rows.begin(), rows.end());
            ggml_backend_tensor_set(idx, rows32.data(), 0, ggml_nbytes(idx));
        }
        execute(backend, ctx.get(), out);
        ggml_backend_tensor_get(storage, actual.data(), 0, actual.size());
        for (size_t j = 0; j < actual.size(); ++j) {
            if (actual[j] != expected[j]) {
                GGML_ABORT("NVFP4 SET_ROWS width=%d idx=%s pass=%d row=%zu byte=%zu got=%u expected=%u",
                        width, ggml_type_name(index_type), pass, j/stride, j%stride, unsigned(actual[j]), unsigned(expected[j]));
            }
        }
    }
    std::printf("ok SET_ROWS width=%d idx=%s writes=%d padded=%d passes=2\n",
            width, ggml_type_name(index_type), n_write, padded);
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

// Probe invalid layouts using metadata only. Never submit them to CUDA.
static void check_support(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({ 1024*1024, nullptr, true }));
    GGML_ASSERT(ctx);
    auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 128, 8, 32);
    auto * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_NVFP4, 128, 256, 2);
    auto * v = ggml_dup_tensor(ctx.get(), k);
    auto supported = [&](ggml_tensor * keys, ggml_tensor * values, ggml_tensor * mask) {
        return ggml_backend_supports_op(backend,
                ggml_flash_attn_ext(ctx.get(), q, keys, values, mask, 1.0f, 0.0f, 0.0f));
    };
    GGML_ASSERT(supported(k, v, nullptr));
    GGML_ASSERT(!supported(k, v, ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 248, 8)));
    GGML_ASSERT(!supported(k, v, ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 256, 7)));
    GGML_ASSERT(!supported(k, ggml_new_tensor_3d(ctx.get(), GGML_TYPE_NVFP4, 128, 255, 2), nullptr));
    GGML_ASSERT(!supported(k, ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, 128, 256, 2), nullptr));
    auto * storage = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_NVFP4, 128, 257, 2);
    auto * unaligned = ggml_view_3d(ctx.get(), storage, 128, 256, 2, k->nb[1], k->nb[2], 2);
    GGML_ASSERT(!supported(unaligned, v, nullptr));
    auto * idx = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    auto * src = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_BF16, 128, 8, 2);
    GGML_ASSERT(!ggml_backend_supports_op(backend, ggml_set_rows(ctx.get(), k, src, idx)));
    std::printf("ok NVFP4 support checks\n");
}

enum class layout { dense, padded, padded_v, odd_mask, reserve_only };

struct attention_tests {
    ggml_backend_t backend;
    bool allow_default;
    bool allow_sm120 = true;

    // The public backend API identifies the device by name. Its list of
    // compiled architectures is not the compute capability of this device.
    explicit attention_tests(ggml_backend_t device_backend) : backend(device_backend) {
        const char * name = ggml_backend_dev_description(ggml_backend_get_device(backend));
        allow_default = std::strstr(name, "RTX 5090") == nullptr;
    }

    void check(int n_q, int n_kv, bool masked, layout mode = layout::dense);
};

void attention_tests::check(int n_q, int n_kv, bool masked, layout mode) {
    constexpr int d = 128;
    constexpr int hq = 32;
    constexpr int hkv = 2;
    ggml_context_ptr ctx(ggml_init({ 1024*1024, nullptr, true }));
    GGML_ASSERT(ctx);
    auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, d, hq, n_q);
    auto * mask = masked ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n_kv, n_q) : nullptr;
    auto * test_mask = mode == layout::odd_mask ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n_kv + 1, n_q) : mask;
    auto * qp = ggml_permute(ctx.get(), q, 0, 2, 1, 3);

    // Mirror the cache layout used by llama_kv_cache: both heads of a
    // position are adjacent. Each NVFP4 head occupies 72 bytes.
    auto make_cache = [&](ggml_type type, bool padded) {
        auto * data = ggml_new_tensor_3d(ctx.get(), type, d, hkv + int(padded), n_kv);
        if (padded) {
            // Skip a guard head at the start of each position.
            return ggml_view_4d(ctx.get(), data, d, n_kv, hkv, 1, data->nb[2], data->nb[1], data->nb[3], data->nb[1]);
        }
        return ggml_permute(ctx.get(), data, 0, 2, 1, 3);
    };
    const bool pad_k = mode == layout::padded;
    const bool pad_v = pad_k || mode == layout::padded_v;
    auto * k = make_cache(GGML_TYPE_NVFP4, pad_k);
    auto * v = make_cache(GGML_TYPE_NVFP4, pad_v);
    auto * k16 = make_cache(GGML_TYPE_F16, pad_k);
    auto * v16 = make_cache(GGML_TYPE_F16, pad_v);
    auto attention = [&](ggml_tensor * keys, ggml_tensor * values, ggml_tensor * m) {
        auto * out = ggml_flash_attn_ext(ctx.get(), qp, keys, values, m, 1.0f/std::sqrt(float(d)), 0.0f, 0.0f);
        GGML_ASSERT(ggml_prec_set_acc(out, GGML_PREC_F32));
        GGML_ASSERT(ggml_backend_supports_op(backend, out));
        return out;
    };
    auto * actual = attention(k, v, test_mask);
    auto * reference = attention(k16, v16, mask);
    // Demand one consistent policy across all cases, with no dense scratch
    // for decode or strided views. All three tensor sizes are 128-byte aligned.
    auto * buft = ggml_backend_get_default_buffer_type(backend);
    const size_t extra = ggml_backend_buft_get_alloc_size(buft, actual) - ggml_nbytes(actual);
    const size_t dense_bytes = (ggml_nelements(k16) + ggml_nelements(v16))*sizeof(ggml_fp16_t);
    const int sm120_min_q = n_kv >= 262144 ? 32 : n_kv >= 4096 ? 48 : 128;
    const bool dense = !pad_k && !pad_v;
    const size_t default_bytes = dense && n_q >= 128 ? dense_bytes : 0;
    const size_t sm120_bytes = dense && n_q >= sm120_min_q ? dense_bytes : 0;
    allow_default = allow_default && extra == default_bytes;
    allow_sm120   = allow_sm120   && extra == sm120_bytes;
    if (!allow_default && !allow_sm120) {
        GGML_ABORT("NVFP4 scratch q=%d kv=%d mask=%d pad_k=%d pad_v=%d got=%zu default=%zu sm120=%zu",
                n_q, n_kv, masked, pad_k, pad_v, extra, default_bytes, sm120_bytes);
    }
    if (mode == layout::reserve_only) {
        std::printf("ok NVFP4 reserve q=%d kv=%d scratch=%zu\n", n_q, n_kv, extra);
        return;
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);

    std::mt19937 rng(917 + n_q);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> query(ggml_nelements(q));
    for (float & x : query) {
        x = mode == layout::odd_mask ? 0.0f : dist(rng);
    }
    ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));
    if (mode == layout::odd_mask) {
        // Both keys have equal weight. Truncating the half2 stride shifts
        // the scan left by one half per row, hiding the last key from all
        // but the first query tile. Keep the F16 reference tightly packed.
        GGML_ASSERT(mask && n_kv > n_q && n_kv % 256 == 0);
        for (auto * t : { mask, test_mask }) {
            std::vector<ggml_fp16_t> m(ggml_nelements(t), ggml_fp32_to_fp16(-INFINITY));
            for (int i = 0; i < n_q; ++i) {
                m[i*t->ne[0]] = m[i*t->ne[0] + n_kv - 1] = ggml_fp32_to_fp16(0.0f);
            }
            ggml_backend_tensor_set(t, m.data(), 0, ggml_nbytes(t));
        }
    } else if (mask) {
        std::vector<ggml_fp16_t> m(ggml_nelements(mask));
        for (int i = 0; i < n_q; ++i) {
            // Causal rows with a masked tail even for the final query.
            for (int j = 0; j < n_kv; ++j) {
                m[i*n_kv + j] = ggml_fp32_to_fp16(j <= n_kv - n_q + i - 37 ? 0.0f : -INFINITY);
            }
        }
        ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    }
    auto fill_cache = [&](ggml_tensor * packed_view, ggml_tensor * dense_view) {
        // Fill the complete backing storage, including any skipped heads.
        auto * packed = packed_view->src[0];
        auto * dense_storage = dense_view->src[0];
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
        ggml_backend_tensor_set(packed, bytes.data(), 0, bytes.size());
        ggml_backend_tensor_set(dense_storage, half.data(), 0, ggml_nbytes(dense_storage));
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
    std::printf("FLASH_ATTN_EXT D=%d GQA=%d:%d q=%d kv=%d mask=%d mask_width=%d pad_k=%d pad_v=%d scratch=%zu max_abs=%.8g nmse=%.8g\n",
            d, hq, hkv, n_q, n_kv, masked, test_mask ? int(test_mask->ne[0]) : 0, pad_k, pad_v, extra, peak, error/energy);
    std::fflush(stdout);
    // The F16 path may choose a different reduction order for single-token decode.
    GGML_ASSERT(peak < 1e-3f && error/energy < 2e-6);
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_name("CUDA0", nullptr));
    GGML_ASSERT(backend);
    check_support(backend.get());
    for (int width : { 64, 128, 256 }) {
        check_set_rows(backend.get(), width, GGML_TYPE_I64);
        check_set_rows(backend.get(), width, GGML_TYPE_I32);
    }
    check_set_rows(backend.get(), 256, GGML_TYPE_I64, 1);
    check_set_rows(backend.get(), 192, GGML_TYPE_I32, 8, true);
    check_copy(backend.get());
    attention_tests attn(backend.get());
    // Measure the exact workspace for long contexts without allocating any
    // cache, mask or output buffers. Exercise both sides of each boundary.
    attn.check(48, 4095, false, layout::reserve_only);
    attn.check(32, 262143, false, layout::reserve_only);
    for (int n_q : { 8, 31, 32, 47, 48, 128 }) {
        attn.check(n_q, 262144, true, layout::reserve_only);
        attn.check(n_q, 524288, false, layout::reserve_only);
    }
    attn.check(1024, 1536, true, layout::odd_mask);
    for (bool masked : { false, true }) {
        attn.check(1, 512, masked);
        attn.check(2, masked ? 256 : 257, masked);
        attn.check(4, masked ? 512 : 259, masked);
        attn.check(8, 256, masked);
        attn.check(8, 8192, masked);
        for (int n_q : { 31, 32, 63, 64, 127, 128, 129 }) {
            attn.check(n_q, 512, masked);
        }
        attn.check(47, 4096, masked);
        attn.check(48, 4096, masked);
        attn.check(128, 512, masked, masked ? layout::padded : layout::padded_v);
        attn.check(1024, 1536, masked);
    }
}
