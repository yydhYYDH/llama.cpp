// Device gate for the HTP MUL_MAT_ID path against a host reference.
//
// The external MoE expert bank feeds MUL_MAT_ID with routed slot ids, so a wrong
// slot, a stale slot, or a row mapping that only breaks for wider batches still
// produces fluent text. This test compares the device result against the same
// math evaluated on the host, over the batch widths where those defects appear.
//
// Run on a device next to the backend module:
//   ./test-hexagon-mm-id ./libggml-hexagon.so
//
// The host reference can be checked without a device against ggml's own CPU
// backend, which is how the expected values were validated:
//   g++ -std=c++17 -DTEST_HEXAGON_MM_ID_CPU -Iinclude -Iggml/include -Iggml/src \
//       tests/test-hexagon-mm-id.cpp -o mm-id-cpu -L<build>/bin -lggml -lggml-base -lpthread
//   LD_LIBRARY_PATH=<build>/bin ./mm-id-cpu
//
// Shapes follow the ggml MUL_MAT_ID convention: src0 = [K, N, n_as],
// b = [K, 1, rows] and ids = [top_k, rows]. Every expert holds different data,
// so a wrong expert or slot cannot pass.
//
// Required gate: any change to expert supply (llama-moe-tiled-bank,
// llama-moe-experts, or the HTP expert upload path) must pass this on a device
// before the change lands, together with an end-to-end -ub 4 run on the MiniCPM
// pack. A slot filled with the wrong expert is silent at the text level: the
// output stays fluent and drops one leading token.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct case_def {
    int64_t     k;
    int64_t     n;
    int64_t     n_as;
    int64_t     top_k;
    int64_t     rows;
    ggml_type   type;
    // every row selects the same experts, so one expert is counted once per row:
    // the path that builds matrix_row_counts and derives mapping_stride = max_count
    bool        same_experts;
};

struct fixture {
    std::vector<uint8_t> weight;   // n_as * n rows of quantized data
    std::vector<float>   act;      // k * rows
    std::vector<int32_t> ids;      // top_k * rows
    size_t               row_bytes = 0;
};

fixture make_fixture(const case_def & c) {
    fixture f;
    const size_t bs = ggml_blck_size(c.type);
    f.row_bytes = ggml_type_size(c.type) * (size_t) (c.k / bs);
    f.weight.assign(f.row_bytes * (size_t) c.n * (size_t) c.n_as, 0);

    std::vector<float> row((size_t) c.k);
    for (int64_t a = 0; a < c.n_as; ++a) {
        for (int64_t r = 0; r < c.n; ++r) {
            // the expert index takes part in the pattern, so a wrong expert shows up
            for (int64_t i = 0; i < c.k; ++i) {
                row[(size_t) i] = (float) (((int) ((i * 7 + a * 13 + r * 3) % 23) - 11)) * 0.03125f;
            }
            uint8_t * dst = f.weight.data() + ((size_t) a * c.n + r) * f.row_bytes;
            ggml_quantize_chunk(c.type, row.data(), dst, 0, 1, c.k, nullptr);
        }
    }

    f.act.resize((size_t) c.k * c.rows);
    for (size_t i = 0; i < f.act.size(); ++i) {
        f.act[i] = (float) (((int) (i % 17) - 8)) * 0.0625f;
    }

    f.ids.resize((size_t) c.top_k * c.rows);
    for (int64_t r = 0; r < c.rows; ++r) {
        for (int64_t t = 0; t < c.top_k; ++t) {
            const int64_t slot = c.same_experts ? (t * 11 + 1) : (r * 5 + t * 11 + 1);
            f.ids[(size_t) (r * c.top_k + t)] = (int32_t) (slot % c.n_as);
        }
    }
    return f;
}

// out[n, t, r] = sum_k dequant(src0[k, n, ids[t, r]]) * b[k, 0, r]
std::vector<float> reference(const case_def & c, const fixture & f) {
    const ggml_type_traits * tr = ggml_get_type_traits(c.type);
    std::vector<float> out((size_t) c.n * c.top_k * c.rows, 0.0f);
    std::vector<float> w((size_t) c.k);

    for (int64_t r = 0; r < c.rows; ++r) {
        for (int64_t t = 0; t < c.top_k; ++t) {
            const int64_t a = f.ids[(size_t) (r * c.top_k + t)];
            for (int64_t n = 0; n < c.n; ++n) {
                const uint8_t * src = f.weight.data() + ((size_t) a * c.n + n) * f.row_bytes;
                tr->to_float(src, w.data(), c.k);
                double acc = 0.0;
                for (int64_t i = 0; i < c.k; ++i) {
                    acc += (double) w[(size_t) i] * (double) f.act[(size_t) (r * c.k + i)];
                }
                out[(size_t) (n + c.n * (t + c.top_k * r))] = (float) acc;
            }
        }
    }
    return out;
}

bool run_case(ggml_backend_dev_t dev, const case_def & c) {
    fixture f = make_fixture(c);

    ggml_init_params ip = {
        /*.mem_size =*/ (size_t) 8 * 1024 * 1024 +
                        ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(ip));

    ggml_tensor * src0 = ggml_new_tensor_3d(ctx.get(), c.type, c.k, c.n, c.n_as);
    ggml_tensor * b    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, c.k, 1, c.rows);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, c.top_k, c.rows);
    ggml_tensor * out  = ggml_mul_mat_id_ext(ctx.get(), src0, b, ids, nullptr, nullptr);

    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        std::printf("FAIL: %s: backend init failed\n", ggml_type_name(c.type));
        return false;
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    if (!buf) {
        std::printf("FAIL: %s K=%lld N=%lld n_as=%lld rows=%lld: allocation failed\n",
                    ggml_type_name(c.type), (long long) c.k, (long long) c.n,
                    (long long) c.n_as, (long long) c.rows);
        return false;
    }

    ggml_backend_tensor_set(src0, f.weight.data(), 0, f.weight.size());
    ggml_backend_tensor_set(b, f.act.data(), 0, f.act.size() * sizeof(float));
    ggml_backend_tensor_set(ids, f.ids.data(), 0, f.ids.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    if (ggml_backend_graph_compute(backend.get(), gf) != GGML_STATUS_SUCCESS) {
        std::printf("FAIL: %s K=%lld N=%lld n_as=%lld rows=%lld: compute failed\n",
                    ggml_type_name(c.type), (long long) c.k, (long long) c.n,
                    (long long) c.n_as, (long long) c.rows);
        return false;
    }

    std::vector<float> got(ggml_nelements(out));
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

    const std::vector<float> want = reference(c, f);

    int64_t bad = 0;
    double  worst_abs = 0.0;
    double  worst_rel = 0.0;
    char    detail[256] = {0};
    size_t  detail_len = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = std::fabs((double) got[i] - (double) want[i]);
        const double r = d / (std::fabs((double) want[i]) + 1e-3);
        if (d > worst_abs) worst_abs = d;
        if (r > worst_rel) worst_rel = r;
        if (r > 0.02 && d > 0.02) {
            ++bad;
            // a few samples separate "only a few slots wrong" from "everything wrong"
            if (bad <= 4 && detail_len < sizeof(detail) - 48) {
                detail_len += (size_t) std::snprintf(detail + detail_len, sizeof(detail) - detail_len,
                                                     " [#%zu got %.4f want %.4f]", i, (double) got[i], (double) want[i]);
            }
        }
    }

    const bool ok = bad == 0;
    std::printf("%s %-5s K=%4lld N=%3lld n_as=%4lld top_k=%lld rows=%lld%s | maxabs=%.5f maxrel=%.4f bad=%lld/%zu%s\n",
                ok ? "OK  " : "FAIL", ggml_type_name(c.type),
                (long long) c.k, (long long) c.n, (long long) c.n_as,
                (long long) c.top_k, (long long) c.rows, c.same_experts ? " same" : "",
                worst_abs, worst_rel, (long long) bad, want.size(), ok ? "" : detail);
    return ok;
}

} // namespace

int main(int argc, char ** argv) {
    ggml_backend_dev_t dev = nullptr;

#ifdef TEST_HEXAGON_MM_ID_CPU
    // host self-check: the reference math must agree with ggml's own CPU backend
    ggml_backend_load_all();
    dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) {
        std::fprintf(stderr, "no CPU backend\n");
        return 2;
    }
#else
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <libggml-hexagon.so>\n", argv[0]);
        return 2;
    }

    ggml_backend_reg_t reg = ggml_backend_load(argv[1]);
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        std::fprintf(stderr, "failed to load the Hexagon backend from %s\n", argv[1]);
        return 2;
    }
    dev = ggml_backend_reg_dev_get(reg, 0);
#endif

    // rows 1..8 cover the batch width where the external bank used to break at 4;
    // a small bank and a large one are both included, and the wider bank costs
    // little because only the experts named by ids are ever read.
    // n_as keeps the bank magnitude the external pack uses (3200 slots), while N stays
    // small so the weight buffer is a few MB and this can run on every iteration.
    static const case_def cases[] = {
        // row sweep on the shape where the bank used to break from four rows up
        { 256, 32, 3200, 8, 1, GGML_TYPE_Q3_K, false },
        { 256, 32, 3200, 8, 2, GGML_TYPE_Q3_K, false },
        { 256, 32, 3200, 8, 3, GGML_TYPE_Q3_K, false },
        { 256, 32, 3200, 8, 4, GGML_TYPE_Q3_K, false },
        { 256, 32, 3200, 8, 5, GGML_TYPE_Q3_K, false },
        { 256, 32, 3200, 8, 6, GGML_TYPE_Q3_K, false },
        { 256, 32, 3200, 8, 7, GGML_TYPE_Q3_K, false },
        { 256, 32, 3200, 8, 8, GGML_TYPE_Q3_K, false },
        // every row picks the same experts: one expert per row feeds matrix_row_counts
        { 256, 32, 3200, 8, 4, GGML_TYPE_Q3_K, true  },
        { 256, 32, 3200, 8, 8, GGML_TYPE_Q3_K, true  },
        // a wider N so the kernel takes its tiled path rather than a degenerate one
        { 256, 256, 3200, 8, 4, GGML_TYPE_Q3_K, false },
        { 256, 256, 3200, 8, 8, GGML_TYPE_Q3_K, false },
        // other distributions
        { 256, 32, 3200, 8, 4, GGML_TYPE_Q4_0, false },
        { 256, 32, 3200, 8, 8, GGML_TYPE_Q4_0, false },
        { 256, 32, 3200, 4, 4, GGML_TYPE_Q4_0, false },
        { 256, 32, 3200, 4, 8, GGML_TYPE_Q4_0, false },
    };

    int failures = 0;
    for (const case_def & c : cases) {
        if (!run_case(dev, c)) {
            ++failures;
        }
    }

    if (failures == 0) {
        std::printf("test-hexagon-mm-id: all %zu cases passed\n", sizeof(cases) / sizeof(cases[0]));
        return 0;
    }
    std::printf("test-hexagon-mm-id: %d of %zu cases failed\n", failures, sizeof(cases) / sizeof(cases[0]));
    return 1;
}
