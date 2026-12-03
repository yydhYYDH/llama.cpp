// test-moe-prediction.cpp: checks the router path used for the cross-layer expert prediction.
//
// The prediction reuses the selection transform of the real path, so a gap in the
// selection bias or in the expert-group mask is a wrong prediction in the model.
// The fixtures compare both paths against a host reference that applies the same
// transform, and a fixture where the bias or the mask changes the top-k.

#include "llama-graph.h"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static int fails = 0;

static void check(bool cond, const char * msg) {
    if (!cond) {
        printf("FAIL: %s\n", msg);
        ++fails;
    }
}

struct fixture_case {
    const char * name;
    int64_t n_expert;
    int64_t n_expert_used;
    int64_t n_tokens;
    bool bias;
    int64_t n_expert_groups;
    int64_t n_group_used;
    llama_expert_gating_func_type gating;
    std::vector<float> logits;    // [n_expert, n_tokens]
    std::vector<float> bias_vals; // [n_expert], empty when bias is false
};

static std::vector<float> host_probs(const fixture_case & c) {
    const int64_t n_expert = c.n_expert;
    std::vector<float> probs(c.logits.size());

    for (int64_t t = 0; t < c.n_tokens; ++t) {
        const float * x = c.logits.data() + t*n_expert;
        float * p = probs.data() + t*n_expert;

        if (c.gating == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX) {
            float max_x = x[0];
            for (int64_t e = 1; e < n_expert; ++e) {
                max_x = std::max(max_x, x[e]);
            }
            float sum = 0.0f;
            for (int64_t e = 0; e < n_expert; ++e) {
                p[e] = expf(x[e] - max_x);
                sum += p[e];
            }
            for (int64_t e = 0; e < n_expert; ++e) {
                p[e] /= sum;
            }
        } else if (c.gating == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID) {
            for (int64_t e = 0; e < n_expert; ++e) {
                p[e] = 1.0f/(1.0f + expf(-x[e]));
            }
        } else if (c.gating == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
            for (int64_t e = 0; e < n_expert; ++e) {
                p[e] = sqrtf(log1pf(expf(x[e])));
            }
        } else {
            for (int64_t e = 0; e < n_expert; ++e) {
                p[e] = x[e];
            }
        }
    }

    return probs;
}

static std::vector<int32_t> host_select(const fixture_case & c, bool with_bias, bool with_groups) {
    const int64_t n_expert = c.n_expert;
    const std::vector<float> probs = host_probs(c);

    std::vector<int32_t> ids(c.n_expert_used*c.n_tokens);

    for (int64_t t = 0; t < c.n_tokens; ++t) {
        std::vector<float> sel(probs.begin() + t*n_expert, probs.begin() + (t + 1)*n_expert);

        if (with_bias && c.bias) {
            for (int64_t e = 0; e < n_expert; ++e) {
                sel[e] += c.bias_vals[e];
            }
        }

        if (with_groups && c.n_expert_groups > 1) {
            const int64_t n_exp_per_group = n_expert/c.n_expert_groups;

            std::vector<float> group_scores(c.n_expert_groups);
            for (int64_t g = 0; g < c.n_expert_groups; ++g) {
                std::vector<float> group(sel.begin() + g*n_exp_per_group, sel.begin() + (g + 1)*n_exp_per_group);
                std::sort(group.begin(), group.end(), std::greater<float>());
                group_scores[g] = group[0] + group[1]; // the mask sums the two best experts of the group
            }

            std::vector<bool> used(c.n_expert_groups, false);
            for (int64_t u = 0; u < c.n_group_used; ++u) {
                int64_t best = -1;
                for (int64_t g = 0; g < c.n_expert_groups; ++g) {
                    if (!used[g] && (best < 0 || group_scores[g] > group_scores[best])) {
                        best = g;
                    }
                }
                used[best] = true;
            }

            for (int64_t g = 0; g < c.n_expert_groups; ++g) {
                if (used[g]) {
                    continue;
                }
                for (int64_t i = 0; i < n_exp_per_group; ++i) {
                    sel[g*n_exp_per_group + i] = -INFINITY;
                }
            }
        }

        for (int64_t k = 0; k < c.n_expert_used; ++k) {
            int64_t best = 0;
            for (int64_t e = 1; e < n_expert; ++e) {
                if (sel[e] > sel[best]) {
                    best = e;
                }
            }
            ids[t*c.n_expert_used + k] = (int32_t) best;
            sel[best] = -INFINITY;
        }
    }

    return ids;
}

// ids of a [n_expert_used, n_tokens] I32 tensor, a view of the argsort result or contiguous
static std::vector<int32_t> tensor_ids(const ggml_tensor * t) {
    std::vector<int32_t> ids(ggml_nelements(t));
    for (int64_t row = 0; row < t->ne[1]; ++row) {
        const int32_t * src = (const int32_t *) ((const uint8_t *) t->data + row*t->nb[1]);
        for (int64_t i = 0; i < t->ne[0]; ++i) {
            ids[row*t->ne[0] + i] = src[i];
        }
    }
    return ids;
}

static std::vector<int32_t> sorted(std::vector<int32_t> ids, int64_t n) {
    for (size_t i = 0; i < ids.size(); i += n) {
        std::sort(ids.begin() + i, ids.begin() + i + n);
    }
    return ids;
}

static void run_case(const fixture_case & c) {
    struct ggml_init_params params = {
        /* .mem_size   = */ 16u << 20,
        /* .mem_base   = */ NULL,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(params);

    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.n_expert, c.n_tokens);
    memcpy(logits->data, c.logits.data(), c.logits.size()*sizeof(float));

    ggml_tensor * bias = nullptr;
    if (c.bias) {
        bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.n_expert);
        memcpy(bias->data, c.bias_vals.data(), c.bias_vals.size()*sizeof(float));
    }

    // the real path tags its tensors, the prediction path does not
    int n_tagged = 0;
    const llm_graph_moe_tag tag = [&](ggml_tensor * cur, const char *) {
        ++n_tagged;
        ggml_set_name(cur, "tagged");
    };

    const llm_graph_moe_select real = llm_graph_build_moe_select(ctx, logits, bias, nullptr, LLM_ARCH_UNKNOWN,
            c.n_expert, c.n_expert_used, c.n_tokens, c.n_expert_groups, c.n_group_used, c.gating, &tag);

    ggml_tensor * predicted = llm_graph_build_moe_predict(ctx, logits, bias, LLM_ARCH_UNKNOWN,
            c.n_expert, c.n_expert_used, c.n_tokens, c.n_expert_groups, c.n_group_used, c.gating);

    // the callback reads the predicted tensor with ggml_nelements, so it must be contiguous
    check(predicted->type == GGML_TYPE_I32, "the predicted tensor is not I32");
    check(predicted->ne[0] == c.n_expert_used && predicted->ne[1] == c.n_tokens, "the predicted tensor has the wrong shape");
    check(ggml_is_contiguous(predicted), "the predicted tensor is not contiguous");
    check((int64_t) ggml_nelements(predicted) == c.n_expert_used*c.n_tokens, "the predicted tensor has the wrong element count");
    check(n_tagged > 0, "the real path did not tag its tensors");

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, real.selected_experts);
    ggml_build_forward_expand(gf, predicted);
    ggml_graph_compute_with_ctx(ctx, gf, 2);

    const std::vector<int32_t> real_ids = tensor_ids(real.selected_experts);
    const std::vector<int32_t> pred_ids = tensor_ids(predicted);
    const std::vector<int32_t> ref_ids = host_select(c, true, true);

    check(real_ids == pred_ids, "the prediction ids differ from the real ids");
    check(real_ids == ref_ids, "the real ids differ from the host reference");
    check(pred_ids == ref_ids, "the prediction ids differ from the host reference");

    // both paths must apply the bias and the group mask, else the fixtures above pass by accident
    if (c.bias) {
        const std::vector<int32_t> no_bias = host_select(c, false, true);
        check(sorted(real_ids, c.n_expert_used) != sorted(no_bias, c.n_expert_used),
                "the bias does not change the top-k, the fixture proves nothing");
    }
    if (c.n_expert_groups > 1) {
        const std::vector<int32_t> no_mask = host_select(c, true, false);
        check(sorted(real_ids, c.n_expert_used) != sorted(no_mask, c.n_expert_used),
                "the group mask does not change the top-k, the fixture proves nothing");
    }

    printf("%-28s expert=%lld used=%lld tokens=%lld groups=%lld/%lld bias=%d: %s\n",
            c.name, (long long) c.n_expert, (long long) c.n_expert_used, (long long) c.n_tokens,
            (long long) c.n_expert_groups, (long long) c.n_group_used, c.bias ? 1 : 0,
            real_ids == pred_ids && real_ids == ref_ids ? "OK" : "FAIL");

    ggml_free(ctx);
}

int main(void) {
    constexpr int64_t n_expert = 8;

    // distinct values per expert, so the top-k has no ties
    std::vector<float> base(n_expert);
    for (int64_t e = 0; e < n_expert; ++e) {
        base[e] = (float) ((e*37 + 11) % 101)*0.1f - 5.0f;
    }

    std::vector<float> base4(4*n_expert);
    for (int64_t t = 0; t < 4; ++t) {
        for (int64_t e = 0; e < n_expert; ++e) {
            base4[t*n_expert + e] = (float) ((e*37 + 11 + 17*t) % 101)*0.1f - 5.0f;
        }
    }

    // the bias pushes experts 1 and 4 into the top-k and the experts the plain router picks out of it
    std::vector<float> bias(n_expert, 0.0f);
    bias[1] =  10.0f;
    bias[4] =  10.0f;
    bias[2] = -10.0f;
    bias[5] = -10.0f;

    // group 0 holds the best single expert, group 1 the best pair, so the mask moves the second id
    const std::vector<float> grouped = { 10.0f, -30.0f, -30.0f, -30.0f, 9.9f, 9.8f, -30.0f, -30.0f };

    std::vector<float> grouped4(4*n_expert);
    for (int64_t t = 0; t < 4; ++t) {
        for (int64_t e = 0; e < n_expert; ++e) {
            grouped4[t*n_expert + e] = t % 2 == 0 ? grouped[e] : base[e];
        }
    }

    const fixture_case cases[] = {
        { "plain softmax",    n_expert, 2, 1, false, 0, 0, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,  base,         {} },
        { "plain softmax x4", n_expert, 2, 4, false, 0, 0, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,  base4,        {} },
        { "plain sigmoid",    n_expert, 2, 1, false, 0, 0, LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,  base,         {} },
        { "plain sqrt_softplus", n_expert, 2, 1, false, 0, 0, LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS, base,  {} },
        { "selection bias",   n_expert, 2, 1, true,  0, 0, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,  base,         bias },
        { "group mask",       n_expert, 2, 1, false, 2, 1, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,  grouped,      {} },
        { "group mask x4",    n_expert, 2, 4, false, 2, 1, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,  grouped4,     {} },
    };

    for (const fixture_case & c : cases) {
        run_case(c);
    }

    printf(fails == 0 ? "all moe prediction checks passed\n" : "%d moe prediction checks FAILED\n", fails);
    return fails == 0 ? 0 : 1;
}
