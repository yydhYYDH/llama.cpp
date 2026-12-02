#include "ggml-cpp.h"
#include "ggml-hexagon.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

using pack_expert_t = size_t (*)(void *, const void *, int, int64_t, int64_t);

static void check_bank(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft, pack_expert_t pack,
                       ggml_backend_hexagon_expert_slot_size_t slot_size,
                       ggml_backend_hexagon_set_tiled_expert_t upload, ggml_type type, bool compute) {
    constexpr int k = 256;
    constexpr int n = 32;
    constexpr int slots = 2;
    ggml_context_ptr ctx(ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true}));
    GGML_ASSERT(ctx);
    auto * bank = ggml_new_tensor_3d(ctx.get(), type, k, n, slots);
    const auto stride = pack(nullptr, nullptr, type, k, n);
    GGML_ASSERT(stride > 0 && ggml_backend_buft_get_alloc_size(buft, bank) == slots * stride);
    GGML_ASSERT(!slot_size(bank));

    ggml_backend_buffer_ptr weights(ggml_backend_buft_alloc_buffer(buft, slots * stride));
    GGML_ASSERT(weights && ggml_backend_tensor_alloc(weights.get(), bank,
                ggml_backend_buffer_get_base(weights.get())) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(slot_size(bank) == stride);
    GGML_ASSERT((type == GGML_TYPE_Q2_K && stride == bank->nb[2]) ||
                (type == GGML_TYPE_Q3_K && stride > bank->nb[2]));

    std::array<std::vector<uint8_t>, slots> tiles;
    std::array<std::array<float, n>, slots> expected{};
    std::vector<uint8_t> raw(bank->nb[2]);
    std::vector<float> matrix(k * n);
    for (int slot = 0; slot < slots; ++slot) {
        for (int i = 0; i < k * n; ++i) {
            matrix[i] = (1 + slot) * (1 + i % 13) / 16.0f;
        }
        GGML_ASSERT(ggml_quantize_chunk(type, matrix.data(), raw.data(), 0, n, k, nullptr) == raw.size());
        tiles[slot].resize(stride);
        GGML_ASSERT(pack(tiles[slot].data(), raw.data(), type, k, n) == stride);
        GGML_ASSERT(upload(bank, slot, tiles[slot].data(), stride));
        ggml_get_type_traits(type)->to_float(raw.data(), matrix.data(), k * n);
        for (int row = 0; row < n; ++row) {
            expected[slot][row] = std::accumulate(matrix.data() + row * k, matrix.data() + (row + 1) * k, 0.0f);
        }
    }

    auto * view = ggml_view_2d(ctx.get(), bank, k, n, bank->nb[1], bank->nb[2]);
    GGML_ASSERT(ggml_backend_view_init(view) == GGML_STATUS_FAILED);
    GGML_ASSERT(!upload(view, 0, tiles[0].data(), stride));
    GGML_ASSERT(!upload(bank, -1, tiles[0].data(), stride));
    GGML_ASSERT(!upload(bank, slots, tiles[0].data(), stride));
    GGML_ASSERT(!upload(bank, 0, tiles[0].data(), stride - 1));
    GGML_ASSERT(!upload(bank, 0, nullptr, stride));
    GGML_ASSERT(!upload(bank, 0, bank->data, stride));
    for (int slot = 0; slot < slots; ++slot) {
        GGML_ASSERT(std::memcmp((const uint8_t *) bank->data + slot * stride, tiles[slot].data(), stride) == 0);
    }

    if (compute) {
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        GGML_ASSERT(backend);
        auto * activation = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, 1);
        auto * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, 1);
        auto * output = ggml_mul_mat_id(ctx.get(), bank, activation, ids);
        auto * graph = ggml_new_graph_custom(ctx.get(), 8, false);
        ggml_build_forward_expand(graph, output);
        ggml_backend_buffer_ptr activations(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        GGML_ASSERT(activations && ggml_backend_dev_supports_op(dev, output));
        std::array<float, k> input;
        input.fill(1.0f);
        ggml_backend_tensor_set(activation, input.data(), 0, sizeof(input));
        const int32_t selected = 1;
        ggml_backend_tensor_set(ids, &selected, 0, sizeof(selected));

        auto check_result = [&](const std::array<float, n> & reference) {
            std::array<float, n> result;
            ggml_backend_tensor_get(output, result.data(), 0, sizeof(result));
            for (int row = 0; row < n; ++row) {
                GGML_ASSERT(std::abs(result[row] - reference[row]) <= 0.03f * std::abs(reference[row]) + 0.01f);
            }
        };

        GGML_ASSERT(ggml_backend_graph_compute_async(backend.get(), graph) == GGML_STATUS_SUCCESS);
        // The replacement must wait for the queued consumer to finish with the old slot.
        GGML_ASSERT(upload(bank, selected, tiles[0].data(), stride));
        check_result(expected[selected]);
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS);
        check_result(expected[0]);
    }
    std::printf("%s: %zu bytes/slot, %s OK\n", ggml_type_name(type), stride, compute ? "upload and MUL_MAT_ID" : "upload");
}

int main(int argc, char ** argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && std::strcmp(argv[2], "--compute") != 0)) {
        std::fprintf(stderr, "usage: %s <libggml-hexagon.so> [--compute]\n", argv[0]);
        return 2;
    }
    auto reg = ggml_backend_load(argv[1]);
    GGML_ASSERT(reg && ggml_backend_reg_dev_count(reg) > 0);
    auto dev = ggml_backend_reg_dev_get(reg, 0);
    auto expert_buft = reinterpret_cast<ggml_backend_hexagon_expert_buft_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_expert_buft"));
    auto slot_size = reinterpret_cast<ggml_backend_hexagon_expert_slot_size_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_expert_slot_size"));
    auto upload = reinterpret_cast<ggml_backend_hexagon_set_tiled_expert_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_set_tiled_expert"));
    auto pack = reinterpret_cast<pack_expert_t>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_pack_moe_expert"));
    GGML_ASSERT(expert_buft && slot_size && upload && pack);
    auto buft = expert_buft(dev);
    GGML_ASSERT(buft && ggml_backend_dev_supports_buft(dev, buft));
    check_bank(dev, buft, pack, slot_size, upload, GGML_TYPE_Q2_K, argc == 3);
    check_bank(dev, buft, pack, slot_size, upload, GGML_TYPE_Q3_K, argc == 3);
    return 0;
}
