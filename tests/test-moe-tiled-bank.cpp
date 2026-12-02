#include "../src/llama-moe-tiled-bank.h"
#include "../src/llama-moe-experts.h"

#include "ggml-backend-impl.h"
#include "ggml-cpp.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

static size_t uploads = 0;
static size_t allocations = 0;
static size_t fail_upload = 0;

static size_t pack_size(void *, const void *, int type, int64_t ne0, int64_t ne1) {
    return type == GGML_TYPE_Q3_K && ne0 == 256 && ne1 == 32 ? 4096 : 0;
}

static size_t slot_size(const ggml_tensor * tensor) {
    return pack_size(nullptr, nullptr, tensor->type, tensor->ne[0], tensor->ne[1]);
}

static bool upload(ggml_tensor * tensor, int64_t slot, const void * data, size_t size) {
    ++uploads;
    if (uploads == fail_upload) {
        return false;
    }
    GGML_ASSERT(slot >= 0 && slot < tensor->ne[2] && size == slot_size(tensor));
    std::memcpy(static_cast<uint8_t *>(tensor->data) + slot * size, data, size);
    return true;
}

static ggml_backend_buffer_type * expert_buft(ggml_backend_dev_t) {
    static ggml_backend_buffer_type buft = [] {
        ggml_backend_buffer_type result = {};
        result.iface.get_name = [](ggml_backend_buffer_type_t) { return "TEST-EXPERT"; };
        result.iface.get_alignment = [](ggml_backend_buffer_type_t) { return size_t(1); };
        result.iface.get_alloc_size = [](ggml_backend_buffer_type_t, const ggml_tensor * tensor) {
            return slot_size(tensor) * tensor->ne[2];
        };
        result.iface.alloc_buffer = [](ggml_backend_buffer_type_t type, size_t size) {
            auto * bytes = new std::vector<uint8_t>(size);
            ggml_backend_buffer_i iface = {};
            iface.get_base = [](ggml_backend_buffer_t buffer) {
                return static_cast<void *>(static_cast<std::vector<uint8_t> *>(buffer->context)->data());
            };
            iface.free_buffer = [](ggml_backend_buffer_t buffer) {
                delete static_cast<std::vector<uint8_t> *>(buffer->context);
            };
            ++allocations;
            return ggml_backend_buffer_init(type, iface, bytes, size);
        };
        return result;
    }();
    return &buft;
}

static ggml_backend_device * test_device() {
    static ggml_backend_reg reg = [] {
        ggml_backend_reg result = {};
        result.api_version = GGML_BACKEND_API_VERSION;
        result.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
            if (std::strcmp(name, "ggml_backend_hexagon_expert_buft") == 0) { return reinterpret_cast<void *>(expert_buft); }
            if (std::strcmp(name, "ggml_backend_hexagon_expert_slot_size") == 0) { return reinterpret_cast<void *>(slot_size); }
            if (std::strcmp(name, "ggml_backend_hexagon_set_tiled_expert") == 0) { return reinterpret_cast<void *>(upload); }
            if (std::strcmp(name, "ggml_backend_pack_moe_expert") == 0) { return reinterpret_cast<void *>(pack_size); }
            return nullptr;
        };
        return result;
    }();
    static ggml_backend_device dev = [] {
        ggml_backend_device result = {};
        result.reg = &reg;
        result.iface.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
            return buft == expert_buft(nullptr);
        };
        return result;
    }();
    return &dev;
}

static void rejects(const std::function<void()> & call) {
    try {
        call();
    } catch (const std::exception &) {
        return;
    }
    GGML_ABORT("invalid external expert demand was accepted");
}

struct fixture {
    fs::path directory = fs::temp_directory_path() / ("llama-moe-bank-" + std::to_string(std::random_device{}()));

    fixture() {
        GGML_ASSERT(fs::create_directory(directory));
        json manifest = {
            {"schema_version", 1}, {"experts_kind", "omni_moe_gguf"}, {"layout", "layer_major_expert"},
            {"backend_layout", "hexagon-tiled-v1"},
            {"model", {{"arch", "qwen35moe"}, {"expert_count", 4}, {"expert_used_count", 2}}},
            {"entries", json::array()},
        };
        const std::array<const char *, 3> families{"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
        const size_t raw_size = ggml_row_size(GGML_TYPE_Q3_K, 256) * 32;
        for (int layer = 0; layer < 2; ++layer) {
            const auto filename = std::to_string(layer) + ".bin";
            std::ofstream shard(directory / filename, std::ios::binary);
            for (int expert = 0; expert < 4; ++expert) {
                for (size_t family = 0; family < families.size(); ++family) {
                    const std::vector<char> bytes(4096, layer * 40 + expert * 5 + family);
                    shard.write(bytes.data(), bytes.size());
                }
            }
            for (size_t family = 0; family < families.size(); ++family) {
                const auto name = "blk." + std::to_string(layer) + "." + families[family];
                manifest["entries"].push_back({
                    {"layer", layer}, {"tensor_family", families[family]}, {"tensor_name", name + ".weight"},
                    {"quant_type", "Q3_K"}, {"shape", {256, 32, 4}}, {"repacked_file", filename},
                    {"repacked_offset", family * raw_size}, {"expert_stride", 3 * raw_size},
                    {"bytes_per_expert", raw_size}, {"exact_byte_length", 4 * raw_size},
                });
            }
        }
        std::ofstream(directory / "manifest.json") << manifest;
    }

    ~fixture() {
        std::error_code ignored;
        fs::remove_all(directory, ignored);
    }
};

static void check_split_callback() {
    ggml_backend_load_all();
    ggml_backend_ptr producer(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_ptr consumer(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    GGML_ASSERT(producer && consumer);
    ggml_backend_t backends[] = {producer.get(), consumer.get()};
    auto * cpu_buft = ggml_backend_get_default_buffer_type(producer.get());
    // Distinct bufts keep the scheduler from merging the two CPU assignments.
    auto second_buft = *cpu_buft;
    ggml_backend_buffer_type_t bufts[] = {cpu_buft, &second_buft};
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 2, 16, false, true));
    ggml_context_ptr context(ggml_init({4 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true}));
    auto * input = ggml_new_tensor_1d(context.get(), GGML_TYPE_I32, 1);
    auto * marker = ggml_cont(context.get(), input);
    auto * output = ggml_cont(context.get(), marker);
    ggml_set_input(input);
    ggml_set_output(output);

    auto * graph = ggml_new_graph_custom(context.get(), 16, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_sched_set_tensor_backend(sched.get(), marker, producer.get());
    ggml_backend_sched_set_tensor_backend(sched.get(), output, consumer.get());
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));

    struct split_state {
        ggml_backend_t producer;
        ggml_tensor * marker;
        int32_t replacement;
        bool fail = false;
        int consumed = 0;
    } state{producer.get(), marker, 7};

    ggml_backend_sched_set_post_split_callback(sched.get(), [](ggml_backend_t backend, ggml_cgraph * split, void * data) {
        auto & state = *static_cast<split_state *>(data);
        if (backend != state.producer) {
            ++state.consumed;
            return GGML_STATUS_SUCCESS;
        }
        for (int i = 0; i < ggml_graph_n_nodes(split); ++i) {
            if (ggml_graph_node(split, i) == state.marker) {
                if (state.fail) {
                    return GGML_STATUS_FAILED;
                }
                ggml_backend_synchronize(backend);
                ggml_backend_tensor_set(state.marker, &state.replacement, 0, sizeof(state.replacement));
            }
        }
        return GGML_STATUS_SUCCESS;
    }, &state);

    const int32_t original = 3;
    ggml_backend_tensor_set(input, &original, 0, sizeof(original));
    for (const int32_t expected : {7, 9}) {
        if (expected == 9) {
            ggml_backend_sched_set_eval_callback(sched.get(), [](ggml_tensor * tensor, bool ask, void * data) {
                return !ask || tensor == data;
            }, marker);
        }
        state.replacement = expected;
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
        int32_t actual = 0;
        ggml_backend_tensor_get(output, &actual, 0, sizeof(actual));
        GGML_ASSERT(actual == expected);
    }
    const int consumed = state.consumed;
    GGML_ASSERT(consumed >= 2);
    state.fail = true;
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_FAILED);
    GGML_ASSERT(state.consumed == consumed);

    ggml_backend_sched_set_eval_callback(sched.get(), [](ggml_tensor * tensor, bool ask, void * data) {
        return ask && tensor == data;
    }, marker);
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_ABORTED);
    GGML_ASSERT(state.consumed == consumed);
}

int main() {
    check_split_callback();
    llama_moe_tiled_selection selection;
    const std::array<int32_t, 6> ids{3, 1, 3, 2, 1, 2};
    selection.assign(ids.data(), ids.size(), 4, 3);
    GGML_ASSERT(selection.experts == std::vector<int32_t>({3, 1, 2}));
    GGML_ASSERT(selection.slots == std::vector<int32_t>({0, 1, 0, 2, 1, 2}));
    rejects([&] { selection.assign(ids.data(), ids.size(), 4, 2); });
    const int32_t negative = -1;
    const int32_t outside = 4;
    rejects([&] { selection.assign(&negative, 1, 4, 2); });
    rejects([&] { selection.assign(&outside, 1, 4, 2); });
    rejects([&] { selection.assign(nullptr, 1, 4, 2); });
    rejects([&] { selection.assign(ids.data(), ids.size(), 4, 0); });
    rejects([&] { selection.assign(ids.data(), ids.size(), 4, 5); });
    rejects([&] { selection.assign(ids.data(), std::numeric_limits<size_t>::max(), 4, 2); });
    selection.assign(nullptr, 0, 4, 2);
    GGML_ASSERT(selection.experts.empty() && selection.slots.empty());

    fixture data;
    llama_moe_experts manifest(data.directory.u8string().c_str());
    llama_moe_tiled_bank bank(manifest, test_device(), 2);
    GGML_ASSERT(allocations == 3 && bank.memory_size() == 3 * 4096 * 2);
    ggml_context_ptr ctx(ggml_init({4 * ggml_tensor_overhead(), nullptr, true}));
    auto * first = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q3_K, 256, 32, 4);
    auto * second = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q3_K, 256, 32, 4);
    ggml_set_name(first, "blk.0.ffn_gate_exps.weight");
    ggml_set_name(second, "blk.1.ffn_gate_exps.weight");
    auto * physical = bank.get_experts(first);
    GGML_ASSERT(physical && physical == bank.get_experts(second) && physical->ne[2] == 2);
    second->ne[2] = 2;
    rejects([&] { bank.get_experts(second); });
    second->ne[2] = 4;
    const std::array<int32_t, 4> input{3, 1, 3, 1};
    std::array<int32_t, 4> output;
    output.fill(-9);
    bank.prepare(0, input.data(), output.data(), input.size());
    GGML_ASSERT((output == std::array<int32_t, 4>({0, 1, 0, 1})));
    GGML_ASSERT(std::memcmp(physical->data, std::vector<uint8_t>(4096, 15).data(), 4096) == 0);
    GGML_ASSERT(static_cast<uint8_t *>(physical->data)[4096] == 5);
    bank.prepare(1, input.data(), output.data(), input.size());
    GGML_ASSERT(static_cast<uint8_t *>(physical->data)[0] == 55 && allocations == 3);

    const size_t previous_uploads = uploads;
    output.fill(-9);
    rejects([&] { bank.prepare(0, ids.data(), output.data(), ids.size()); });
    GGML_ASSERT(uploads == previous_uploads && output[0] == -9);
    rejects([&] { bank.prepare(0, &negative, output.data(), 1); });
    GGML_ASSERT(uploads == previous_uploads && output[0] == -9);
    rejects([&] { bank.prepare(9, input.data(), output.data(), input.size()); });
    rejects([&] { bank.prepare(0, output.data(), output.data(), output.size()); });
    fail_upload = uploads + 2;
    rejects([&] { bank.prepare(0, input.data(), output.data(), input.size()); });
    GGML_ASSERT(output[0] == -9);
    fail_upload = 0;
    bank.prepare(0, input.data(), output.data(), input.size());
    GGML_ASSERT((output == std::array<int32_t, 4>({0, 1, 0, 1})));
    fs::resize_file(data.directory / "0.bin", 1);
    output.fill(-9);
    rejects([&] { bank.prepare(0, input.data(), output.data(), input.size()); });
    GGML_ASSERT(output[0] == -9);
    GGML_ASSERT((input == std::array<int32_t, 4>({3, 1, 3, 1})));
}
