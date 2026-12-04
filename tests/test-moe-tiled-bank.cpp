#include "../src/llama-moe-tiled-bank.h"
#include "../src/llama-moe-bank-evict.h"
#include "../src/llama-moe-experts.h"

#include "ggml-backend-impl.h"
#include "ggml-cpp.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdlib>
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

// The U2a residency guarantees. Each check runs on its own fixture and its own bank.
static void check_residency(const fs::path & directory, bool direct_io) {
    llama_moe_experts manifest(directory.u8string().c_str());
    llama_moe_tiled_bank bank(manifest, test_device(), 3, 1, direct_io);
    ggml_context_ptr ctx(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}));
    auto * gate = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q3_K, 256, 32, 4);
    ggml_set_name(gate, "blk.0.ffn_gate_exps.weight");
    auto * physical = bank.get_experts(gate);
    GGML_ASSERT(physical);
    auto * base = static_cast<uint8_t *>(physical->data);
    // layer 0 writes expert * 5 + family, layer 1 writes 40 + expert * 5 + family
    auto resident = [&](int32_t slot) { return base[slot * 4096]; };

    // records 0..1: layer 0 takes experts 3, 1 into the first two free slots
    const std::array<int32_t, 2> first{3, 1};
    std::array<int32_t, 2> out;
    const size_t uploads_before = uploads;
    bank.begin_step();
    bank.prepare(0, first.data(), out.data(), first.size());
    GGML_ASSERT((out == std::array<int32_t, 2>({0, 1})));
    GGML_ASSERT(resident(0) == 15 && resident(1) == 5);
    GGML_ASSERT(uploads == uploads_before + 6); // 3 tensors per expert
    // the counters are cumulative over the life of the bank
    GGML_ASSERT(bank.stats().misses == 2 && bank.stats().hits == 0);

    // a second step that wants the same experts reads nothing at all
    bank.begin_step();
    bank.prepare(0, first.data(), out.data(), first.size());
    GGML_ASSERT(uploads == uploads_before + 6);
    // two experts, each read once from the shard of its layer
    GGML_ASSERT(bank.stats().hits == 2 && bank.stats().misses == 2 && bank.stats().bytes_read == 2 * 3 * 4096);
    GGML_ASSERT(bank.stats().unchanged == 1);

    // the same expert id of another layer is a different record: the shard is per layer,
    // so layer 1 must not be served the record layer 0 installed
    GGML_ASSERT(resident(out[0]) == 15 && resident(out[1]) == 5);
    bank.prepare(1, first.data(), out.data(), first.size());
    GGML_ASSERT(uploads == uploads_before + 12);
    GGML_ASSERT(resident(out[0]) == 40 + 15 && resident(out[1]) == 40 + 5);

    // one layer still fits when the bank is exactly its demand: a slot this call already
    // holds is not taken again, so nothing to grow into is fine
    const std::array<int32_t, 1> second{2};
    std::array<int32_t, 1> single;
    bank.prepare(1, second.data(), single.data(), second.size());
    GGML_ASSERT(resident(single[0]) == 40 + 2 * 5);

    // a new step reuses any slot, the layer 1 records did not survive for layer 0
    const std::array<int32_t, 3> three{0, 1, 3};
    std::array<int32_t, 3> triple;
    bank.begin_step();
    bank.prepare(0, three.data(), triple.data(), three.size());
    // INV-A: every expert of the demand owns a distinct slot
    GGML_ASSERT(triple[0] != triple[1] && triple[1] != triple[2] && triple[0] != triple[2]);
    // INV-C: each slot holds the record of the pair the output names
    for (size_t index = 0; index < three.size(); ++index) {
        GGML_ASSERT(resident(triple[index]) == three[index] * 5);
    }

    // INV-A under repetition: one expert is never handed two slots
    llama_moe_tiled_bank other(manifest, test_device(), 2);
    const std::array<int32_t, 4> repeat{0, 0, 0, 0};
    std::array<int32_t, 4> repeated;
    other.begin_step();
    other.prepare(0, repeat.data(), repeated.data(), repeat.size());
    GGML_ASSERT(repeated[0] == repeated[1] && repeated[1] == repeated[2] && repeated[2] == repeated[3]);
    GGML_ASSERT(other.stats().misses == 1);

    // a miss on a full bank replaces a slot, so the replaced expert is read again next time
    llama_moe_tiled_bank small(manifest, test_device(), 1);
    auto * small_physical = small.get_experts(gate);
    auto * small_base = static_cast<uint8_t *>(small_physical->data);
    const std::array<int32_t, 1> expert3{3};
    const std::array<int32_t, 1> expert2{2};
    std::array<int32_t, 1> one;
    small.begin_step();
    small.prepare(0, expert3.data(), one.data(), 1);
    GGML_ASSERT(one[0] == 0 && small_base[0] == 15);
    // one slot cannot hold two experts, so the next step has to replace it
    small.begin_step();
    small.prepare(0, expert2.data(), one.data(), 1);
    GGML_ASSERT(one[0] == 0 && small_base[0] == 10);
    const size_t small_reads = small.stats().misses;
    small.begin_step();
    small.prepare(0, expert3.data(), one.data(), 1);
    GGML_ASSERT(one[0] == 0 && small_base[0] == 15);
    GGML_ASSERT(small.stats().misses == small_reads + 1);

    // a step that repeats the resident expert hits, so the single slot is never rewritten
    const size_t small_hits = small.stats().hits;
    small.begin_step();
    small.prepare(0, expert3.data(), one.data(), 1);
    GGML_ASSERT(one[0] == 0 && small.stats().hits == small_hits + 1);
    GGML_ASSERT(small.stats().unchanged == 1);

    // A prefill splits its graph, so the layers of one step can reach prepare in any order.
    // Layer 0 asking for the ids layer 1 just installed must read its own records: the
    // shard is per layer, and serving layer 1's bytes to layer 0 would be a silent wrong
    // answer. This is the check that fails if the resident map is keyed by expert alone.
    llama_moe_tiled_bank split(manifest, test_device(), 3);
    auto * split_base = static_cast<uint8_t *>(split.get_experts(gate)->data);
    const std::array<int32_t, 1> e1{1};
    const std::array<int32_t, 1> e2{2};
    const std::array<int32_t, 1> e3{3};
    std::array<int32_t, 1> held;
    split.begin_step();
    split.prepare(1, e2.data(), held.data(), 1);
    GGML_ASSERT(split_base[held[0] * 4096] == 40 + 2 * 5);

    const std::array<int32_t, 2> demand{1, 2};
    std::array<int32_t, 2> split_out;
    const size_t cross_uploads = uploads;
    split.prepare(0, demand.data(), split_out.data(), demand.size());
    // both pairs are new for layer 0, whatever layer 1 left behind
    GGML_ASSERT(uploads == cross_uploads + 6);
    GGML_ASSERT(split_base[split_out[0] * 4096] == 1 * 5);
    GGML_ASSERT(split_base[split_out[1] * 4096] == 2 * 5);

    // the same layer leading two steps in a row still hits its own resident pairs
    split.begin_step();
    split.prepare(1, e3.data(), held.data(), 1);
    const int32_t slot3 = held[0];
    GGML_ASSERT(split_base[slot3 * 4096] == 40 + 3 * 5);
    const size_t keep_uploads = uploads;
    split.begin_step();
    split.prepare(1, e3.data(), held.data(), 1);
    GGML_ASSERT(uploads == keep_uploads && held[0] == slot3);
}

// The policy spellings the environment accepts. lfu<N> keeps the half-life of the decay.
static void check_evict_policy() {
    using policy = llama_moe_bank_policy;
    const auto lru = llama_moe_bank_policy_parse("lru");
    GGML_ASSERT(lru.type == policy::kind::lru && lru.half_life == 0);
    const auto lfu = llama_moe_bank_policy_parse("lfu");
    GGML_ASSERT(lfu.type == policy::kind::lfu && lfu.half_life == 0);
    GGML_ASSERT(llama_moe_bank_policy_parse("lfu2").half_life == 2);
    GGML_ASSERT(llama_moe_bank_policy_parse("lfu4").half_life == 4);
    GGML_ASSERT(llama_moe_bank_policy_parse("lfu128").half_life == 128);
    GGML_ASSERT(llama_moe_bank_policy_parse("lfu0").type == policy::kind::lfu);
    for (const char * text : { "", "LFU", "lfu2x", "lfu-1", "lru2", " lfu", "lfu 2", "0", "lfu4294967296" }) {
        rejects([&] { llama_moe_bank_policy_parse(text); });
    }
}

// The setting of LLAMA_MOE_BANK_EVICT reaches the bank: a bad spelling is refused at
// construction, a known one is accepted.
static void check_evict_setting(const fs::path & directory) {
    llama_moe_experts manifest(directory.u8string().c_str());
#ifndef _WIN32
    for (const char * text : { "", "lrux", "lfu-1", "LFU", "lfu 2" }) {
        setenv("LLAMA_MOE_BANK_EVICT", text, 1);
        rejects([&] { llama_moe_tiled_bank bank(manifest, test_device(), 2); });
    }
    setenv("LLAMA_MOE_BANK_EVICT", "lfu0", 1);
    {
        llama_moe_tiled_bank bank(manifest, test_device(), 2);
        GGML_ASSERT(bank.memory_size() == 3 * 4096 * 2);
    }
    unsetenv("LLAMA_MOE_BANK_EVICT");
#else
    (void) directory;
    (void) manifest;
#endif
}

// The victim of a miss. Per policy: A is used four times, B once, B is touched last, then
// C misses on a full bank. lru drops the least recently used pair A, lfu keeps A and drops
// the least used pair B.
static void check_evict_choice(const fs::path & directory) {
    llama_moe_experts manifest(directory.u8string().c_str());
    ggml_context_ptr ctx(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}));
    auto * gate = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q3_K, 256, 32, 4);
    ggml_set_name(gate, "blk.0.ffn_gate_exps.weight");

    auto run = [&](const char * policy) {
#ifndef _WIN32
        setenv("LLAMA_MOE_BANK_EVICT", policy, 1);
#else
        (void) policy;
#endif
        llama_moe_tiled_bank bank(manifest, test_device(), 2);
        auto * bytes = static_cast<uint8_t *>(bank.get_experts(gate)->data);
        auto step = [&](int32_t expert) {
            std::array<int32_t, 1> out;
            bank.begin_step();
            bank.prepare(0, &expert, out.data(), 1);
        };
        step(0); // A
        step(1); // B
        step(0);
        step(0);
        step(0);
        step(0);
        step(1); // B is the more recent one
        step(2); // C misses, A and B are both evictable
        std::vector<uint8_t> markers(2);
        for (int32_t slot = 0; slot < 2; ++slot) {
            markers[slot] = bytes[slot * 4096];
        }
        return markers;
    };
    // the slots were filled in order, so slot 0 held A and slot 1 held B
    GGML_ASSERT((run("lru") == std::vector<uint8_t>({10, 5})));
    GGML_ASSERT((run("lfu") == std::vector<uint8_t>({0, 10})));
#ifndef _WIN32
    unsetenv("LLAMA_MOE_BANK_EVICT");
#endif
}

// INV-A and the protection of one call: a slot this call already holds is never handed to
// another expert of the call, and no pair of the bank ever sits in two slots.
static void check_evict_invariants(const fs::path & directory) {
    llama_moe_experts manifest(directory.u8string().c_str());
    ggml_context_ptr ctx(ggml_init({3 * ggml_tensor_overhead(), nullptr, true}));
    auto * gate = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q3_K, 256, 32, 4);
    auto * up   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q3_K, 256, 32, 4);
    ggml_set_name(gate, "blk.0.ffn_gate_exps.weight");
    ggml_set_name(up,   "blk.0.ffn_up_exps.weight");

    // the hit of a call keeps its slot, the miss of the same call takes the other one
    llama_moe_tiled_bank two(manifest, test_device(), 2);
    auto * two_gate = static_cast<uint8_t *>(two.get_experts(gate)->data);
    std::array<int32_t, 2> demand{0, 1};
    std::array<int32_t, 2> out;
    two.begin_step();
    two.prepare(0, demand.data(), out.data(), 2);
    const int32_t slot0 = out[0];
    GGML_ASSERT(slot0 != out[1]);
    const std::array<int32_t, 2> next{0, 2};
    two.begin_step();
    two.prepare(0, next.data(), out.data(), next.size());
    GGML_ASSERT(out[0] == slot0 && out[1] != slot0);
    GGML_ASSERT(two_gate[out[0] * 4096] == 0 && two_gate[out[1] * 4096] == 10);

    // the up family marks a pair by expert * 5 + 1, so a slot that holds nothing reads 0
    llama_moe_tiled_bank churn(manifest, test_device(), 3);
    auto * churn_up = static_cast<uint8_t *>(churn.get_experts(up)->data);
    for (const auto & ids : std::vector<std::vector<int32_t>>{ { 0, 1, 2 }, { 1, 2, 3 }, { 0, 3 }, { 0, 1, 3 } }) {
        std::vector<int32_t> slots(ids.size());
        churn.begin_step();
        churn.prepare(0, ids.data(), slots.data(), ids.size());
        for (size_t index = 0; index < ids.size(); ++index) {
            GGML_ASSERT(churn_up[slots[index] * 4096] == ids[index] * 5 + 1);
            for (size_t other = index + 1; other < ids.size(); ++other) {
                GGML_ASSERT(slots[index] != slots[other]);
            }
        }
        for (int32_t first = 0; first < 3; ++first) {
            for (int32_t second = first + 1; second < 3; ++second) {
                const uint8_t marker = churn_up[first * 4096];
                GGML_ASSERT(marker == 0 || marker != churn_up[second * 4096]);
            }
        }
    }
}

// The direct path reads the shard records into their slots, so the bank bytes come out
// identical to the staged path while no upload call runs and the counters agree.
static void check_direct_reads(const fs::path & directory) {
    llama_moe_experts manifest(directory.u8string().c_str());
    ggml_context_ptr ctx(ggml_init({3 * ggml_tensor_overhead(), nullptr, true}));
    auto * gate = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q3_K, 256, 32, 4);
    auto * up   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q3_K, 256, 32, 4);
    ggml_set_name(gate, "blk.0.ffn_gate_exps.weight");
    ggml_set_name(up,   "blk.0.ffn_up_exps.weight");
#ifndef _WIN32
    setenv("LLAMA_MOE_IO_CRC", "0", 1);
#endif
    llama_moe_tiled_bank bank(manifest, test_device(), 3);
    auto * gate_bank = bank.get_experts(gate);
    auto * up_bank   = bank.get_experts(up);
    GGML_ASSERT(gate_bank && up_bank && gate_bank != up_bank);
    auto * gate_bytes = static_cast<uint8_t *>(gate_bank->data);
    auto * up_bytes   = static_cast<uint8_t *>(up_bank->data);

    const size_t before = uploads;
    const std::array<int32_t, 2> demand{3, 1};
    std::array<int32_t, 2> out;
    bank.begin_step();
    bank.prepare(0, demand.data(), out.data(), demand.size());
    // the bytes landed in the slots without a staged copy or an upload call
    GGML_ASSERT(uploads == before);
    for (size_t index = 0; index < demand.size(); ++index) {
        GGML_ASSERT(gate_bytes[out[index] * slot_size(gate_bank)] == demand[index] * 5);
        GGML_ASSERT(up_bytes[out[index] * slot_size(up_bank)] == demand[index] * 5 + 1);
    }
    GGML_ASSERT(bank.stats().misses == 2 && bank.stats().bytes_read == 2 * 3 * 4096);

    // a step that asks for the same pairs finds them resident and reads nothing
    bank.begin_step();
    bank.prepare(0, demand.data(), out.data(), demand.size());
    GGML_ASSERT(uploads == before && bank.stats().hits == 2 && bank.stats().bytes_read == 2 * 3 * 4096);

    // the same expert ids of another layer are other bytes and must be read again
    bank.prepare(1, demand.data(), out.data(), demand.size());
    GGML_ASSERT(uploads == before && bank.stats().bytes_read == 4 * 3 * 4096);
    for (size_t index = 0; index < demand.size(); ++index) {
        GGML_ASSERT(gate_bytes[out[index] * slot_size(gate_bank)] == 40 + demand[index] * 5);
        GGML_ASSERT(up_bytes[out[index] * slot_size(up_bank)] == 40 + demand[index] * 5 + 1);
    }
#ifndef _WIN32
    unsetenv("LLAMA_MOE_IO_CRC");
#endif
}

// A multi-row demand repeats experts across rows. Every position must still answer the
// slot of its own expert, and two positions of the same expert must answer the same slot.
// A single-row demand cannot see a mistake here, because there position i is expert i.
static void check_multi_row(const fs::path & directory) {
    llama_moe_experts manifest(directory.u8string().c_str());
    ggml_context_ptr ctx(ggml_init({3 * ggml_tensor_overhead(), nullptr, true}));
    auto * gate = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q3_K, 256, 32, 4);
    ggml_set_name(gate, "blk.0.ffn_gate_exps.weight");
#ifndef _WIN32
    setenv("LLAMA_MOE_IO_CRC", "1", 1); // the staged path keeps the upload counters meaningful
#endif
    llama_moe_tiled_bank bank(manifest, test_device(), 4);
    auto * bank_gate = bank.get_experts(gate);
    GGML_ASSERT(bank_gate && bank_gate->ne[2] == 4);
    auto * bytes = static_cast<uint8_t *>(bank_gate->data);

    // seed the bank so that expert -> slot is not the identity: experts 2 and 3 first
    {
        const std::array<int32_t, 2> seed{2, 3};
        std::array<int32_t, 2> out;
        bank.begin_step();
        bank.prepare(0, seed.data(), out.data(), seed.size());
        GGML_ASSERT((out == std::array<int32_t, 2>({0, 1})));
    }

    // two identical rows of four experts, so every expert repeats once
    const std::array<int32_t, 8> input{0, 1, 2, 3, 0, 1, 2, 3};
    std::array<int32_t, 8> output;
    bank.begin_step();
    bank.prepare(0, input.data(), output.data(), input.size());
    for (size_t index = 0; index < 4; ++index) {
        GGML_ASSERT(output[index] >= 0 && output[index] < 4);
        // the same expert in the second row must answer the same slot
        GGML_ASSERT(output[index] == output[index + 4]);
        for (size_t other = index + 1; other < 4; ++other) {
            GGML_ASSERT(output[index] != output[other]);
        }
        // the slot really holds that expert's record: the fixture marks expert e with 5e+1
        GGML_ASSERT(bytes[output[index] * slot_size(bank_gate)] == input[index] * 5); // gate family marker
    }

    // four rows with a reversed one, so position order cannot be mistaken for slot order
    const std::array<int32_t, 16> rows{0, 1, 2, 3, 3, 2, 1, 0, 0, 1, 2, 3, 3, 2, 1, 0};
    std::array<int32_t, 16> row_out;
    bank.begin_step();
    bank.prepare(0, rows.data(), row_out.data(), rows.size());
    for (size_t index = 0; index < 4; ++index) {
        GGML_ASSERT(row_out[index] == row_out[8 + index]);
        GGML_ASSERT(row_out[index] == row_out[3 - index + 4]); // the reversed row
        GGML_ASSERT(row_out[index] >= 0 && row_out[index] < 4);
    }
#ifndef _WIN32
    unsetenv("LLAMA_MOE_IO_CRC");
#endif
}

int main() {
#ifndef _WIN32
    unsetenv("LLAMA_MOE_BANK_EVICT");
    // the staged path keeps the upload counters and the injected upload failure the
    // existing checks rely on, so they run with the checksum on
    setenv("LLAMA_MOE_IO_CRC", "1", 1);
#endif
    check_evict_policy();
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
    bank.begin_step();
    bank.prepare(0, input.data(), output.data(), input.size());
    GGML_ASSERT((output == std::array<int32_t, 4>({0, 1, 0, 1})));
    GGML_ASSERT(std::memcmp(physical->data, std::vector<uint8_t>(4096, 15).data(), 4096) == 0);
    GGML_ASSERT(static_cast<uint8_t *>(physical->data)[4096] == 5);
    // layer 1 selects the same expert ids, but its shard holds different bytes, so the
    // records must be read again and must not stay those of layer 0
    const size_t layer0_uploads = uploads;
    bank.prepare(1, input.data(), output.data(), input.size());
    GGML_ASSERT((output == std::array<int32_t, 4>({0, 1, 0, 1})));
    GGML_ASSERT(uploads == layer0_uploads + 6);
    GGML_ASSERT(static_cast<uint8_t *>(physical->data)[0] == 40 + 15);
    GGML_ASSERT(static_cast<uint8_t *>(physical->data)[4096] == 40 + 5);

    const size_t previous_uploads = uploads;
    output.fill(-9);
    rejects([&] { bank.prepare(0, ids.data(), output.data(), ids.size()); });
    GGML_ASSERT(uploads == previous_uploads && output[0] == -9);
    rejects([&] { bank.prepare(0, &negative, output.data(), 1); });
    GGML_ASSERT(uploads == previous_uploads && output[0] == -9);
    rejects([&] { bank.prepare(9, input.data(), output.data(), input.size()); });
    rejects([&] { bank.prepare(0, output.data(), output.data(), output.size()); });
    // a fresh demand must fail cleanly, and a later demand of the same experts must retry the read
    const std::array<int32_t, 2> fresh{2, 0};
    std::array<int32_t, 2> fresh_out;
    fresh_out.fill(-9);
    bank.begin_step();
    fail_upload = uploads + 2;
    rejects([&] { bank.prepare(0, fresh.data(), fresh_out.data(), fresh.size()); });
    GGML_ASSERT(fresh_out[0] == -9);
    fail_upload = 0;
    // the failed experts are not resident, so the next prepare reads them again
    const size_t retry_uploads = uploads;
    const size_t retry_hits = bank.stats().hits;
    bank.begin_step();
    bank.prepare(0, fresh.data(), fresh_out.data(), fresh.size());
    GGML_ASSERT(uploads == retry_uploads + 6);
    // nothing was installed by the failed call, so both experts are read again
    GGML_ASSERT(bank.stats().hits == retry_hits);

    bank.begin_step();
    bank.prepare(0, input.data(), output.data(), input.size());
    for (size_t index = 0; index < input.size(); ++index) {
        GGML_ASSERT(static_cast<uint8_t *>(physical->data)[output[index] * 4096] == input[index] * 5);
    }
    // a truncated shard is caught by a read, a hit never touches the file
    fs::resize_file(data.directory / "0.bin", 1);
    const std::array<int32_t, 2> truncated{3, 1};
    bank.begin_step();
    bank.prepare(0, truncated.data(), fresh_out.data(), truncated.size());
    GGML_ASSERT(static_cast<uint8_t *>(physical->data)[fresh_out[0] * 4096] == 15);
    GGML_ASSERT(static_cast<uint8_t *>(physical->data)[fresh_out[1] * 4096] == 5);
    output.fill(-9);
    rejects([&] { bank.prepare(0, fresh.data(), output.data(), fresh.size()); });
    GGML_ASSERT(output[0] == -9);
    GGML_ASSERT((input == std::array<int32_t, 4>({3, 1, 3, 1})));

    // the victim choice and its invariants, on their own fixtures
    fixture evict_data;
    check_evict_setting(evict_data.directory);
    check_evict_choice(evict_data.directory);
    check_evict_invariants(evict_data.directory);

    // the resident map must behave the same for both read paths
    fixture residency_data;
    check_residency(residency_data.directory, false);
    check_residency(residency_data.directory, true);

    // and the direct path must land the same bytes
    fixture direct_data;
    check_direct_reads(direct_data.directory);

    // a multi-row demand must map every position, not only the unique experts
    fixture multi_row_data;
    check_multi_row(multi_row_data.directory);
}
