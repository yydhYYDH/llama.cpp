#include "llama-moe-experts.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <random>
#include <stdexcept>

namespace fs = std::filesystem;
using json = nlohmann::json;

static constexpr const char * tensor_name = "blk.0.ffn_gate_exps.weight";

struct fixture {
    fs::path dir = fs::temp_directory_path() / ("llama-moe-experts-" + std::to_string(std::random_device{}()));
    const size_t expert_bytes = ggml_type_size(GGML_TYPE_Q2_K);
    json manifest = {
        {"schema_version", 1}, {"experts_kind", "omni_moe_gguf"}, {"layout", "layer_major_expert"},
        {"model", {{"arch", "qwen35moe"}, {"expert_count", 3}, {"expert_used_count", 2}}},
        {"entries", json::array({
            {{"layer", 0}, {"tensor_family", "ffn_gate_exps"}, {"tensor_name", tensor_name},
             {"quant_type", "Q2_K"}, {"shape", {256, 1, 3}}, {"repacked_file", "layer_000.bin"},
             {"repacked_offset", 0}, {"expert_stride", expert_bytes},
             {"exact_byte_length", 3 * expert_bytes}, {"bytes_per_expert", expert_bytes}},
        })},
    };

    fixture() {
        GGML_ASSERT(fs::create_directory(dir));
        set_shard_size(3 * expert_bytes);
    }

    ~fixture() {
        std::error_code error;
        fs::remove_all(dir, error);
    }

    void set_shard_size(size_t bytes) const {
        std::ofstream(dir / "layer_000.bin", std::ios::binary).close();
        fs::resize_file(dir / "layer_000.bin", bytes);
    }

    llama_moe_experts load() const {
        const auto path = dir / "manifest.json";
        {
            std::ofstream file(path);
            file << manifest;
            GGML_ASSERT(file.good());
        }
        return llama_moe_experts(path.u8string().c_str());
    }

    void reject() const {
        try {
            load();
        } catch (const std::exception &) {
            return;
        }
        GGML_ABORT("invalid MoE expert manifest was accepted");
    }
};

static void test_raw() {
    fixture test;
    test.manifest["sidecar_kind"] = "flashmoe_gguf";
    test.manifest.erase("experts_kind");
    const auto pack = test.load();
    GGML_ASSERT(pack.layout() == llama_moe_experts_layout::raw);
    GGML_ASSERT(pack.model_arch() == "qwen35moe" && pack.expert_count() == 3 && pack.expert_used_count() == 2);
    GGML_ASSERT(pack.layer_count() == 1 && !pack.packed_index_complete());
    GGML_ASSERT(!pack.expert_order(0) && !pack.find("blk.1.ffn_gate_exps.weight"));
    const auto * entry = pack.find(tensor_name);
    GGML_ASSERT(entry && entry->path == fs::canonical(test.dir) / "layer_000.bin");
    GGML_ASSERT(entry->shape[0] == 256 && entry->shape[1] == 1 && entry->shape[2] == 3);
    GGML_ASSERT(entry->type == GGML_TYPE_Q2_K && entry->bytes_per_expert == test.expert_bytes);
    test.set_shard_size(3 * test.expert_bytes - 1);
    test.reject();
}

static void test_tiled_raw_metadata_and_crc_index() {
    fixture test;
    test.manifest["backend_layout"] = "hexagon-tiled-v1";
    // Physical size differs from the raw geometry retained in the tiled manifest.
    test.set_shard_size(48);
    auto pack = test.load();
    GGML_ASSERT(pack.layout() == llama_moe_experts_layout::hexagon_tiled && !pack.packed_index_complete());
    GGML_ASSERT(pack.find(tensor_name)->expert_stride == test.expert_bytes);

    auto & index = test.manifest["hexagon_conversion"]["expert_checksums"];
    index["layer_000.bin"] = {{"stride", 16}, {"crc32", {1, 0, UINT32_MAX}}, {"materialized_experts", {0, 2}}};
    pack = test.load();
    const auto & packed = pack.find(tensor_name)->packed;
    GGML_ASSERT(pack.packed_index_complete() && packed->stride == 16 && packed->checksums[2] == UINT32_MAX);
    GGML_ASSERT(packed->materialized[0] && !packed->materialized[1] && packed->materialized[2]);
    test.set_shard_size(47);
    test.reject();
}

static void test_expert_order() {
    fixture test;
    auto & order = test.manifest["expert_order"];
    order = {{"format", "dpsk-pack-order-v1"}, {"direction", "position_to_logical"}, {"orders", {{"0", {2, 0, 1}}}}};
    const auto pack = test.load();
    GGML_ASSERT(*pack.expert_order(0) == std::vector<int32_t>({1, 2, 0}));
    order["orders"]["0"] = {0, 0, 2};
    test.reject();
    order["orders"] = {{"1", {2, 0, 1}}};
    test.reject();
}

static void test_invalid_geometry() {
    fixture test;
    auto & entry = test.manifest["entries"][0];
    const auto valid = entry;
    const std::vector<std::pair<std::string, json>> invalid_fields = {
        {"repacked_offset", -1}, {"expert_stride", SIZE_MAX}, {"shape", {255, 1, 3}},
        {"expert_count", 1.5}, {"exact_byte_length", 2 * test.expert_bytes}, {"quant_type", "unknown"},
        {"shape", {((uint64_t) INT64_MAX - 255), INT64_MAX, 3}},
    };
    for (const auto & [field, invalid] : invalid_fields) {
        entry = valid;
        entry[field] = invalid;
        test.reject();
    }
    entry = valid;
    test.manifest["entries"].push_back(valid);
    test.reject();
    test.manifest["entries"][1]["tensor_family"] = "ffn_up_exps";
    test.manifest["entries"][1]["tensor_name"] = "blk.0.ffn_up_exps.weight";
    test.reject();
}

static void test_duplicate_json_key() {
    fixture test;
    const auto path = test.dir / "manifest.json";
    {
        std::ofstream file(path);
        file << "{\"schema_version\":1," << test.manifest.dump().substr(1);
        GGML_ASSERT(file.good());
    }
    try {
        llama_moe_experts manifest(path.u8string().c_str());
    } catch (const std::runtime_error & error) {
        GGML_ASSERT(std::string(error.what()).find("duplicate key") != std::string::npos);
        return;
    }
    GGML_ABORT("duplicate manifest key was accepted");
}

static void test_shard_paths() {
    fixture test;
    auto & file = test.manifest["entries"][0]["repacked_file"];
    file = "../layer_000.bin";
    test.reject();
    file = (test.dir / "layer_000.bin").u8string();
    test.reject();
    file = "missing.bin";
    test.reject();

    fixture other;
    std::error_code error;
    fs::create_symlink(other.dir / "layer_000.bin", test.dir / "link.bin", error);
    if (!error) {
        file = "link.bin";
        test.reject();
    }
}

int main() {
    test_raw();
    test_tiled_raw_metadata_and_crc_index();
    test_expert_order();
    test_invalid_geometry();
    test_duplicate_json_key();
    test_shard_paths();
}
