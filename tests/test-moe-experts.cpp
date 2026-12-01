#include "llama-moe-experts.h"

#include <nlohmann/json.hpp>

#include <algorithm>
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

static constexpr const char * up_name = "blk.0.ffn_up_exps.weight";
static constexpr size_t q3_tiled = 8192;
static constexpr size_t q2_tiled = 5376;
static constexpr size_t tiled_stride = q3_tiled + q2_tiled;

static size_t query_tiled_size(void * dst, const void * src, int type, int64_t ne0, int64_t ne1) {
    GGML_ASSERT(!dst && !src);
    if (ne0 == 256 && ne1 == 33) {
        if (type == GGML_TYPE_Q3_K) {
            return q3_tiled;
        }
        if (type == GGML_TYPE_Q2_K) {
            return q2_tiled;
        }
    }
    return 0;
}

struct tiled_fixture : fixture {
    tiled_fixture() {
        manifest["backend_layout"] = "hexagon-tiled-v1";
        const size_t q3_raw = 33 * ggml_type_size(GGML_TYPE_Q3_K);
        const size_t q2_raw = 33 * expert_bytes;
        auto gate = manifest["entries"][0];
        auto up = gate;
        gate["quant_type"] = "Q3_K";
        gate["shape"] = {256, 33, 3};
        gate["bytes_per_expert"] = q3_raw;
        gate["exact_byte_length"] = 3 * q3_raw;
        gate["expert_stride"] = q3_raw + q2_raw;
        up["tensor_family"] = "ffn_up_exps";
        up["tensor_name"] = up_name;
        up["shape"] = {256, 33, 3};
        up["repacked_offset"] = q3_raw;
        up["bytes_per_expert"] = q2_raw;
        up["exact_byte_length"] = 3 * q2_raw;
        up["expert_stride"] = q3_raw + q2_raw;
        // File family order comes from raw offsets, independent of manifest array order.
        manifest["entries"] = json::array({up, gate});

        std::ofstream shard(dir / "layer_000.bin", std::ios::binary);
        for (uint8_t position = 0; position < 3; ++position) {
            const auto record = expected_record(position);
            shard.write(reinterpret_cast<const char *>(record.data()), record.size());
        }
        shard.close();
        GGML_ASSERT(shard.good());
    }

    static std::vector<uint8_t> expected_record(uint8_t position) {
        std::vector<uint8_t> record(tiled_stride, 0x20 + position);
        std::fill_n(record.begin(), q3_tiled, 0x10 + position);
        return record;
    }
};

static void expect_read_rejection(llama_moe_tiled_experts & reader, int32_t expert, const char * reason) {
    std::vector<uint8_t> out = {0xff, 0x42};
    const auto unchanged = out;
    try {
        reader.read_record(tensor_name, expert, out);
    } catch (const std::exception & error) {
        GGML_ASSERT(std::string(error.what()).find(reason) != std::string::npos);
        GGML_ASSERT(out == unchanged);
        return;
    }
    GGML_ABORT("invalid tiled expert read succeeded");
}

static void test_tiled_reader_geometry() {
    tiled_fixture test;
    llama_moe_tiled_experts reader(test.load(), query_tiled_size);
    GGML_ASSERT(reader.tensor_span(tensor_name) == std::make_pair(size_t(0), q3_tiled));
    GGML_ASSERT(reader.tensor_span(up_name) == std::make_pair(q3_tiled, q2_tiled));

    std::vector<uint8_t> out;
    reader.read_record(up_name, 1, out);
    GGML_ASSERT(out == test.expected_record(1));
    expect_read_rejection(reader, -1, "outside shard bounds");
    expect_read_rejection(reader, 3, "outside shard bounds");

    // Truncating a shard after its first successful read must not publish cached bytes.
    fs::resize_file(test.dir / "layer_000.bin", 3 * tiled_stride - 1);
    expect_read_rejection(reader, 1, "size changed after opening");
    try {
        llama_moe_tiled_experts truncated(test.load(), query_tiled_size);
    } catch (const std::runtime_error & error) {
        GGML_ASSERT(std::string(error.what()).find("invalid Hexagon tiled expert shard size") != std::string::npos);
        return;
    }
    GGML_ABORT("invalid initial tiled expert shard size was accepted");
}

static void test_tiled_reader_checksum_order() {
    tiled_fixture test;
    test.manifest["expert_order"] = {{"orders", {{"0", {2, 0, 1}}}}};
    auto & index = test.manifest["hexagon_conversion"]["expert_checksums"]["layer_000.bin"];
    // CRC-32/IEEE of the complete tiled records in file position order.
    index = {{"stride", tiled_stride}, {"crc32", {0x4c87f23bu, 0x8823aa4du, 0x1ebe4496u}}, {"materialized_experts", {0, 1}}};

    {
        llama_moe_tiled_experts reader(test.load(), query_tiled_size);
        std::vector<uint8_t> out;
        reader.read_record(tensor_name, 0, out);
        GGML_ASSERT(out == test.expected_record(1));
        reader.read_record(up_name, 2, out);
        GGML_ASSERT(out == test.expected_record(0));
        expect_read_rejection(reader, 1, "not materialized");
    }

    index["crc32"][1] = 0;
    llama_moe_tiled_experts corrupt(test.load(), query_tiled_size);
    expect_read_rejection(corrupt, 0, "CRC mismatch");
}

static void test_tiled_reader_index_stride() {
    tiled_fixture test;
    // The manifest is internally consistent with the file but not with the backend's tiled geometry.
    test.set_shard_size(3 * (tiled_stride + 32));
    test.manifest["hexagon_conversion"]["expert_checksums"]["layer_000.bin"] = {
        {"stride", tiled_stride + 32}, {"crc32", {0, 0, 0}},
    };
    try {
        llama_moe_tiled_experts wrong_stride(test.load(), query_tiled_size);
    } catch (const std::runtime_error & error) {
        GGML_ASSERT(std::string(error.what()).find("stride disagrees with checksum index") != std::string::npos);
        return;
    }
    GGML_ABORT("inconsistent Hexagon tiled checksum index stride was accepted");
}

int main() {
    test_raw();
    test_tiled_raw_metadata_and_crc_index();
    test_expert_order();
    test_invalid_geometry();
    test_duplicate_json_key();
    test_shard_paths();
    test_tiled_reader_geometry();
    test_tiled_reader_checksum_order();
    test_tiled_reader_index_stride();
}
