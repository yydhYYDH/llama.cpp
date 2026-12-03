#include "../src/llama-moe-experts.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

static constexpr int width = 256;
static constexpr int experts = 2;
static constexpr size_t record_stride = 3520; // Q3_K expert of shape 256 x 32

static uint32_t crc32(const uint8_t * data, size_t size) {
    uint32_t crc = UINT32_MAX;
    for (size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            crc = crc & 1 ? (crc >> 1) ^ 0xedb88320u : crc >> 1;
        }
    }
    return ~crc;
}

struct tiled_fixture {
    fs::path dir = fs::temp_directory_path() / ("llama-moe-tiled-" + std::to_string(std::random_device{}()));
    std::string pack;
    std::string shard_path;
    std::array<uint32_t, experts> checksums = {};

    tiled_fixture() {
        GGML_ASSERT(fs::create_directory(dir));
        pack = dir.u8string();
        shard_path = (dir / "blk.0.bin").u8string();
        std::vector<uint8_t> bytes(record_stride * experts);
        for (size_t expert = 0; expert < (size_t) experts; ++expert) {
            for (size_t byte = 0; byte < record_stride; ++byte) {
                bytes[expert * record_stride + byte] = (uint8_t) (expert * 37 + byte);
            }
            checksums[expert] = crc32(bytes.data() + expert * record_stride, record_stride);
        }
        std::ofstream(shard_path, std::ios::binary).write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
        std::ofstream(dir / "manifest.json") << json({
            {"schema_version", 1}, {"experts_kind", "omni_moe_gguf"}, {"layout", "layer_major_expert"},
            {"backend_layout", "hexagon-tiled-v1"},
            {"model", {{"arch", "qwen3moe"}, {"expert_count", experts}, {"expert_used_count", 1}}},
            {"entries", json::array({
                {{"layer", 0}, {"tensor_family", "ffn_gate_exps"}, {"tensor_name", "blk.0.ffn_gate_exps.weight"},
                 {"quant_type", "Q3_K"}, {"shape", {width, 32, experts}}, {"repacked_file", "blk.0.bin"},
                 {"repacked_offset", 0}, {"bytes_per_expert", record_stride},
                 {"expert_stride", record_stride}, {"exact_byte_length", experts * record_stride}},
            })},
            {"hexagon_conversion", {{"expert_checksums", {{"blk.0.bin", {
                {"stride", record_stride}, {"crc32", checksums},
            }}}}}},
        });
    }

    ~tiled_fixture() {
        std::error_code ignored;
        fs::remove_all(dir, ignored);
    }
};

static size_t pack_size(void *, const void *, int type, int64_t ne0, int64_t ne1) {
    return type == GGML_TYPE_Q3_K && ne0 == width && ne1 == 32 ? record_stride : 0;
}

static void rejects(const std::function<void()> & call) {
    try {
        call();
    } catch (const std::exception &) {
        return;
    }
    GGML_ABORT("invalid external MoE read was accepted");
}

int main() {
    tiled_fixture data;
    llama_moe_experts manifest(data.pack.c_str());
    llama_moe_tiled_experts reader(manifest, pack_size);
    const std::string name = "blk.0.ffn_gate_exps.weight";

    // the single record read is the reference
    std::vector<uint8_t> single;
    std::vector<std::vector<uint8_t>> reference;
    for (int32_t expert = 0; expert < experts; ++expert) {
        reader.read_record(name, expert, single);
        GGML_ASSERT(single.size() == record_stride);
        reference.push_back(single);
    }

    // a batch gives byte identical records for any thread count, repeated experts included
    const std::vector<std::vector<int32_t>> batches = {
        { 0 }, { 1, 0 }, { 0, 1, 1, 0, 1 }, { 1, 1, 1 },
    };
    std::vector<std::vector<uint8_t>> out;
    for (const auto & batch : batches) {
        for (const size_t threads : { 0, 1, 2, 4, 64 }) {
            reader.read_records(name, batch, threads, out);
            GGML_ASSERT(out.size() == batch.size());
            for (size_t k = 0; k < batch.size(); ++k) {
                GGML_ASSERT(out[k] == reference[batch[k]]);
            }
        }
    }

    out.assign(3, std::vector<uint8_t>(7, 0xff));
    reader.read_records(name, {}, 4, out);
    GGML_ASSERT(out.empty());

    // the same batch over a direct stream gives the same bytes
    {
        llama_moe_tiled_experts direct(manifest, pack_size, true);
        const std::vector<int32_t> batch = { 1, 0, 1 };
        for (const size_t threads : { 0, 2 }) {
            std::vector<std::vector<uint8_t>> got;
            direct.read_records(name, batch, threads, got);
            GGML_ASSERT(got.size() == batch.size());
            for (size_t k = 0; k < batch.size(); ++k) {
                GGML_ASSERT(got[k] == reference[batch[k]]);
            }
        }
    }

    out.clear();
    rejects([&] { reader.read_records(name, { 0, experts }, 4, out); });
    rejects([&] { reader.read_records(name, { -1 }, 0, out); });
    rejects([&] { reader.read_records("blk.0.ffn_up_exps.weight", { 0 }, 0, out); });

    // one bad record fails the whole batch, whatever records were already read
    std::vector<uint8_t> bytes(record_stride * experts);
    std::ifstream input(data.shard_path, std::ios::binary);
    GGML_ASSERT(input.read(reinterpret_cast<char *>(bytes.data()), bytes.size()));
    bytes[record_stride / 2] ^= 0x01;
    std::ofstream(data.shard_path, std::ios::binary).write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    GGML_ASSERT(reader.tensor_span(name).second == record_stride);
    for (const size_t threads : { 0, 2 }) {
        rejects([&] { reader.read_records(name, { 0 }, threads, out); });
    }
    // the good record still reads
    reader.read_record(name, 1, single);
    GGML_ASSERT(single == reference[1] && reference[0] != reference[1]);

    // a shard truncated after opening is refused before any record is read
    fs::resize_file(fs::u8path(data.shard_path), record_stride);
    rejects([&] { reader.read_records(name, { 1 }, 2, out); });
    rejects([&] { reader.read_record(name, 1, single); });
    GGML_ASSERT(single == reference[1]);
}
