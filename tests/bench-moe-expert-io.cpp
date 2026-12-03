// Measures the external MoE expert reads of one layer: the old one read per expert, or the batched read.
// The pack is synthetic, so this needs no device and no model. It is not registered as a ctest test.

#include "../src/llama-moe-experts.h"
#include "../src/llama-moe-tiled-bank.h"

#include "ggml.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace fs = std::filesystem;
using json = nlohmann::json;

static constexpr int64_t tensor_shape[2] = { 256, 32 }; // Q3_K expert of a 256 wide MoE layer
static constexpr size_t  record_stride    = 3520;       // Q3_K expert of that shape, 110 bytes per 256 row
static constexpr size_t  record_families  = 3;          // gate, up, down
static constexpr size_t  bytes_per_record = record_stride * record_families;
static constexpr size_t  experts          = 128;
static constexpr size_t  shard_bytes      = bytes_per_record * experts;

static uint32_t crc32(const uint8_t * data, size_t size) {
    static constexpr auto tables = [] {
        std::array<std::array<uint32_t, 256>, 8> result = {};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) {
                c = (c >> 1) ^ (c & 1 ? 0xedb88320u : 0);
            }
            result[0][i] = c;
        }
        for (size_t k = 1; k < result.size(); ++k) {
            for (size_t i = 0; i < 256; ++i) {
                result[k][i] = (result[k - 1][i] >> 8) ^ result[0][result[k - 1][i] & 0xff];
            }
        }
        return result;
    }();

    uint32_t c = UINT32_MAX;
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        c = tables[7][data[i] ^ (c & 0xff)] ^ tables[6][data[i + 1] ^ ((c >> 8) & 0xff)] ^
            tables[5][data[i + 2] ^ ((c >> 16) & 0xff)] ^ tables[4][data[i + 3] ^ (c >> 24)] ^
            tables[3][data[i + 4]] ^ tables[2][data[i + 5]] ^ tables[1][data[i + 6]] ^ tables[0][data[i + 7]];
    }
    for (; i < size; ++i) {
        c = (c >> 8) ^ tables[0][(c ^ data[i]) & 0xff];
    }
    return ~c;
}


static size_t pack_size(void *, const void *, int type, int64_t ne0, int64_t ne1) {
    return type == GGML_TYPE_Q3_K && ne0 == tensor_shape[0] && ne1 == tensor_shape[1] ? record_stride : 0;
}

static fs::path make_pack(const fs::path & dir, size_t layers) {
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::array<const char *, record_families> families{"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
    std::vector<uint8_t> bytes(shard_bytes);
    json entries = json::array();
    json checksums = json::object();
    for (size_t layer = 0; layer < layers; ++layer) {
        // every record holds its own bytes, so the checksums are meaningful
        for (size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = (uint8_t) ((i * 31 + layer * 7) ^ (i >> 8));
        }
        const std::string filename = "layer" + std::to_string(layer) + ".bin";
        std::ofstream(dir / filename, std::ios::binary).write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
        json crc = json::array();
        for (size_t expert = 0; expert < experts; ++expert) {
            crc.push_back(crc32(bytes.data() + expert * bytes_per_record, bytes_per_record));
        }
        checksums[filename] = { { "stride", bytes_per_record }, { "crc32", crc } };
        for (size_t family = 0; family < families.size(); ++family) {
            entries.push_back({
                { "layer", layer }, { "tensor_family", families[family] },
                { "tensor_name", "blk." + std::to_string(layer) + "." + families[family] + ".weight" },
                { "quant_type", "Q3_K" }, { "shape", { tensor_shape[0], tensor_shape[1], (int64_t) experts } },
                { "repacked_file", filename }, { "repacked_offset", family * record_stride },
                { "bytes_per_expert", record_stride }, { "expert_stride", bytes_per_record },
                { "exact_byte_length", experts * record_stride },
            });
        }
    }
    std::ofstream(dir / "manifest.json") << json({
        { "schema_version", 1 }, { "experts_kind", "omni_moe_gguf" }, { "layout", "layer_major_expert" },
        { "backend_layout", "hexagon-tiled-v1" },
        { "model", { { "arch", "qwen3moe" }, { "expert_count", experts }, { "expert_used_count", 8 } } },
        { "entries", entries },
        { "hexagon_conversion", { { "expert_checksums", checksums } } },
    });
    return dir;
}

static std::string tensor_name(int32_t layer, const char * family) {
    return "blk." + std::to_string(layer) + "." + family + ".weight";
}

// a fixed seed per bank size, so every run measures the same demand
static uint32_t capacity_seed(int32_t capacity) {
    return (uint32_t) capacity * 7919u;
}

// the router output of one ubatch: tokens x top-k expert IDs
static std::vector<int32_t> route(size_t tokens, size_t top_k, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> ids;
    for (size_t token = 0; token < tokens; ++token) {
        std::vector<int32_t> pool(experts);
        for (size_t expert = 0; expert < experts; ++expert) {
            pool[expert] = (int32_t) expert;
        }
        std::shuffle(pool.begin(), pool.end(), rng);
        ids.insert(ids.end(), pool.begin(), pool.begin() + top_k);
    }
    return ids;
}

struct sample_stats {
    double mean = 0;
    double p50  = 0;
    double p99  = 0;
};

static sample_stats summarize(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    sample_stats result;
    for (const double value : samples) {
        result.mean += value;
    }
    result.mean /= (double) samples.size();
    result.p50 = samples[samples.size() / 2];
    result.p99 = samples[std::min(samples.size() - 1, (size_t) std::ceil(0.99 * (double) samples.size()))];
    return result;
}

// the page cache is the only cache we can drop, the drive cache is out of reach
static void drop_pack(const fs::path & dir, size_t layers) {
    for (size_t layer = 0; layer < layers; ++layer) {
        const std::string path = (dir / ("layer" + std::to_string(layer) + ".bin")).u8string();
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            continue;
        }
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
    }
}

// the checksum work the batched path does is not free, this row times it alone
static uint64_t crc_passes(std::vector<uint64_t> & checksums, const std::vector<std::vector<uint8_t>> & records) {
    uint64_t sink = 0;
    for (const auto & record : records) {
        sink ^= crc32(record.data(), record.size());
    }
    checksums.push_back(sink);
    return sink;
}

// one prepare() pass for "layer": the old path reads the full record once per expert, for every family
static void read_layer(llama_moe_tiled_experts & reader, int32_t layer, const std::vector<int32_t> & unique,
        size_t threads, bool batched, std::vector<uint8_t> & single, std::vector<std::vector<uint8_t>> & records) {
    for (const char * family : { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" }) {
        const std::string name = tensor_name(layer, family);
        if (batched) {
            reader.read_records(name, unique, threads, records);
        } else {
            for (const int32_t expert : unique) {
                reader.read_record(name, expert, single);
            }
        }
    }
}

int main(int argc, char ** argv) {
    const fs::path directory = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "llama-moe-expert-io-bench";
    const size_t iterations = argc > 2 ? (size_t) std::strtoull(argv[2], nullptr, 10) : 100;
    const size_t layers = 16;
    const size_t tokens = 64;   // the ubatch the reads must serve
    const bool cold = argc > 3 && std::strcmp(argv[3], "cold") == 0;

    std::printf("pack: %zu layers, %zu experts, %zu bytes per expert record, %zu MiB on disk in %s\n", layers, experts,
            bytes_per_record, layers * shard_bytes / (1024 * 1024), directory.u8string().c_str());
    const auto manifest_dir = make_pack(directory, layers);
    llama_moe_experts manifest(manifest_dir.u8string().c_str());

    struct demand {
        std::string label;
        int32_t top_k;
        int32_t capacity;
    };
    const std::array<demand, 4> demands{{
        { "64 tokens, top-8, bank 8",   8,   8 },
        { "64 tokens, top-8, bank 32",  8,  32 },
        { "64 tokens, top-8, bank 64",  8,  64 },
        { "64 tokens, top-8, bank 128", 8, 128 },
    }};

    std::vector<uint8_t> single;
    std::vector<std::vector<uint8_t>> records;
    std::printf("cache: %s\n\n", cold ? "page cache dropped before each iteration" : "warm");
    std::printf("| demand | stream | path | mean us | p50 us | p99 us | records read | distinct experts |\n");
    std::printf("|---|---|---|---|---|---|---|---|\n");

    for (const auto & item : demands) {
        // the selection of the bank: distinct experts in route order, capped by the bank capacity
        llama_moe_tiled_selection selection;
        const auto ids = route(tokens, (size_t) item.top_k, 1234 + capacity_seed(item.capacity));
        try {
            selection.assign(ids.data(), ids.size(), (int32_t) experts, item.capacity);
        } catch (const std::exception &) {
            continue;
        }
        const auto & unique = selection.experts;

        struct variant {
            std::string label;
            size_t threads;
            bool batched;
        };
        const std::array<variant, 5> variants{{
            { "read_record per expert", 0, false },
            { "read_records serial",    0, true },
            { "read_records 1 thread",  1, true },
            { "read_records 2 threads", 2, true },
            { "read_records 4 threads", 4, true },
        }};
        static const std::array<const char *, 2> streams{{ "buffered", "direct I/O" }};

        for (size_t stream = 0; stream < streams.size(); ++stream) {
            llama_moe_tiled_experts reader(manifest, pack_size, stream == 1);
            for (const auto & variant : variants) {
                std::vector<double> samples;
                for (size_t it = 0; it < iterations; ++it) {
                    if (cold) {
                        drop_pack(manifest_dir, layers);
                    }
                    // layer-major, like the bank: one layer at a time
                    const int64_t start = ggml_time_us();
                    for (size_t layer = 0; layer < layers; ++layer) {
                        read_layer(reader, (int32_t) layer, unique, variant.threads, variant.batched, single, records);
                    }
                    samples.push_back((double) (ggml_time_us() - start));
                }
                const auto result = summarize(samples);
                const size_t per_layer = (variant.batched ? 1 : unique.size()) * record_families;
                std::printf("| %s | %s | %s | %.1f | %.1f | %.1f | %zu | %zu |\n", item.label.c_str(), streams[stream],
                        variant.label.c_str(), result.mean, result.p50, result.p99, per_layer * layers, unique.size());
            }

            // checksum of one pass, for the batched path only
            std::vector<double> samples;
            std::vector<uint64_t> sinks;
            for (size_t it = 0; it < iterations; ++it) {
                read_layer(reader, 0, unique, 0, true, single, records);
                const int64_t start = ggml_time_us();
                for (size_t layer = 0; layer < layers; ++layer) {
                    crc_passes(sinks, records);
                }
                samples.push_back((double) (ggml_time_us() - start));
            }
            const auto result = summarize(samples);
            std::printf("| %s | %s | crc32 of one pass | %.1f | %.1f | %.1f | %zu | %zu |\n", item.label.c_str(),
                    streams[stream], result.mean, result.p50, result.p99, record_families * layers, unique.size());
        }
    }
    return 0;
}
