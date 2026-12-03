// Measures what residency in the external MoE bank avoids: expert reads and time over many decode steps.
// The pack is synthetic and the device is fake, so this needs no phone and no model. It is not a ctest test.

#include "../src/llama-moe-experts.h"
#include "../src/llama-moe-tiled-bank.h"

#include "ggml.h"
#include "ggml-backend-impl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace fs = std::filesystem;
using json = nlohmann::json;

// the shape a resident bank can pay off on: 28 * 8 = 224 pairs per step, and 224 <= 256
static constexpr int32_t layers  = 28;
static constexpr int32_t experts = 256;
static constexpr int32_t top_k   = 8;
static constexpr size_t  warmup  = 20;

static constexpr int64_t tensor_shape[2] = { 256, 32 }; // Q3_K expert of a 256 wide MoE layer
static constexpr size_t  record_stride   = 3520;        // Q3_K expert of that shape, 110 bytes per 256 row
static constexpr size_t  record_families = 3;           // gate, up, down
static constexpr size_t  bytes_per_record = record_stride * record_families;
static constexpr size_t  shard_bytes      = bytes_per_record * experts;

static size_t uploads = 0;

static size_t pack_size(void *, const void *, int type, int64_t ne0, int64_t ne1) {
    return type == GGML_TYPE_Q3_K && ne0 == tensor_shape[0] && ne1 == tensor_shape[1] ? record_stride : 0;
}

static size_t slot_size(const ggml_tensor * tensor) {
    return pack_size(nullptr, nullptr, tensor->type, tensor->ne[0], tensor->ne[1]);
}

static bool upload(ggml_tensor * tensor, int64_t slot, const void * data, size_t size) {
    ++uploads;
    GGML_ASSERT(slot >= 0 && slot < tensor->ne[2] && size == slot_size(tensor));
    std::memcpy(static_cast<uint8_t *>(tensor->data) + slot * size, data, size);
    return true;
}

static ggml_backend_buffer_type * expert_buft(ggml_backend_dev_t) {
    static ggml_backend_buffer_type buft = [] {
        ggml_backend_buffer_type result = {};
        result.iface.get_name = [](ggml_backend_buffer_type_t) { return "BENCH-EXPERT"; };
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
            return ggml_backend_buffer_init(type, iface, bytes, size);
        };
        return result;
    }();
    return &buft;
}

static ggml_backend_device * bench_device() {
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

static fs::path make_pack(const fs::path & dir) {
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::array<const char *, record_families> families{"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
    std::vector<uint8_t> bytes(shard_bytes);
    json entries = json::array();
    for (int32_t layer = 0; layer < layers; ++layer) {
        // every shard holds its own bytes, so a read of one layer cannot serve another
        for (size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = (uint8_t) ((i * 31 + (size_t) layer * 7) ^ (i >> 8));
        }
        const std::string filename = "layer" + std::to_string(layer) + ".bin";
        std::ofstream(dir / filename, std::ios::binary).write(reinterpret_cast<const char *>(bytes.data()),
                (std::streamsize) bytes.size());
        for (size_t family = 0; family < families.size(); ++family) {
            entries.push_back({
                { "layer", layer }, { "tensor_family", families[family] },
                { "tensor_name", "blk." + std::to_string(layer) + "." + families[family] + ".weight" },
                { "quant_type", "Q3_K" },
                { "shape", { tensor_shape[0], tensor_shape[1], (int64_t) experts } },
                { "repacked_file", filename }, { "repacked_offset", family * record_stride },
                { "bytes_per_expert", record_stride }, { "expert_stride", bytes_per_record },
                { "exact_byte_length", (size_t) experts * record_stride },
            });
        }
    }
    std::ofstream(dir / "manifest.json") << json({
        { "schema_version", 1 }, { "experts_kind", "omni_moe_gguf" }, { "layout", "layer_major_expert" },
        { "backend_layout", "hexagon-tiled-v1" },
        { "model", { { "arch", "qwen3moe" }, { "expert_count", experts }, { "expert_used_count", top_k } } },
        { "entries", entries },
    });
    return dir;
}

// one run of decode steps: top-8 per layer, and "repeats" of the 8 are the previous step's picks
static std::vector<std::vector<int32_t>> make_routing(size_t steps, int32_t repeats, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<std::vector<int32_t>> route(steps, std::vector<int32_t>((size_t) layers * top_k));
    std::array<uint8_t, experts> taken{};
    for (size_t step = 0; step < steps; ++step) {
        for (int32_t layer = 0; layer < layers; ++layer) {
            int32_t * ids = route[step].data() + layer * top_k;
            int32_t picked = 0;
            taken.fill(0);
            if (step > 0) {
                std::array<int32_t, top_k> last;
                std::copy_n(route[step - 1].data() + layer * top_k, top_k, last.begin());
                std::shuffle(last.begin(), last.end(), rng);
                for (int32_t i = 0; i < repeats; ++i) {
                    ids[picked++] = last[i];
                    taken[last[i]] = 1;
                }
            }
            while (picked < top_k) {
                const int32_t expert = (int32_t) (rng() % (uint32_t) experts);
                if (taken[expert]) {
                    continue;
                }
                taken[expert] = 1;
                ids[picked++] = expert;
            }
        }
    }
    return route;
}

// what the generated routing really does, the numbers the table claims must hold
struct routing_check {
    double repeat_pct = 0;
    size_t distinct_per_step = 0;
};

static routing_check check_routing(const std::vector<std::vector<int32_t>> & route) {
    routing_check result;
    std::vector<uint8_t> seen((size_t) layers * experts);
    size_t matches = 0;
    size_t calls = 0;
    for (size_t step = 0; step < route.size(); ++step) {
        std::fill(seen.begin(), seen.end(), 0);
        for (int32_t layer = 0; layer < layers; ++layer) {
            const int32_t * ids = route[step].data() + layer * top_k;
            for (int32_t k = 0; k < top_k; ++k) {
                const uint8_t & flag = seen[(size_t) layer * experts + ids[k]];
                if (!flag) {
                    ++result.distinct_per_step;
                }
                seen[(size_t) layer * experts + ids[k]] = 1;
                if (step == 0) {
                    continue;
                }
                const int32_t * previous = route[step - 1].data() + layer * top_k;
                for (int32_t p = 0; p < top_k; ++p) {
                    if (previous[p] == ids[k]) {
                        ++matches;
                    }
                }
            }
            if (step > 0) {
                ++calls;
            }
        }
    }
    result.distinct_per_step /= route.size();
    result.repeat_pct = calls ? 100.0 * (double) matches / (double) (calls * top_k) : 0.0;
    return result;
}

// the page cache is the only cache we can drop, the drive cache is out of reach
static void drop_pack(const fs::path & dir) {
    for (int32_t layer = 0; layer < layers; ++layer) {
        const std::string path = (dir / ("layer" + std::to_string(layer) + ".bin")).u8string();
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            continue;
        }
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
    }
}

struct run_result {
    int32_t slots   = 0;
    int32_t repeats = 0;
    size_t steps    = 0;
    // whole run, a fresh bank per run
    size_t hits = 0, misses = 0, bytes = 0, evictions = 0, unchanged = 0;
    // first warmup steps
    size_t warm_hits = 0, warm_misses = 0, warm_bytes = 0, warm_evictions = 0;
    double warm_us = 0, steady_us = 0, wall_ms = 0;
};

static run_result run_bank(const fs::path & dir, const llama_moe_experts & manifest, int32_t slots, int32_t repeats,
        const std::vector<std::vector<int32_t>> & route, bool cold) {
    run_result result;
    result.slots   = slots;
    result.repeats = repeats;
    result.steps   = route.size();

    const size_t uploads_before = uploads;
    llama_moe_tiled_bank bank(manifest, bench_device(), slots);
    std::vector<int32_t> out(top_k);
    int64_t warm_end = 0;
    size_t warm_total = 0;

    const int64_t start = ggml_time_us();
    for (size_t step = 0; step < route.size(); ++step) {
        if (cold) {
            drop_pack(dir);
        }
        bank.begin_step();
        for (int32_t layer = 0; layer < layers; ++layer) {
            bank.prepare(layer, route[step].data() + layer * top_k, out.data(), top_k);
        }
        if (step + 1 == warmup) {
            warm_end = ggml_time_us();
            const auto & stats = bank.stats();
            result.warm_hits      = stats.hits;
            result.warm_misses    = stats.misses;
            result.warm_bytes     = stats.bytes_read;
            result.warm_evictions = stats.evictions;
            warm_total = stats.hits + stats.misses;
            result.warm_us = (double) (warm_end - start) / (double) warmup;
        }
    }
    const int64_t end = ggml_time_us();

    const auto & stats = bank.stats();
    result.hits      = stats.hits;
    result.misses    = stats.misses;
    result.bytes     = stats.bytes_read;
    result.evictions = stats.evictions;
    result.unchanged = stats.unchanged;
    result.wall_ms   = (double) (end - start) / 1000.0;
    result.steady_us = (double) (end - warm_end) / (double) (route.size() - warmup);

    // every prepare call asks for top-k distinct pairs, and every miss uploads one record of each family
    GGML_ASSERT(result.hits + result.misses == route.size() * layers * top_k);
    GGML_ASSERT(warm_total == warmup * layers * top_k);
    GGML_ASSERT(uploads - uploads_before == record_families * result.misses);
    return result;
}

static double hit_rate(size_t hits, size_t misses) {
    const size_t total = hits + misses;
    return total ? 100.0 * (double) hits / (double) total : 0.0;
}

int main(int argc, char ** argv) {
    const fs::path directory = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "llama-moe-residency-bench";
    const size_t steps = argc > 2 ? (size_t) std::strtoull(argv[2], nullptr, 10) : 400;
    const bool cold = argc > 3 && std::strcmp(argv[3], "cold") == 0;
    const size_t runs = argc > 4 ? (size_t) std::strtoull(argv[4], nullptr, 10) : 3;
    if (steps <= warmup || runs == 0) {
        std::printf("steps must be larger than the %zu step warm-up and runs must be positive\n", warmup);
        return 1;
    }

    const auto manifest_dir = make_pack(directory);
    llama_moe_experts manifest(manifest_dir.u8string().c_str());

    std::printf("pack: %d layers, %d experts, top-%d, %zu bytes per record, %zu MiB on disk in %s\n", layers, experts,
            top_k, bytes_per_record, layers * shard_bytes / (1024 * 1024), directory.u8string().c_str());
    std::printf("run: %zu steps, first %zu steps are warm-up, %zu timed runs per row (best), device fake\n",
            steps, warmup, runs);
    std::printf("routing: each layer repeats part of its top-8 from the previous step; 100%% is a control\n");
    std::printf("cache: %s\n", cold ? "page cache dropped before each step" : "warm");
    std::printf("time: minimum of the timed runs, the host is shared\n\n");

    // one layer's demand, two intermediate sizes, one whole step, every expert
    const std::array<int32_t, 5> slot_sweep{{ top_k, 64, 128, layers * top_k, experts }};
    // of top-8 taken from the previous step; 8 is a control, static routing should never miss
    const std::array<int32_t, 4> repeat_sweep{{ 5, 6, 7, 8 }};

    std::vector<run_result> results;
    for (const int32_t repeats : repeat_sweep) {
        const auto route = make_routing(steps, repeats, 20261203u + 1000u * (uint32_t) repeats);
        for (const int32_t slots : slot_sweep) {
            // the routing is fixed, so every run reads the same records: the counters must agree
            run_result best = run_bank(manifest_dir, manifest, slots, repeats, route, cold);
            for (size_t run = 1; run < runs; ++run) {
                const run_result next = run_bank(manifest_dir, manifest, slots, repeats, route, cold);
                GGML_ASSERT(next.hits == best.hits && next.misses == best.misses &&
                        next.bytes == best.bytes && next.evictions == best.evictions &&
                        next.unchanged == best.unchanged);
                best.warm_us   = std::min(best.warm_us, next.warm_us);
                best.steady_us = std::min(best.steady_us, next.steady_us);
                best.wall_ms   = std::min(best.wall_ms, next.wall_ms);
            }
            results.push_back(best);
        }
    }

    std::printf("| nominal repeat%% | measured repeat%% | distinct pairs per step |\n");
    std::printf("|---|---|---|\n");
    for (const int32_t repeats : repeat_sweep) {
        const auto route = make_routing(steps, repeats, 20261203u + 1000u * (uint32_t) repeats);
        const auto check = check_routing(route);
        std::printf("| %.1f | %.1f | %zu |\n", 100.0 * (double) repeats / (double) top_k, check.repeat_pct,
                check.distinct_per_step);
    }
    std::printf("\n");

    std::printf("| slots | repeat%% | steps | hits | misses | hit%% | bytes_read | evictions | steady-state us/step |\n");
    std::printf("|---|---|---|---|---|---|---|---|---|\n");
    for (const auto & result : results) {
        std::printf("| %d | %.1f | %zu | %zu | %zu | %.1f | %zu | %zu | %.1f |\n", result.slots,
                100.0 * (double) result.repeats / (double) top_k, result.steps, result.hits, result.misses,
                hit_rate(result.hits, result.misses), result.bytes, result.evictions, result.steady_us);
    }
    std::printf("\n");

    std::printf("| slots | repeat%% | warm-up hits | warm-up misses | warm-up hit%% | warm-up bytes_read | warm-up us/step |\n");
    std::printf("|---|---|---|---|---|---|---|\n");
    for (const auto & result : results) {
        std::printf("| %d | %.1f | %zu | %zu | %.1f | %zu | %.1f |\n", result.slots,
                100.0 * (double) result.repeats / (double) top_k, result.warm_hits, result.warm_misses,
                hit_rate(result.warm_hits, result.warm_misses), result.warm_bytes, result.warm_us);
    }
    std::printf("\n");

    std::printf("| slots | repeat%% | steady hits/step | steady misses/step | steady hit%% | steady bytes_read/step | steady evictions/step | steady us/step | whole run ms |\n");
    std::printf("|---|---|---|---|---|---|---|---|---|\n");
    const double steady_steps = (double) (steps - warmup);
    for (const auto & result : results) {
        const size_t hits   = result.hits - result.warm_hits;
        const size_t misses = result.misses - result.warm_misses;
        std::printf("| %d | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |\n", result.slots,
                100.0 * (double) result.repeats / (double) top_k, (double) hits / steady_steps,
                (double) misses / steady_steps, hit_rate(hits, misses),
                (double) (result.bytes - result.warm_bytes) / steady_steps,
                (double) (result.evictions - result.warm_evictions) / steady_steps, result.steady_us, result.wall_ms);
    }
    std::printf("\n");

    std::printf("| slots | repeat%% | prepare calls with no read | prepare calls |\n");
    std::printf("|---|---|---|---|\n");
    for (const auto & result : results) {
        std::printf("| %d | %.1f | %zu | %zu |\n", result.slots, 100.0 * (double) result.repeats / (double) top_k,
                result.unchanged, result.steps * layers);
    }
    return 0;
}
