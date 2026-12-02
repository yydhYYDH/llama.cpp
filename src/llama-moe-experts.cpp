#include "llama-moe-experts.h"
#include "llama-mmap.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cctype>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

uint64_t unsigned_field(const json & value, const char * field, uint64_t max) {
    if (!value.is_number_unsigned() || value.get<uint64_t>() > max) {
        throw std::runtime_error(std::string("invalid MoE experts field '") + field + "'");
    }
    return value.get<uint64_t>();
}

size_t multiply_size(uint64_t a, uint64_t b) {
    if (b != 0 && a > std::numeric_limits<size_t>::max() / b) {
        throw std::runtime_error("MoE expert size overflow");
    }
    return (size_t) (a * b);
}

size_t add_size(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b) {
        throw std::runtime_error("MoE expert offset overflow");
    }
    return a + b;
}

fs::path manifest_file(const fs::path & directory, const std::string & name) {
    if (name.empty() || name.find('\0') != std::string::npos || name.find_first_of("\\:") != std::string::npos) {
        throw std::runtime_error("invalid MoE experts file name");
    }
    const fs::path relative = fs::u8path(name);
    if (relative.has_root_path() || std::find(relative.begin(), relative.end(), fs::path("..")) != relative.end()) {
        throw std::runtime_error("invalid MoE experts file name: " + name);
    }
    const fs::path resolved = fs::canonical(directory / relative);
    const fs::path within = resolved.lexically_relative(directory);
    if (within.empty() || *within.begin() == ".." || !fs::is_regular_file(resolved)) {
        throw std::runtime_error("MoE experts file must be inside its pack directory: " + name);
    }
    return resolved;
}

json read_manifest(const fs::path & path) {
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("failed to open MoE experts manifest: " + path.string());
    }

    std::vector<std::unordered_set<std::string>> keys;
    return json::parse(stream, [&](int, json::parse_event_t event, json & value) {
        if (event == json::parse_event_t::object_start) {
            keys.emplace_back();
        } else if (event == json::parse_event_t::object_end) {
            keys.pop_back();
        } else if (event == json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second) {
            throw std::runtime_error("duplicate key in MoE experts manifest: " + value.get<std::string>());
        }
        return true;
    });
}

ggml_type parse_type(const std::string & name) {
    for (int value = 0; value < GGML_TYPE_COUNT; ++value) {
        const auto type = (ggml_type) value;
        const char * candidate = ggml_type_name(type);
        if (!candidate || ggml_blck_size(type) <= 0 || ggml_type_size(type) == 0) {
            continue;
        }
        const std::string_view type_name(candidate);
        if (std::equal(name.begin(), name.end(), type_name.begin(), type_name.end(), [](unsigned char a, unsigned char b) {
            return std::tolower(a) == std::tolower(b);
        })) {
            return type;
        }
    }
    throw std::runtime_error("unsupported MoE expert quant type: " + name);
}

bool routed_family(const std::string & family) {
    return family == "ffn_gate_exps" || family == "ffn_up_exps" ||
           family == "ffn_down_exps" || family == "ffn_gate_up_exps";
}

size_t parse_expert_bytes(const json & item, llama_moe_experts_entry & entry, int32_t n_expert) {
    const auto & shape = item.at("shape");
    if (!shape.is_array() || shape.size() != entry.shape.size()) {
        throw std::runtime_error("MoE expert shape must have three dimensions");
    }
    for (size_t i = 0; i < entry.shape.size(); ++i) {
        entry.shape[i] = (int64_t) unsigned_field(shape[i], "shape", INT64_MAX);
    }
    const int64_t block = ggml_blck_size(entry.type);
    if (entry.shape[0] == 0 || entry.shape[1] == 0 || entry.shape[2] != n_expert || entry.shape[0] % block != 0 ||
        (item.contains("block_size") && unsigned_field(item.at("block_size"), "block_size", INT64_MAX) != (uint64_t) block) ||
        (item.contains("expert_count") && unsigned_field(item.at("expert_count"), "expert_count", INT32_MAX) != (uint64_t) n_expert)) {
        throw std::runtime_error("invalid shape or block size for MoE tensor: " + entry.tensor_name);
    }
    const size_t row = multiply_size(entry.shape[0] / block, ggml_type_size(entry.type));
    const size_t bytes = multiply_size(row, entry.shape[1]);
    if (unsigned_field(item.at("bytes_per_expert"), "bytes_per_expert", SIZE_MAX) != bytes ||
        unsigned_field(item.at("exact_byte_length"), "exact_byte_length", SIZE_MAX) != multiply_size(bytes, n_expert)) {
        throw std::runtime_error("invalid MoE expert byte count for tensor: " + entry.tensor_name);
    }
    return bytes;
}

std::shared_ptr<const llama_moe_packed_shard> parse_packed_shard(const json & shard, int32_t n_expert) {
    const size_t stride = (size_t) unsigned_field(shard.at("stride"), "stride", SIZE_MAX);
    const auto & checksums = shard.at("crc32");
    if (stride == 0 || !checksums.is_array() || checksums.size() != (size_t) n_expert) {
        throw std::runtime_error("invalid MoE expert checksum index shape or stride");
    }
    multiply_size(stride, n_expert);

    auto packed = std::make_shared<llama_moe_packed_shard>();
    packed->stride = stride;
    packed->checksums.reserve(n_expert);
    for (const auto & value : checksums) {
        packed->checksums.push_back((uint32_t) unsigned_field(value, "crc32", UINT32_MAX));
    }
    if (shard.contains("materialized_experts")) {
        const auto & materialized = shard.at("materialized_experts");
        if (!materialized.is_array()) {
            throw std::runtime_error("invalid MoE materialized expert list");
        }
        packed->materialized.assign(n_expert, 0);
        for (const auto & value : materialized) {
            const size_t pos = (size_t) unsigned_field(value, "materialized_experts", n_expert - 1);
            if (packed->materialized[pos]) {
                throw std::runtime_error("duplicate materialized MoE expert");
            }
            packed->materialized[pos] = 1;
        }
    }
    return packed;
}

std::vector<int32_t> parse_order(const json & order, int32_t n_expert, bool inverse) {
    if (!order.is_array() || order.size() != (size_t) n_expert) {
        throw std::runtime_error("invalid MoE expert order length");
    }
    std::vector<int32_t> result(n_expert);
    std::vector<uint8_t> seen(n_expert, 0);
    for (int32_t i = 0; i < n_expert; ++i) {
        const int32_t id = (int32_t) unsigned_field(order[i], "expert_order", n_expert - 1);
        if (seen[id]) {
            throw std::runtime_error("duplicate expert in MoE expert order");
        }
        seen[id] = 1;
        if (inverse) {
            result[id] = i;
        } else {
            result[i] = id;
        }
    }
    return result;
}

void validate_shard(std::vector<const llama_moe_experts_entry *> & group, int32_t n_expert, bool tiled) {
    const auto & first = *group.front();
    std::sort(group.begin(), group.end(), [](const auto * a, const auto * b) { return a->offset < b->offset; });
    size_t end = 0;
    for (const auto * entry : group) {
        if (entry->offset < end || entry->expert_stride != first.expert_stride || entry->packed != first.packed ||
            (tiled && (entry->layer != first.layer || entry->offset != end))) {
            throw std::runtime_error("inconsistent MoE expert shard records: " + first.path.string());
        }
        end = add_size(entry->offset, entry->bytes_per_expert);
    }
    if (end > first.expert_stride || (tiled && end != first.expert_stride)) {
        throw std::runtime_error("invalid MoE expert shard stride: " + first.path.string());
    }
    const size_t raw_extent = add_size(multiply_size(n_expert - 1, first.expert_stride), end);
    const auto size = fs::file_size(first.path);
    // Without an explicit packed stride, the device layout is still needed to check tiled file sizes.
    if (size == 0 || (!tiled && size < raw_extent) ||
        (first.packed && size != multiply_size(first.packed->stride, n_expert))) {
        throw std::runtime_error("invalid MoE expert shard size: " + first.path.string());
    }
}

uint32_t crc32(const std::vector<uint8_t> & record) {
    static constexpr auto table = [] {
        std::array<uint32_t, 256> result = {};
        for (uint32_t i = 0; i < result.size(); ++i) {
            uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) {
                c = (c >> 1) ^ (c & 1 ? 0xedb88320u : 0);
            }
            result[i] = c;
        }
        return result;
    }();

    uint32_t c = UINT32_MAX;
    for (const uint8_t byte : record) {
        c = (c >> 8) ^ table[(c ^ byte) & 0xff];
    }
    return ~c;
}

} // namespace

llama_moe_experts::llama_moe_experts(const char * input_path) {
    if (!input_path || input_path[0] == '\0') {
        throw std::invalid_argument("MoE experts path is empty");
    }
    const fs::path input = fs::absolute(fs::u8path(input_path));
    const fs::path manifest_path = fs::is_directory(input) ? input / "manifest.json" : input;
    const fs::path directory = fs::canonical(manifest_path.parent_path());
    const auto manifest = read_manifest(manifest_file(directory, manifest_path.filename().u8string()));

    if (unsigned_field(manifest.at("schema_version"), "schema_version", UINT32_MAX) != 1) {
        throw std::runtime_error("unsupported MoE experts schema version");
    }
    const auto & kind = manifest.contains("experts_kind") ? manifest.at("experts_kind") : manifest.at("sidecar_kind");
    if (kind != "omni_moe_gguf" && kind != "flashmoe_gguf") {
        throw std::runtime_error("unsupported MoE experts kind");
    }
    const auto & raw_layout = manifest.at("layout");
    if (raw_layout != "layer_major_expert" && raw_layout != "expert_major") {
        throw std::runtime_error("unsupported MoE experts raw layout");
    }
    const bool tiled = manifest.contains("backend_layout");
    if (tiled) {
        if (manifest.at("backend_layout") != "hexagon-tiled-v1") {
            throw std::runtime_error("unsupported MoE experts backend layout");
        }
        pack_layout = llama_moe_experts_layout::hexagon_tiled;
    }

    const auto & model = manifest.at("model");
    arch = model.value("arch", std::string());
    n_expert = (int32_t) unsigned_field(model.at("expert_count"), "expert_count", INT32_MAX);
    n_expert_used = (int32_t) unsigned_field(model.at("expert_used_count"), "expert_used_count", n_expert);
    if (n_expert_used == 0) {
        throw std::runtime_error("MoE experts top-k must be positive");
    }

    std::unordered_map<std::string, std::shared_ptr<const llama_moe_packed_shard>> packed;
    const auto conversion = manifest.value("hexagon_conversion", json::object());
    if (!conversion.is_object()) {
        throw std::runtime_error("invalid Hexagon expert conversion metadata");
    }
    if (conversion.contains("expert_checksums")) {
        const auto & index = conversion.at("expert_checksums");
        if (!tiled || !index.is_object() || index.empty()) {
            throw std::runtime_error("invalid Hexagon expert checksum index");
        }
        for (const auto & [name, shard] : index.items()) {
            packed.emplace(name, parse_packed_shard(shard, n_expert));
        }
    }

    const auto & records = manifest.at("entries");
    if (!records.is_array()) {
        throw std::runtime_error("MoE expert entries must be an array");
    }
    std::unordered_set<int32_t> layers;
    std::unordered_set<std::string> indexed_files;
    std::map<fs::path, std::vector<const llama_moe_experts_entry *>> shards;
    for (const auto & item : records) {
        llama_moe_experts_entry entry;
        entry.tensor_family = item.at("tensor_family").get<std::string>();
        if (!routed_family(entry.tensor_family)) {
            continue;
        }
        entry.layer = (int32_t) unsigned_field(item.at("layer"), "layer", INT32_MAX);
        entry.tensor_name = item.at("tensor_name").get<std::string>();
        if (entry.tensor_name != "blk." + std::to_string(entry.layer) + "." + entry.tensor_family + ".weight") {
            throw std::runtime_error("invalid MoE expert tensor name: " + entry.tensor_name);
        }
        const auto name = item.at("repacked_file").get<std::string>();
        entry.path = manifest_file(directory, name);
        entry.type = parse_type(item.at("quant_type").get<std::string>());
        entry.offset = (size_t) unsigned_field(item.at("repacked_offset"), "repacked_offset", SIZE_MAX);
        entry.expert_stride = (size_t) unsigned_field(item.at("expert_stride"), "expert_stride", SIZE_MAX);
        entry.bytes_per_expert = parse_expert_bytes(item, entry, n_expert);
        entry.tensor_bytes = multiply_size(entry.bytes_per_expert, n_expert);
        if (!packed.empty()) {
            const auto shard = packed.find(name);
            if (shard == packed.end()) {
                throw std::runtime_error("missing Hexagon expert checksum index for shard: " + name);
            }
            entry.packed = shard->second;
            indexed_files.insert(name);
        }

        layers.insert(entry.layer);
        const auto [it, inserted] = entries.emplace(entry.tensor_name, std::move(entry));
        if (!inserted) {
            throw std::runtime_error("duplicate tensor in MoE experts manifest: " + it->first);
        }
        shards[it->second.path].push_back(&it->second);
    }
    if (entries.empty() || indexed_files.size() != packed.size()) {
        throw std::runtime_error("MoE experts manifest has no routed entries or includes unused checksums");
    }
    for (auto & shard : shards) {
        validate_shard(shard.second, n_expert, tiled);
    }
    n_layer = layers.size();

    if (manifest.contains("expert_order")) {
        const auto & doc = manifest.at("expert_order");
        if (doc.value("format", std::string("dpsk-pack-order-v1")) != "dpsk-pack-order-v1") {
            throw std::runtime_error("unsupported MoE expert order format");
        }
        const auto direction = doc.value("direction", std::string("position_to_logical"));
        const bool inverse = direction == "position_to_logical" || direction == "position->logical";
        if (!inverse && direction != "logical_to_position" && direction != "logical->position") {
            throw std::runtime_error("unsupported MoE expert order direction");
        }
        const auto & layer_orders = doc.at("orders");
        if (!layer_orders.is_object() || layer_orders.size() != n_layer) {
            throw std::runtime_error("MoE expert order must cover all routed layers");
        }
        for (const auto & [key, order] : layer_orders.items()) {
            int32_t layer = -1;
            const auto parsed = std::from_chars(key.data(), key.data() + key.size(), layer);
            if (parsed.ec != std::errc() || parsed.ptr != key.data() + key.size() || !layers.count(layer) ||
                !orders.emplace(layer, parse_order(order, n_expert, inverse)).second) {
                throw std::runtime_error("invalid or duplicate layer in MoE expert order: " + key);
            }
        }
    }
}

const llama_moe_experts_entry * llama_moe_experts::find(const char * tensor_name) const {
    if (!tensor_name) {
        return nullptr;
    }
    const auto it = entries.find(tensor_name);
    return it == entries.end() ? nullptr : &it->second;
}

bool llama_moe_experts::packed_index_complete() const {
    return !entries.empty() && entries.begin()->second.packed != nullptr;
}

const std::vector<int32_t> * llama_moe_experts::expert_order(int32_t layer) const {
    const auto it = orders.find(layer);
    return it == orders.end() ? nullptr : &it->second;
}

struct llama_moe_tiled_experts::impl {
    struct tensor {
        size_t shard_index;
        size_t offset;
        size_t size;
    };

    struct shard {
        fs::path path;
        std::unique_ptr<llama_file> file;
        size_t stride = 0;
        size_t size = 0;
        std::vector<int32_t> order;
        std::shared_ptr<const llama_moe_packed_shard> packed;
    };

    explicit impl(const llama_moe_experts & manifest, pack_fn pack) : n_expert(manifest.expert_count()) {
        if (manifest.layout() != llama_moe_experts_layout::hexagon_tiled || !pack) {
            throw std::invalid_argument("MoE tiled reader requires hexagon-tiled-v1 and a backend pack function");
        }

        std::map<fs::path, std::vector<const llama_moe_experts_entry *>> groups;
        for (const auto & [name, entry] : manifest.tensors()) {
            groups[entry.path].push_back(&entry);
        }
        for (auto & [path, group] : groups) {
            std::sort(group.begin(), group.end(), [](const auto * a, const auto * b) { return a->offset < b->offset; });
            const auto & first = *group.front();
            shard record_shard;
            record_shard.path = path;
            record_shard.packed = first.packed;
            if (const auto * order = manifest.expert_order(first.layer)) {
                record_shard.order = *order;
            }

            for (const auto * entry : group) {
                const size_t size = pack(nullptr, nullptr, entry->type, entry->shape[0], entry->shape[1]);
                if (!size) {
                    throw std::runtime_error("unsupported Hexagon expert type or shape: " + entry->tensor_name);
                }
                tensors.emplace(entry->tensor_name, tensor{shards.size(), record_shard.stride, size});
                record_shard.stride = add_size(record_shard.stride, size);
            }
            if (record_shard.packed && record_shard.stride != record_shard.packed->stride) {
                throw std::runtime_error("Hexagon expert stride disagrees with checksum index: " + path.string());
            }
            record_shard.size = multiply_size(record_shard.stride, n_expert);
            record_shard.file = std::make_unique<llama_file>(path.u8string().c_str(), "rb");
            if (record_shard.file->size() != record_shard.size) {
                throw std::runtime_error("invalid Hexagon tiled expert shard size: " + path.string());
            }
            shards.push_back(std::move(record_shard));
        }
    }

    int32_t n_expert;
    std::unordered_map<std::string, tensor> tensors;
    std::vector<shard> shards;
    std::mutex mutex;
    std::vector<uint8_t> scratch;
};

llama_moe_tiled_experts::llama_moe_tiled_experts(const llama_moe_experts & manifest, pack_fn pack) :
    pimpl(std::make_unique<impl>(manifest, pack)) {}

llama_moe_tiled_experts::~llama_moe_tiled_experts() = default;

std::pair<size_t, size_t> llama_moe_tiled_experts::tensor_span(const std::string & tensor_name) const {
    const auto & tensor = pimpl->tensors.at(tensor_name);
    return {tensor.offset, tensor.size};
}

void llama_moe_tiled_experts::read_record(const std::string & tensor_name, int32_t expert, std::vector<uint8_t> & out) {
    if (expert < 0 || expert >= pimpl->n_expert) {
        throw std::out_of_range("MoE expert ID is outside shard bounds");
    }

    const auto & shard = pimpl->shards[pimpl->tensors.at(tensor_name).shard_index];
    const size_t position = shard.order.empty() ? expert : shard.order[expert];
    if (shard.packed && !shard.packed->materialized.empty() && !shard.packed->materialized[position]) {
        throw std::runtime_error("Hexagon expert record is not materialized: " + shard.path.string());
    }

    std::lock_guard<std::mutex> lock(pimpl->mutex);
    // Check the open handle in case a shard was truncated after construction.
    shard.file->seek(0, SEEK_END);
    if (shard.file->tell() != shard.size) {
        throw std::runtime_error("Hexagon expert shard size changed after opening: " + shard.path.string());
    }
    shard.file->seek(position * shard.stride, SEEK_SET);
    pimpl->scratch.resize(shard.stride);
    shard.file->read_raw(pimpl->scratch.data(), shard.stride);
    if (shard.packed && crc32(pimpl->scratch) != shard.packed->checksums[position]) {
        throw std::runtime_error("Hexagon expert record CRC mismatch: " + shard.path.string());
    }
    out.swap(pimpl->scratch);
}
