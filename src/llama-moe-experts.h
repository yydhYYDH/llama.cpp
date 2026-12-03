#pragma once

#include "ggml.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

enum class llama_moe_experts_layout {
    raw,
    hexagon_tiled,
};

struct llama_moe_packed_shard {
    size_t stride = 0;
    std::vector<uint32_t> checksums;
    std::vector<uint8_t> materialized; // Empty when every record is materialized.
};

struct llama_moe_experts_entry {
    int32_t layer = -1;
    std::string tensor_name;
    std::string tensor_family;
    std::filesystem::path path;
    ggml_type type = GGML_TYPE_COUNT;
    std::array<int64_t, 3> shape = {};
    // The tiled-v1 manifest preserves the raw layout. The backend determines tiled family offsets and strides.
    size_t offset = 0;
    size_t tensor_bytes = 0;
    size_t bytes_per_expert = 0;
    size_t expert_stride = 0;
    std::shared_ptr<const llama_moe_packed_shard> packed;
};

class llama_moe_experts {
public:
    explicit llama_moe_experts(const char * input_path);

    const llama_moe_experts_entry * find(const char * tensor_name) const;
    const std::unordered_map<std::string, llama_moe_experts_entry> & tensors() const { return entries; }
    const std::string & model_arch() const { return arch; }
    llama_moe_experts_layout layout() const { return pack_layout; }
    int32_t expert_count() const { return n_expert; }
    int32_t expert_used_count() const { return n_expert_used; }
    size_t layer_count() const { return n_layer; }
    bool packed_index_complete() const;

    // Logical expert ID to file position. Null denotes identity order.
    const std::vector<int32_t> * expert_order(int32_t layer) const;

private:
    std::string arch;
    llama_moe_experts_layout pack_layout = llama_moe_experts_layout::raw;
    int32_t n_expert = 0;
    int32_t n_expert_used = 0;
    size_t n_layer = 0;
    std::unordered_map<int32_t, std::vector<int32_t>> orders;
    std::unordered_map<std::string, llama_moe_experts_entry> entries;
};

// One tensor of a shard record, at its byte offset inside that record.
struct llama_moe_tiled_part {
    size_t offset = 0;
    size_t size   = 0;
};

class llama_moe_tiled_experts {
public:
    // The backend pack function returns the tiled matrix size when both buffers are null.
    using pack_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);

    // direct_io reads the shards unbuffered, from aligned positions only
    llama_moe_tiled_experts(const llama_moe_experts & manifest, pack_fn pack, bool direct_io = false);
    ~llama_moe_tiled_experts();

    // Tiled byte offset and length of this tensor within a shard record.
    std::pair<size_t, size_t> tensor_span(const std::string & tensor_name) const;

    // The parts of a shard record in increasing file offset, so a caller can place them
    // in one destination record of its own.
    std::vector<llama_moe_tiled_part> shard_parts(const std::string & tensor_name) const;

    // Read the records straight into caller memory. dest[k] holds one destination per
    // part of shard_parts(), in that order, and must hold exactly part.size bytes.
    // Records that repeat are read once. On failure out is unspecified.
    void read_records_into(const std::string & tensor_name, const std::vector<int32_t> & experts, size_t threads,
            const std::vector<std::vector<uint8_t *>> & dest);

    // Read the entire record from the named tensor's shard. On failure, leave out unchanged.
    void read_record(const std::string & tensor_name, int32_t expert, std::vector<uint8_t> & out);

    // Read the records of several experts of one shard in one pass, in the given order.
    // Records that repeat are read once. out[k] holds the record of experts[k].
    // threads 0 reads serially. On failure, out holds the records read so far.
    void read_records(const std::string & tensor_name, const std::vector<int32_t> & experts, size_t threads,
            std::vector<std::vector<uint8_t>> & out);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
