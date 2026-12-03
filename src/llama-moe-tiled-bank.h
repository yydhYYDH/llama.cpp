#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

class llama_moe_experts;

struct llama_moe_tiled_selection {
    std::vector<int32_t> experts;
    std::vector<int32_t> slots;

    void assign(const int32_t * ids, size_t count, int32_t expert_count, int32_t capacity);

private:
    std::vector<int32_t> expert_to_slot;
};

// Synchronous demand supply. Equal tensor families and geometries share a bank across layers.
class llama_moe_tiled_bank {
public:
    // io_threads > 0 starts that many workers per shard pass; only useful when the shard is read with direct I/O
    llama_moe_tiled_bank(const llama_moe_experts & manifest, ggml_backend_dev_t device, int32_t capacity, size_t io_threads = 0, bool direct_io = false);
    ~llama_moe_tiled_bank();

    ggml_tensor * get_experts(const ggml_tensor * logical) const;
    ggml_backend_buffer_type_t buffer_type() const;
    size_t memory_size() const;

    // Call serially between router completion and expert graph submission.
    // Publish output only after every selected record has been installed.
    void prepare(int32_t layer, const int32_t * input, int32_t * output, size_t count);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
