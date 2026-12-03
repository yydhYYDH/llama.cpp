#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

class llama_moe_experts;

// Counters of one bank. A hit finds the record resident, a miss reads and installs it.
struct llama_moe_tiled_bank_stats {
    size_t hits       = 0;
    size_t misses     = 0;
    size_t bytes_read = 0;
    // calls that left the bank unchanged, they cost no upload and no DSP flush
    size_t unchanged  = 0;
};

struct llama_moe_tiled_selection {
    std::vector<int32_t> experts;
    std::vector<int32_t> slots;

    void assign(const int32_t * ids, size_t count, int32_t expert_count, int32_t capacity);

private:
    std::vector<int32_t> expert_to_slot;
};

// Synchronous demand supply. Equal tensor families and geometries share a bank across layers.
//
// An expert stays resident in its slot across steps, so a hit needs no record read.
// Invariants:
// - INV-A: one slot holds one expert, and one expert occupies one slot.
// - INV-B: a slot is replaced only after every MoE layer of the step has run prepare.
//   Inside a step the layers may come in any split order, so the demand seen so far
//   is what protects a slot; an expert the step already demanded is never replaced.
// - INV-C: once prepare returns, a slot holds the whole record of its expert.
//   Otherwise prepare throws and the slot map is unchanged.
//
// begin_step opens a step: every layer of one ubatch must call prepare between two
// begin_step calls, and a slot may be replaced only then.
class llama_moe_tiled_bank {
public:
    // io_threads > 0 starts that many workers per shard pass; only useful when the shard is read with direct I/O
    llama_moe_tiled_bank(const llama_moe_experts & manifest, ggml_backend_dev_t device, int32_t capacity, size_t io_threads = 0, bool direct_io = false);
    ~llama_moe_tiled_bank();

    ggml_tensor * get_experts(const ggml_tensor * logical) const;
    ggml_backend_buffer_type_t buffer_type() const;
    size_t memory_size() const;
    const llama_moe_tiled_bank_stats & stats() const;

    // Call once before the layers of a ubatch. prepare needs it to reset the step demand.
    void begin_step();

    // Call serially between router completion and expert graph submission.
    // Publish output only after every selected record has been installed.
    void prepare(int32_t layer, const int32_t * input, int32_t * output, size_t count);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
