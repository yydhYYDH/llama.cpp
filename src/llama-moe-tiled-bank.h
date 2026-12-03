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
    // slots overwritten by the record of another pair
    size_t evictions  = 0;
    // widest single layer demand seen, in distinct experts
    size_t union_max  = 0;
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
// A pair stays resident in its slot across steps, so a hit needs no record read.
// Invariants:
// - INV-A: a slot holds the record of one (layer, expert) pair, and a pair occupies one
//   slot. The shard is per layer, so the same expert id of two layers is different
//   bytes; keying the bank by expert alone would serve one layer the weights of another.
// - INV-B: within one prepare, a slot this layer was already given is never taken for
//   another expert of the same call. Across layers nothing is protected: supply runs for
//   one layer right before that layer computes, and every upload waits for the DSP to go
//   idle, so another layer may reuse the slot.
// - INV-C: once prepare returns, a slot holds the whole record of its pair. Otherwise
//   prepare throws and the slot map is unchanged.
//
// A bank smaller than the demand of one layer cannot supply it and prepare throws,
// because no slot could survive the call.
//
// The slot a miss replaces comes from the policy of LLAMA_MOE_BANK_EVICT (lru, the
// default, or lfu / lfu<N>), see llama-moe-bank-evict.h.
class llama_moe_tiled_bank {
public:
    // io_threads > 0 starts that many workers per shard pass; only useful when the shard is read with direct I/O
    llama_moe_tiled_bank(const llama_moe_experts & manifest, ggml_backend_dev_t device, int32_t capacity, size_t io_threads = 0, bool direct_io = false);
    ~llama_moe_tiled_bank();

    ggml_tensor * get_experts(const ggml_tensor * logical) const;
    ggml_backend_buffer_type_t buffer_type() const;
    size_t memory_size() const;
    const llama_moe_tiled_bank_stats & stats() const;

    // Call once before the layers of a ubatch. It only resets the per-step counters.
    void begin_step();

    // Call serially between router completion and expert graph submission.
    // Publish output only after every selected record has been installed.
    void prepare(int32_t layer, const int32_t * input, int32_t * output, size_t count);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
