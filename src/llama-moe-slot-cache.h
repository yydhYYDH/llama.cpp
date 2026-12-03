#pragma once

#include "llama-moe-slot-state.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

// The record cache a layer window reads through.
//
// prepare() is the path the graph uses. It takes the expert ids of one layer
// call, answers every id with a window slot, reads through the reader the
// records that are not resident, and hands them to the sink that owns the
// physical window. A hit costs no read and no sink call.
//
// The cache holds no record and no device state: the records live in the bank
// that the window maps, and the sink is where a new record goes. What this
// class owns is the residency decision and its counters. It is pure host code
// and has no ggml backend dependency.

// Reads the records of the missing experts of one layer, in the given order.
using llama_moe_slot_reader = std::function<bool(int32_t layer, const std::vector<int32_t> & experts,
        std::vector<std::vector<uint8_t>> & out)>;

// Receives one record for the window slot that now holds it. The caller uploads it.
using llama_moe_slot_sink = std::function<bool(int32_t layer, int32_t slot, int32_t expert,
        const std::vector<uint8_t> & record)>;

// Counters are per distinct pair of a call, not per row of the batch.
struct llama_moe_slot_cache_stats {
    size_t calls          = 0;
    size_t hits           = 0;
    size_t misses         = 0;
    size_t bytes_read     = 0;
    size_t unchanged      = 0; // calls that changed no slot
    size_t evictions      = 0; // slots that gave up the record of another expert
    size_t prefetch_reads = 0;
    size_t prefetch_hits  = 0; // demand hits on a prefetched slot
    size_t union_max      = 0; // widest layer union seen
    size_t rejected       = 0; // calls the cache slots cannot serve
};

class llama_moe_slot_cache {
public:
    llama_moe_slot_cache(int32_t n_layer, int32_t cache_slots, int32_t prefetch_slots, int32_t n_expert);

    void set_reader(llama_moe_slot_reader reader);
    void set_sink(llama_moe_slot_sink sink);

    // Call once per ubatch before the layers. Residency and LRU ages stay; only
    // the per-step counters reset.
    void begin_step();

    // Supply one layer call. output[k] is the window slot of input[k] for every
    // k, and one expert id always answers one slot. Throws std::runtime_error
    // when the call is wider than the cache slots can serve or a read fails;
    // no slot of the residency map changes then.
    void prepare(int32_t layer, const int32_t * input, int32_t * output, size_t count);

    // Stage predicted experts into the layer's prefetch slots. Returns the
    // records read. A prediction that does not fit is dropped.
    size_t prefetch(int32_t layer, const int32_t * experts, size_t count);

    // Slots that got a new record in the last prepare(); the caller uploads
    // these and only these.
    const std::vector<int32_t> & changed_slots() const { return changed_; }

    int32_t slot_of(int32_t layer, int32_t expert) const { return state_.find(layer, expert); }

    const llama_moe_slot_state & state() const { return state_; }
    const llama_moe_slot_manager & manager(int32_t layer) const;
    llama_moe_slot_cache_stats stats() const { return stats_; }
    llama_moe_slot_cache_stats step_stats() const { return step_; }

private:
    void check_layer(int32_t layer) const;

    llama_moe_slot_state state_;
    std::vector<std::unique_ptr<llama_moe_slot_manager>> managers_;
    llama_moe_slot_reader reader_;
    llama_moe_slot_sink   sink_;
    std::vector<int32_t>  assign_; // per expert id, slot of the open call, -1
    std::vector<int32_t>  seen_;   // per expert id, the open call saw it
    std::vector<int32_t>  changed_;
    llama_moe_slot_cache_stats stats_;
    llama_moe_slot_cache_stats step_;
};
