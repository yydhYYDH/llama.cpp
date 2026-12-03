#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Per-layer residency state of the external MoE decode window.
//
// A layer owns a window of c cache slots plus k prefetch slots and no other
// layer shares it, so an eviction for layer 5 cannot read or write the slots of
// layer 9. One slot holds the record of one expert of its layer. The record
// stays in the slot across decode steps, so a hit costs no read.
//
// This class holds content only. Which slot a call takes, and which entries it
// protects, is the slot manager's decision below. Reading a missing record and
// installing it is the slot cache's job, see llama-moe-slot-cache.h.

struct llama_moe_slot_geometry {
    int32_t cache    = 0; // c slots a demand call installs into
    int32_t prefetch = 0; // k slots only a prefetch call installs into

    int32_t slots() const { return cache + prefetch; }
    bool contains(int32_t slot) const { return slot >= 0 && slot < slots(); }
    bool prefetch_slot(int32_t slot) const { return slot >= cache; }
};

struct llama_moe_slot_info {
    int32_t  expert = -1; // -1 when the slot holds nothing
    uint64_t epoch  = 0;  // bumped each time a record is installed or dropped
};

struct llama_moe_slot_state_stats {
    uint64_t installs   = 0;
    uint64_t evictions  = 0;
    uint64_t reinstalls = 0;
};

class llama_moe_slot_state {
public:
    llama_moe_slot_state(int32_t n_layer, int32_t cache_slots, int32_t prefetch_slots, int32_t n_expert);

    const llama_moe_slot_geometry & geometry() const { return geometry_; }
    int32_t n_layer() const { return n_layer_; }
    int32_t n_expert() const { return n_expert_; }

    // Slot of the pair in its layer window, -1 when the window does not hold it.
    int32_t find(int32_t layer, int32_t expert) const;

    llama_moe_slot_info info(int32_t layer, int32_t slot) const;
    int32_t expert_of(int32_t layer, int32_t slot) const;
    bool empty(int32_t layer, int32_t slot) const;
    // Slots of a layer window that hold a record.
    int32_t resident(int32_t layer) const;

    // Install the record of a pair into an empty slot of its layer. The record
    // of another expert in that slot must be evicted first, and one pair never
    // occupies two slots.
    bool install(int32_t layer, int32_t slot, int32_t expert);
    // Drop the record of a slot. The slot keeps its index and becomes free.
    bool evict(int32_t layer, int32_t slot);
    // Empty every window and keep the statistics. Use it when the device
    // window that these slots describe was dropped.
    void clear();

    llama_moe_slot_state_stats stats() const { return stats_; }

    // Empty string when every invariant holds. Host-only full check for tests.
    std::string validate() const;

private:
    llama_moe_slot_info &       at(int32_t layer, int32_t slot);
    const llama_moe_slot_info & at(int32_t layer, int32_t slot) const;
    size_t slot_index(int32_t layer, int32_t slot) const;
    size_t pair_index(int32_t layer, int32_t expert) const;
    void check_slot(int32_t layer, int32_t slot) const;
    void check_pair(int32_t layer, int32_t expert) const;

    llama_moe_slot_geometry geometry_;
    int32_t n_layer_  = 0;
    int32_t n_expert_ = 0;
    std::vector<llama_moe_slot_info> slots_;       // one window of c plus k slots per layer
    std::vector<int32_t>             expert_slot_; // n_layer x n_expert, -1 when not resident
    uint64_t epoch_seq_ = 0;
    llama_moe_slot_state_stats stats_;
};

// Which slot serves a pair of one layer window.
//
// One manager per layer, as moe-exp has: a demand call can disturb only the
// layer it belongs to. The manager owns the age of each slot and the entries of
// the open call. It holds no record and performs no I/O.
class llama_moe_slot_manager {
public:
    enum class use {
        demand,   // installs only into the cache slots
        prefetch, // installs only into the prefetch slots
    };

    struct choice {
        int32_t slot          = -1;
        int32_t victim_expert = -1;  // -1 when the slot was free
        bool    hit           = false;
        bool    prefetch_slot = false;
    };

    llama_moe_slot_manager(llama_moe_slot_state & state, int32_t layer);

    int32_t layer() const { return layer_; }

    // Open the call of this layer. Every member of the union is protected until
    // end(): no pick can take a slot that holds a member of it, and no pick can
    // take a slot the call already planned. A demand call opens only when every
    // pair it misses fits a cache slot the call may replace; it returns false
    // and changes nothing otherwise, because a call may not evict a slot it
    // still needs.
    bool begin(use kind, const int32_t * experts, size_t count);
    void end();
    bool active() const { return active_; }

    // Slot of one expert of the open call. A hit answers the resident slot. A
    // miss answers a free slot or the least recently used slot the call may
    // replace, and protects it for the rest of the call. false when the call
    // has no slot left, which only a prefetch call can see.
    bool pick(int32_t expert, choice & out);

    // Report that the planned slot now holds its record. A read that failed
    // never calls this, so it does not refresh the record it did not replace.
    void installed(int32_t slot);

private:
    llama_moe_slot_state & state_;
    int32_t layer_ = 0;
    std::vector<uint64_t> age_;      // per slot, kept across calls
    std::vector<uint8_t>  needed_;   // per expert of the open call
    std::vector<uint8_t>  reserved_; // per slot of the open call
    use  kind_      = use::demand;
    bool active_    = false;
    uint64_t clock_ = 0;
};
