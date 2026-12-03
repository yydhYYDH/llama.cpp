#ifndef LLAMA_MOE_ADMISSION_H
#define LLAMA_MOE_ADMISSION_H

// Pure admission logic for the external MoE expert bank. Header-only and
// dependency-free so the host tests cover the boundaries without a device.
//
// The bank holds the record of one (layer, expert) pair per slot. A prepare
// call may reuse any slot that holds no member of its own demand, so the only
// demand it cannot serve is one wider than the whole bank.

#include <algorithm>
#include <cstdint>

namespace llama_moe_bank {

enum class admit {
    resident, // the demand fits without replacing a slot
    evict,    // replace evict slots the call does not hold, then fit
    reject,   // the demand is wider than the bank
};

struct decision {
    admit v = admit::reject;
    int32_t evict = 0;

    bool operator==(const decision & o) const { return v == o.v && evict == o.evict; }
};

// union_size : distinct experts the layer selects in this call
// avail      : free slots plus slots that already hold a member of the union
// evictable  : resident slots that hold no member of the union
static inline decision decide_layer(int32_t union_size, int32_t avail, int32_t evictable) {
    if (union_size < 0) union_size = 0;
    if (avail < 0)      avail = 0;
    if (evictable < 0)  evictable = 0;
    if (union_size <= avail) {
        return {admit::resident, 0};
    }
    const int32_t need = union_size - avail;
    if (need <= evictable) {
        return {admit::evict, need};
    }
    return {admit::reject, 0};
}

// Init clamp: largest ubatch row count whose layer union still fits the bank.
// This is the existing slots / top_k rule written as the invariant it holds:
// one layer selects at most min(rows * top_k, n_expert) distinct experts, and
// every one of them needs a slot of its own for the length of one prepare.
static inline int32_t max_rows_for_slot_bank(int32_t rows_want, int32_t top_k, int32_t n_expert, int32_t slots) {
    if (rows_want < 1) rows_want = 1;
    if (top_k     < 1) top_k     = 1;
    if (n_expert  < 1) n_expert  = 1;
    if (slots     < 1) slots     = 1;
    int32_t rows = rows_want;
    while (rows > 1 && (int32_t) std::min<int64_t>((int64_t) rows * top_k, n_expert) > slots) {
        --rows;
    }
    return rows;
}

} // namespace llama_moe_bank

#endif // LLAMA_MOE_ADMISSION_H
