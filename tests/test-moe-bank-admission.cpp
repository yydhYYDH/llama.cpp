#include "../src/llama-moe-admission.h"

#include <cstdio>

using llama_moe_bank::admit;

static int n_fail = 0;

static void expect(bool cond, const char * what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++n_fail;
    }
}

static void expect_decision(llama_moe_bank::decision d, admit v, int32_t evict, const char * what) {
    if (d.v != v || d.evict != evict) {
        std::printf("FAIL: %s (verdict %d evict %d)\n", what, (int) d.v, d.evict);
        ++n_fail;
    }
}

int main() {
    // No demand, or demand the bank already holds, needs no replacement.
    expect_decision(llama_moe_bank::decide_layer(0, 0, 0), admit::resident, 0, "empty demand");
    expect_decision(llama_moe_bank::decide_layer(8, 8, 0), admit::resident, 0, "demand equals avail");
    expect_decision(llama_moe_bank::decide_layer(3, 8, 0), admit::resident, 0, "spare slots");

    // One slot short, then exactly the evictable count, then one too many.
    expect_decision(llama_moe_bank::decide_layer(9, 8, 1), admit::evict, 1, "one slot short");
    expect_decision(llama_moe_bank::decide_layer(16, 8, 8), admit::evict, 8, "all evictable slots");
    expect_decision(llama_moe_bank::decide_layer(17, 8, 8), admit::reject, 0, "one expert over the bank");

    // Negative counts clamp to zero instead of wrapping.
    expect_decision(llama_moe_bank::decide_layer(-1, -1, -1), admit::resident, 0, "negative counts");
    expect_decision(llama_moe_bank::decide_layer(1, 0, -5), admit::reject, 0, "negative evictable");

    // With avail + evictable equal to the bank, a demand is rejected only when it is wider.
    for (int32_t slots = 0; slots <= 40; ++slots) {
        for (int32_t avail = 0; avail <= slots; ++avail) {
            const auto over = llama_moe_bank::decide_layer(slots + 1, avail, slots - avail);
            const auto fits = llama_moe_bank::decide_layer(slots, avail, slots - avail);
            expect(over.v == admit::reject, "a demand wider than the bank is rejected");
            expect(fits.v != admit::reject, "a demand inside the bank is never rejected");
            expect(fits.v != admit::evict || fits.evict == slots - avail, "the eviction count is the shortage");
        }
    }

    // The init clamp: one layer needs at most min(rows * top_k, n_expert) slots.
    expect(llama_moe_bank::max_rows_for_slot_bank(4, 8, 256, 8) == 1, "8 slots hold 1 row");
    expect(llama_moe_bank::max_rows_for_slot_bank(4, 8, 256, 32) == 4, "32 slots hold 4 rows");
    expect(llama_moe_bank::max_rows_for_slot_bank(4, 8, 256, 31) == 3, "31 slots hold 3 rows");
    expect(llama_moe_bank::max_rows_for_slot_bank(0, 8, 256, 8) == 1, "rows_want clamps to one");
    expect(llama_moe_bank::max_rows_for_slot_bank(64, 8, 256, 256) == 64, "a bank at the expert count keeps every row");
    expect(llama_moe_bank::max_rows_for_slot_bank(64, 8, 256, 224) == 28, "224 slots hold 28 rows");
    expect(llama_moe_bank::max_rows_for_slot_bank(64, 8, 256, 223) == 27, "223 slots hold 27 rows");
    expect(llama_moe_bank::max_rows_for_slot_bank(64, 1, 256, 8) == 8, "top_k one row per expert");
    expect(llama_moe_bank::max_rows_for_slot_bank(64, 8, 1, 8) == 64, "one expert caps the union at one");
    expect(llama_moe_bank::max_rows_for_slot_bank(512, 8, 256, 1) == 1, "one slot holds one row");
    // A bank above the expert count never has to shrink the ubatch for one layer.
    expect(llama_moe_bank::max_rows_for_slot_bank(512, 8, 256, 288) == 512, "288 slots keep 512 rows");

    if (n_fail == 0) {
        std::printf("test-moe-bank-admission: all checks passed\n");
        return 0;
    }
    std::printf("test-moe-bank-admission: %d check(s) failed\n", n_fail);
    return 1;
}
