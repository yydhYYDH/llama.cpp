#include "../src/llama-moe-slot-state.h"

#include <cstdio>
#include <exception>
#include <functional>
#include <vector>

static int n_fail = 0;

static void expect(bool cond, const char * what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++n_fail;
    }
}

static bool throws(const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

static void install_choice(llama_moe_slot_manager & manager, llama_moe_slot_state & state,
        const llama_moe_slot_manager::choice & choice, int32_t expert) {
    if (choice.victim_expert >= 0) {
        expect(state.evict(manager.layer(), choice.slot), "the victim of a planned miss is resident");
    }
    expect(state.install(manager.layer(), choice.slot, expert), "a planned miss installs its record");
    manager.installed(choice.slot);
}

// Answers one demand call of the manager and installs every record it plans.
// Returns false when the call is refused.
static bool demand_call(llama_moe_slot_manager & manager, llama_moe_slot_state & state,
        const std::vector<int32_t> & experts, std::vector<int32_t> & slots) {
    slots.clear();
    if (!manager.begin(llama_moe_slot_manager::use::demand, experts.data(), experts.size())) {
        return false;
    }
    for (const int32_t expert : experts) {
        llama_moe_slot_manager::choice choice;
        expect(manager.pick(expert, choice), "a demand pick finds a slot");
        slots.push_back(choice.slot);
        if (choice.hit) {
            expect(state.find(manager.layer(), expert) == choice.slot,
                    "a demand hit answers the resident slot");
        } else {
            install_choice(manager, state, choice, expert);
        }
    }
    manager.end();
    return true;
}

static void geometry_and_errors() {
    expect(throws([] { llama_moe_slot_state state(0, 1, 0, 1); }), "zero layers throw");
    expect(throws([] { llama_moe_slot_state state(1, 0, 0, 1); }), "zero cache slots throw");
    expect(throws([] { llama_moe_slot_state state(1, 1, -1, 1); }), "negative prefetch slots throw");
    expect(throws([] { llama_moe_slot_state state(1, 1, 0, 0); }), "zero experts throw");

    llama_moe_slot_state state(2, 3, 2, 8);
    expect(state.geometry().cache == 3, "the cache region is c slots");
    expect(state.geometry().prefetch == 2, "the prefetch region is k slots");
    expect(state.geometry().slots() == 5, "one window is c plus k slots");
    expect(state.geometry().contains(4) && !state.geometry().contains(5), "the window index is bounded");
    expect(!state.geometry().prefetch_slot(2) && state.geometry().prefetch_slot(3),
            "the prefetch region starts after the cache region");
    expect(throws([&] { state.find(2, 0); }), "a layer outside the state throws");
    expect(throws([&] { state.find(0, 8); }), "an expert outside the state throws");
    expect(throws([&] { state.info(0, 5); }), "a slot outside the window throws");
}

static void state_install_find_evict() {
    llama_moe_slot_state state(2, 3, 2, 8);
    expect(state.install(0, 0, 1), "install an empty slot");
    expect(state.find(0, 1) == 0, "the pair answers its slot");
    expect(state.info(0, 0).expert == 1, "the slot answers its pair");
    expect(!state.empty(0, 0), "an installed slot is not empty");
    expect(state.resident(0) == 1, "one resident pair");

    const uint64_t epoch = state.info(0, 0).epoch;
    expect(state.install(0, 0, 1), "reinstall the same pair");
    expect(state.info(0, 0).epoch > epoch, "a reinstall bumps the content epoch");
    expect(state.stats().reinstalls == 1, "a reinstall is counted");

    expect(!state.install(0, 0, 2), "a slot refuses a second pair");
    expect(!state.install(0, 1, 1), "a pair refuses a second slot");
    expect(state.evict(0, 0), "evict the resident pair");
    expect(state.find(0, 1) == -1, "an evicted pair is not resident");
    expect(state.resident(0) == 0, "the window is empty again");
    expect(!state.evict(0, 0), "an empty slot cannot be evicted");
    expect(state.install(0, 0, 2), "an evicted slot takes a new pair");
    expect(state.validate().empty(), state.validate().c_str());
}

static void state_per_layer_isolation() {
    llama_moe_slot_state state(2, 3, 2, 8);
    expect(state.install(0, 0, 5), "layer 0 takes expert 5");
    expect(state.install(1, 0, 5), "layer 1 takes expert 5 too");
    expect(state.find(0, 5) == 0 && state.find(1, 5) == 0, "each layer maps the pair in its own window");

    expect(state.evict(0, 0), "evict expert 5 of layer 0");
    expect(state.find(0, 5) == -1, "layer 0 lost the pair");
    expect(state.find(1, 5) == 0, "layer 1 keeps the pair");
    expect(state.resident(1) == 1, "layer 1 keeps its record");
    expect(state.validate().empty(), state.validate().c_str());
}

static void state_clear_keeps_stats() {
    llama_moe_slot_state state(2, 3, 2, 8);
    expect(state.install(0, 0, 1), "install one pair");
    expect(state.install(1, 4, 7), "install another layer pair");
    const llama_moe_slot_state_stats stats = state.stats();
    state.clear();
    expect(state.find(0, 1) == -1 && state.find(1, 7) == -1, "clear drops every record");
    expect(state.resident(0) == 0 && state.resident(1) == 0, "clear empties every window");
    expect(state.stats().installs == stats.installs, "clear keeps the statistics");
    expect(state.validate().empty(), state.validate().c_str());
}

static void manager_miss_then_hit() {
    llama_moe_slot_state state(2, 3, 2, 8);
    llama_moe_slot_manager manager(state, 0);
    std::vector<int32_t> slots;

    expect(demand_call(manager, state, {0, 1}, slots), "an empty window admits the call");
    expect(slots.size() == 2 && slots[0] == 0 && slots[1] == 1, "misses take free cache slots");
    expect(!manager.active(), "the call is closed");

    expect(demand_call(manager, state, {0, 1}, slots), "the resident call is admitted");
    expect(slots[0] == 0 && slots[1] == 1, "hits answer the resident slots");
    expect(state.stats().installs == 2, "a hit installs nothing");
    expect(state.validate().empty(), state.validate().c_str());
}

static void manager_free_slot_first() {
    llama_moe_slot_state state(2, 3, 2, 8);
    llama_moe_slot_manager manager(state, 0);
    std::vector<int32_t> slots;

    expect(demand_call(manager, state, {0}, slots) && slots[0] == 0, "first miss takes slot 0");
    expect(demand_call(manager, state, {1}, slots) && slots[0] == 1, "second miss takes slot 1");
    expect(demand_call(manager, state, {2}, slots) && slots[0] == 2, "third miss takes slot 2");
    expect(demand_call(manager, state, {3}, slots), "a full cache still admits the call");
    expect(slots[0] == 0 && state.find(0, 0) == -1, "the least recently used slot gave up its record");
    expect(state.find(0, 3) == 0, "the miss took the least recently used slot");
    expect(state.find(0, 1) == 1 && state.find(0, 2) == 2, "the newer records stay");
}

static void manager_lru_follows_hits() {
    llama_moe_slot_state state(2, 3, 2, 8);
    llama_moe_slot_manager manager(state, 0);
    std::vector<int32_t> slots;

    expect(demand_call(manager, state, {0}, slots), "install expert 0");
    expect(demand_call(manager, state, {1}, slots), "install expert 1");
    expect(demand_call(manager, state, {2}, slots), "install expert 2");
    expect(demand_call(manager, state, {0}, slots) && slots[0] == 0, "expert 0 is a hit");
    expect(demand_call(manager, state, {3}, slots), "expert 3 needs a slot");
    expect(state.find(0, 0) == 0, "a hit refreshes the age of expert 0");
    expect(state.find(0, 1) == -1 && state.find(0, 3) == 1, "expert 1 is the victim, not expert 0");
}

static void manager_protects_the_union() {
    llama_moe_slot_state state(2, 3, 2, 8);
    llama_moe_slot_manager manager(state, 0);
    std::vector<int32_t> slots;

    expect(demand_call(manager, state, {0}, slots), "install expert 0");
    expect(demand_call(manager, state, {1}, slots), "install expert 1");
    expect(demand_call(manager, state, {2}, slots), "install expert 2");
    expect(demand_call(manager, state, {0, 2, 3}, slots), "a call with two hits and one miss is admitted");
    expect(slots.size() == 3 && slots[0] == 0 && slots[1] == 2, "the hits keep their slots");
    expect(slots[2] == 1, "the miss takes the one slot the call may replace");
    expect(state.find(0, 1) == -1, "the call evicted an entry it does not need");
    expect(state.find(0, 0) == 0 && state.find(0, 2) == 2, "the call never evicts an entry it needs");
    expect(state.validate().empty(), state.validate().c_str());
}

static void manager_rejects_a_wider_union() {
    llama_moe_slot_state state(2, 3, 2, 8);
    llama_moe_slot_manager manager(state, 0);
    std::vector<int32_t> slots;
    const int32_t union_ids[] = {3, 4, 5, 6};

    expect(demand_call(manager, state, {0}, slots), "install expert 0");
    expect(demand_call(manager, state, {1}, slots), "install expert 1");
    expect(demand_call(manager, state, {2}, slots), "install expert 2");

    expect(!manager.begin(llama_moe_slot_manager::use::demand, union_ids, 4),
            "a union wider than the cache region is refused");
    expect(!manager.active(), "a refused call leaves no open call");
    expect(state.resident(0) == 3, "a refused call changes no slot");
    expect(state.validate().empty(), state.validate().c_str());

    expect(demand_call(manager, state, {0}, slots) && slots[0] == 0, "the manager works after a refusal");
}

static void manager_planned_slots_are_distinct() {
    llama_moe_slot_state state(2, 3, 2, 8);
    llama_moe_slot_manager manager(state, 0);
    const int32_t union_ids[] = {4, 5, 6};
    std::vector<int32_t> slots;

    expect(manager.begin(llama_moe_slot_manager::use::demand, union_ids, 3), "admit three misses");
    for (const int32_t expert : union_ids) {
        llama_moe_slot_manager::choice choice;
        expect(manager.pick(expert, choice), "pick a planned slot");
        slots.push_back(choice.slot);
        expect(state.empty(0, choice.slot), "a free slot holds nothing yet");
        expect(choice.victim_expert == -1, "a free slot needs no victim");
    }
    manager.end();
    expect(slots.size() == 3 && slots[0] == 0 && slots[1] == 1 && slots[2] == 2,
            "one call never plans one slot twice");
}

static void manager_prefetch_region() {
    llama_moe_slot_state state(2, 2, 2, 9);
    llama_moe_slot_manager manager(state, 0);
    std::vector<int32_t> slots;

    expect(demand_call(manager, state, {0}, slots), "install expert 0");
    expect(demand_call(manager, state, {1}, slots), "install expert 1");

    const int32_t predicted[] = {4, 5};
    expect(manager.begin(llama_moe_slot_manager::use::prefetch, predicted, 2), "open a prefetch call");
    std::vector<int32_t> prefetch_slots;
    for (const int32_t expert : predicted) {
        llama_moe_slot_manager::choice choice;
        expect(manager.pick(expert, choice), "a prefetch finds a free prefetch slot");
        expect(choice.prefetch_slot, "a prefetch installs only into the prefetch region");
        expect(choice.victim_expert == -1, "the prefetch region is free");
        prefetch_slots.push_back(choice.slot);
        install_choice(manager, state, choice, expert);
    }
    manager.end();
    expect(prefetch_slots[0] == 2 && prefetch_slots[1] == 3, "the prefetch region starts at c");

    expect(demand_call(manager, state, {4}, slots), "a prefetched pair is a demand hit");
    expect(slots[0] == 2, "a demand hit answers a prefetch slot");
    expect(state.find(0, 0) == 0 && state.find(0, 1) == 1, "a prefetch hit disturbs no demand record");

    const int32_t more[] = {6, 7, 8};
    expect(manager.begin(llama_moe_slot_manager::use::prefetch, more, 3), "open a wider prefetch call");
    llama_moe_slot_manager::choice choice;
    expect(manager.pick(6, choice) && choice.slot == 3 && choice.victim_expert == 5,
            "a prefetch replaces the least recently used prefetch slot");
    install_choice(manager, state, choice, 6);
    expect(manager.pick(7, choice) && choice.slot == 2 && choice.victim_expert == 4,
            "the next prefetch replaces the other prefetch slot");
    install_choice(manager, state, choice, 7);
    expect(!manager.pick(8, choice), "a prediction that does not fit is dropped");
    manager.end();
    expect(state.find(0, 4) == -1 && state.find(0, 5) == -1, "the older predictions were replaced");
    expect(state.find(0, 6) == 3 && state.find(0, 7) == 2, "the prefetch region holds the new predictions");
}

static void manager_prefetch_never_takes_cache_slots() {
    llama_moe_slot_state state(2, 2, 2, 8);
    llama_moe_slot_manager manager(state, 0);
    std::vector<int32_t> slots;

    expect(demand_call(manager, state, {0}, slots), "install expert 0");
    expect(demand_call(manager, state, {1}, slots), "install expert 1");
    const int32_t predicted[] = {6, 7};
    expect(manager.begin(llama_moe_slot_manager::use::prefetch, predicted, 2), "open a prefetch call");
    for (const int32_t expert : predicted) {
        llama_moe_slot_manager::choice choice;
        expect(manager.pick(expert, choice), "pick a prefetch slot");
        install_choice(manager, state, choice, expert);
    }
    manager.end();

    expect(demand_call(manager, state, {2}, slots), "a demand miss needs a cache slot");
    expect(slots[0] == 0, "the demand takes a cache slot");
    expect(state.find(0, 6) == 2 && state.find(0, 7) == 3, "the demand never disturbs a prefetch slot");
}

static void manager_needed_pair_in_prefetch_region() {
    llama_moe_slot_state state(2, 2, 1, 8);
    llama_moe_slot_manager manager(state, 0);
    std::vector<int32_t> slots;

    expect(demand_call(manager, state, {0}, slots), "install expert 0");
    expect(demand_call(manager, state, {1}, slots), "install expert 1");
    const int32_t predicted[] = {5};
    expect(manager.begin(llama_moe_slot_manager::use::prefetch, predicted, 1), "open a prefetch call");
    llama_moe_slot_manager::choice choice;
    expect(manager.pick(5, choice) && choice.slot == 2, "the prefetch takes slot 2");
    install_choice(manager, state, choice, 5);
    manager.end();

    expect(demand_call(manager, state, {5, 2}, slots), "a call hits a prefetched pair and misses one");
    expect(slots[0] == 2, "the prefetched pair keeps its slot");
    expect(slots[1] == 0, "the miss takes a cache slot");
    expect(state.find(0, 5) == 2, "the call cannot evict a prefetched pair it needs");
    expect(state.find(0, 0) == -1, "the miss evicted the least recently used cache pair");
    expect(state.validate().empty(), state.validate().c_str());
}

static void manager_misuse_is_rejected() {
    llama_moe_slot_state state(2, 2, 2, 8);
    llama_moe_slot_manager manager(state, 0);
    const int32_t union_ids[] = {0, 1};
    llama_moe_slot_manager::choice choice;

    expect(throws([&] { manager.pick(0, choice); }), "a pick outside a call throws");
    expect(throws([&] { manager.end(); }), "closing a closed call throws");
    expect(manager.begin(llama_moe_slot_manager::use::demand, union_ids, 2), "open a call");
    expect(throws([&] { manager.begin(llama_moe_slot_manager::use::demand, union_ids, 2); }),
            "a second open call throws");
    expect(throws([&] { manager.pick(7, choice); }), "a pick outside the union throws");
    expect(throws([&] { manager.begin(llama_moe_slot_manager::use::demand, union_ids, 2); }),
            "the open call still refuses a second begin");
    manager.end();
    expect(throws([] { llama_moe_slot_state small(1, 1, 0, 1); llama_moe_slot_manager other(small, 1); }),
            "a manager outside the state throws");
}

int main() {
    geometry_and_errors();
    state_install_find_evict();
    state_per_layer_isolation();
    state_clear_keeps_stats();
    manager_miss_then_hit();
    manager_free_slot_first();
    manager_lru_follows_hits();
    manager_protects_the_union();
    manager_rejects_a_wider_union();
    manager_planned_slots_are_distinct();
    manager_prefetch_region();
    manager_prefetch_never_takes_cache_slots();
    manager_needed_pair_in_prefetch_region();
    manager_misuse_is_rejected();

    if (n_fail == 0) {
        std::printf("test-moe-slot-state: all checks passed\n");
        return 0;
    }
    std::printf("test-moe-slot-state: %d check(s) failed\n", n_fail);
    return 1;
}
