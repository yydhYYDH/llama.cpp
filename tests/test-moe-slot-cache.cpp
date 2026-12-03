#include "../src/llama-moe-slot-cache.h"

#include <cstdio>
#include <exception>
#include <functional>
#include <utility>
#include <vector>

static int n_fail = 0;

static void expect(bool cond, const char * what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++n_fail;
    }
}

// Stands for the pack on disk and for the window the sink uploads into. One
// record is two bytes, the layer and the expert, so a record of another layer
// is easy to catch.
struct fake_pack {
    int32_t n_layer = 0;
    int32_t n_slot  = 0;
    int     reader_calls = 0;
    int     sink_calls   = 0;
    bool    reader_fail  = false;
    bool    sink_fail    = false;
    std::vector<std::pair<int32_t, int32_t>> reads;
    std::vector<std::vector<uint8_t>>        window;

    fake_pack(int32_t n_layer_, int32_t n_slot_) :
            n_layer(n_layer_), n_slot(n_slot_), window((size_t) n_layer_ * (size_t) n_slot_) {}

    static std::vector<uint8_t> record(int32_t layer, int32_t expert) {
        return { (uint8_t) layer, (uint8_t) expert };
    }

    bool read(int32_t layer, const std::vector<int32_t> & experts, std::vector<std::vector<uint8_t>> & out) {
        ++reader_calls;
        out.clear();
        if (reader_fail) {
            return false;
        }
        for (const int32_t expert : experts) {
            reads.emplace_back(layer, expert);
            out.push_back(record(layer, expert));
        }
        return true;
    }

    bool install(int32_t layer, int32_t slot, int32_t expert, const std::vector<uint8_t> & bytes) {
        ++sink_calls;
        if (sink_fail) {
            return false;
        }
        expect(slot >= 0 && slot < n_slot, "the sink gets a slot of the window");
        expect(bytes.size() == 2 && bytes[0] == (uint8_t) layer && bytes[1] == (uint8_t) expert,
                "the sink gets the record of its own pair");
        window[(size_t) layer * (size_t) n_slot + (size_t) slot] = bytes;
        return true;
    }

    bool holds(int32_t layer, int32_t slot, int32_t expert) const {
        const std::vector<uint8_t> & bytes =
                window[(size_t) layer * (size_t) n_slot + (size_t) slot];
        return bytes.size() == 2 && bytes[0] == (uint8_t) layer && bytes[1] == (uint8_t) expert;
    }
};

struct fixture {
    fake_pack pack;
    llama_moe_slot_cache cache;

    fixture(int32_t n_layer, int32_t cache_slots, int32_t prefetch_slots, int32_t n_expert) :
            pack(n_layer, cache_slots + prefetch_slots),
            cache(n_layer, cache_slots, prefetch_slots, n_expert) {
        cache.set_reader([this](int32_t layer, const std::vector<int32_t> & experts,
                std::vector<std::vector<uint8_t>> & out) {
            return pack.read(layer, experts, out);
        });
        cache.set_sink([this](int32_t layer, int32_t slot, int32_t expert, const std::vector<uint8_t> & bytes) {
            return pack.install(layer, slot, expert, bytes);
        });
    }
};

static std::vector<int32_t> prepare(fixture & f, int32_t layer, const std::vector<int32_t> & experts) {
    std::vector<int32_t> out(experts.size(), -1);
    f.cache.prepare(layer, experts.data(), out.data(), experts.size());
    return out;
}

static bool prepare_throws(fixture & f, int32_t layer, const std::vector<int32_t> & experts) {
    try {
        prepare(f, layer, experts);
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

static bool call_throws(const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

static void cache_miss_then_hit() {
    fixture f(2, 2, 1, 8);
    std::vector<int32_t> slots = prepare(f, 0, {0, 1});
    expect(slots.size() == 2 && slots[0] == 0 && slots[1] == 1, "misses take free cache slots");
    expect(f.pack.reader_calls == 1, "one call reads its misses in one pass");
    expect(f.pack.sink_calls == 2, "every miss is installed once");
    expect(f.cache.stats().calls == 1, "one prepared call");
    expect(f.cache.stats().hits == 0, "an empty window has no hit");
    expect(f.cache.stats().misses == 2, "two misses");
    expect(f.cache.stats().bytes_read == 4, "two records of two bytes");
    expect(f.cache.stats().union_max == 2, "the widest union is two");
    expect(f.cache.changed_slots().size() == 2, "both slots changed");
    expect(f.pack.holds(0, 0, 0) && f.pack.holds(0, 1, 1), "the window holds the read records");

    slots = prepare(f, 0, {1, 0, 1});
    expect(slots.size() == 3 && slots[0] == 1 && slots[1] == 0 && slots[2] == 1,
            "a repeated expert id answers the same slot");
    expect(f.pack.reader_calls == 1, "a hit reads nothing");
    expect(f.pack.sink_calls == 2, "a hit uploads nothing");
    expect(f.cache.stats().hits == 2, "two distinct pairs hit");
    expect(f.cache.stats().misses == 2, "the hit call adds no miss");
    expect(f.cache.stats().unchanged == 1, "a call of hits leaves the window unchanged");
    expect(f.cache.changed_slots().empty(), "a call of hits changed no slot");
    expect(f.cache.state().validate().empty(), f.cache.state().validate().c_str());
}

static void cache_eviction() {
    fixture f(1, 2, 1, 8);
    expect(prepare(f, 0, {0})[0] == 0, "expert 0 takes slot 0");
    expect(prepare(f, 0, {1})[0] == 1, "expert 1 takes slot 1");
    expect(prepare(f, 0, {2})[0] == 0, "expert 2 replaces the least recently used slot");
    expect(f.cache.stats().misses == 3, "three misses");
    expect(f.cache.stats().evictions == 1, "one record gave up its slot");
    expect(f.cache.state().find(0, 0) == -1, "expert 0 was evicted");
    expect(f.cache.state().find(0, 1) == 1, "expert 1 stays");
    expect(f.cache.state().find(0, 2) == 0, "expert 2 is resident");
    expect(f.pack.holds(0, 0, 2) && f.pack.holds(0, 1, 1), "the window follows the eviction");
    expect(f.cache.changed_slots().size() == 1 && f.cache.changed_slots()[0] == 0,
            "only the replaced slot changed");
    expect(f.cache.state().validate().empty(), f.cache.state().validate().c_str());
}

static void cache_per_layer_isolation() {
    fixture f(2, 2, 1, 8);
    expect(prepare(f, 0, {3, 4})[0] == 0, "layer 0 installs expert 3");
    expect(prepare(f, 1, {3, 4})[0] == 0, "layer 1 installs expert 3 in its own window");
    expect(f.cache.state().find(1, 3) == 0, "layer 1 maps its own slot");
    expect(f.pack.holds(0, 0, 3) && f.pack.holds(1, 0, 3), "the two layers hold their own records");

    expect(prepare(f, 0, {5})[0] == 0, "layer 0 replaces its expert 3");
    expect(f.cache.stats().evictions == 1, "the eviction belongs to layer 0");
    expect(f.cache.state().find(0, 3) == -1, "layer 0 lost the pair");
    expect(f.cache.state().find(1, 3) == 0, "layer 1 keeps the pair");
    expect(f.pack.holds(0, 0, 5), "layer 0 uploaded its new record");
    expect(f.pack.holds(1, 0, 3), "layer 1's record is untouched");

    const int calls = f.pack.reader_calls;
    expect(prepare(f, 1, {3, 4})[0] == 0, "layer 1 still hits its pair");
    expect(f.pack.reader_calls == calls, "the layer 1 call reads nothing");
    expect(f.cache.state().validate().empty(), f.cache.state().validate().c_str());
}

static void cache_call_protects_needed() {
    fixture f(1, 3, 1, 8);
    expect(prepare(f, 0, {0, 1, 2})[0] == 0, "fill the cache region");
    std::vector<int32_t> slots = prepare(f, 0, {0, 2, 3});
    expect(slots.size() == 3 && slots[0] == 0 && slots[1] == 2, "the hits keep their slots");
    expect(slots[2] == 1, "the miss takes the only replaceable slot");
    expect(f.cache.state().find(0, 1) == -1, "the call evicted the entry it does not need");
    expect(f.cache.state().find(0, 0) == 0, "the call never evicts a pair it needs");
    expect(f.cache.state().find(0, 2) == 2, "the call never evicts a pair it needs");
    expect(f.cache.stats().hits == 2, "two hits");
    expect(f.cache.stats().misses == 4, "one more miss");
    expect(f.cache.stats().evictions == 1, "one eviction");
    expect(f.cache.state().validate().empty(), f.cache.state().validate().c_str());
}

static void cache_rejects_a_wider_call() {
    fixture f(1, 2, 1, 8);
    expect(prepare(f, 0, {0, 1})[0] == 0, "fill the cache region");
    const int reads = f.pack.reader_calls;
    const int sinks = f.pack.sink_calls;

    expect(prepare_throws(f, 0, {2, 3, 4}), "a call wider than the cache region throws");
    expect(f.cache.stats().rejected == 1, "the refusal is counted");
    expect(f.pack.reader_calls == reads && f.pack.sink_calls == sinks, "a refused call reads and uploads nothing");
    expect(f.cache.state().find(0, 0) == 0 && f.cache.state().find(0, 1) == 1, "a refused call changes no slot");
    expect(f.cache.changed_slots().empty(), "a refused call changed no slot");
    expect(prepare(f, 0, {0, 1})[0] == 0, "the cache still serves after a refusal");

    // a prefetched hit counts as a resident pair, so the union can be wider than c
    fixture g(1, 2, 1, 8);
    expect(prepare(g, 0, {0, 1})[0] == 0, "fill the cache region");
    const int32_t predicted[] = {2};
    expect(g.cache.prefetch(0, predicted, 1) == 1, "stage expert 2");
    std::vector<int32_t> slots = prepare(g, 0, {2, 3, 4});
    expect(slots.size() == 3 && slots[0] == 2, "the prefetched pair answers its prefetch slot");
    expect(slots[1] == 0 && slots[2] == 1, "the two misses replace the two cache pairs");
    expect(g.cache.stats().prefetch_hits == 1, "one demand hit on a prefetched slot");
    expect(g.cache.state().validate().empty(), g.cache.state().validate().c_str());
}

static void cache_no_self_eviction() {
    fixture f(1, 2, 1, 8);
    expect(prepare(f, 0, {0, 1})[0] == 0, "fill the cache region");
    std::vector<int32_t> slots = prepare(f, 0, {1, 2});
    expect(slots.size() == 2 && slots[0] == 1 && slots[1] == 0, "expert 1 hits, expert 2 misses");
    expect(f.cache.state().find(0, 1) == 1, "the miss did not evict the pair the call needs");
    expect(f.cache.state().find(0, 0) == -1, "the miss evicted the pair the call does not need");
    expect(f.cache.state().find(0, 2) == 0, "the miss is resident");
    expect(f.cache.state().validate().empty(), f.cache.state().validate().c_str());
}

static void cache_prefetch_accounting() {
    fixture f(1, 2, 2, 9);
    expect(prepare(f, 0, {0, 1})[0] == 0, "fill the cache region");
    const int reads = f.pack.reader_calls;
    const int sinks = f.pack.sink_calls;
    const int32_t resident_ids[] = {0, 0};
    expect(f.cache.prefetch(0, resident_ids, 2) == 0, "a resident prediction needs no read");
    expect(f.pack.reader_calls == reads && f.pack.sink_calls == sinks, "a resident prediction is skipped");

    const int32_t predicted[] = {4, 5};
    expect(f.cache.prefetch(0, predicted, 2) == 2, "two predictions are staged");
    expect(f.cache.state().find(0, 4) == 2 && f.cache.state().find(0, 5) == 3,
            "a prefetch installs after the cache region");
    expect(f.pack.holds(0, 2, 4) && f.pack.holds(0, 3, 5), "the prefetch uploads its records");
    expect(f.cache.stats().prefetch_reads == 2, "two prefetch reads");
    expect(f.pack.reader_calls == reads + 1, "the predictions share one read pass");
    expect(f.cache.changed_slots().size() == 2, "a prefetch does not touch the changed list of prepare");

    std::vector<int32_t> slots = prepare(f, 0, {4});
    expect(slots.size() == 1 && slots[0] == 2, "the prefetched pair answers its slot");
    expect(f.cache.stats().prefetch_hits == 1, "the hit on the prefetch slot is counted");
    expect(f.cache.state().find(0, 0) == 0 && f.cache.state().find(0, 1) == 1,
            "the prefetch hit disturbs no demand record");

    const int32_t more[] = {6, 7, 8};
    expect(f.cache.prefetch(0, more, 3) == 2, "only the predictions that fit are staged");
    expect(f.cache.state().find(0, 6) == 3 && f.cache.state().find(0, 7) == 2,
            "the prefetch region holds the new predictions");
    expect(f.cache.state().find(0, 8) == -1, "the prediction that does not fit is dropped");
    expect(f.cache.stats().prefetch_reads == 4, "four prefetch reads in total");
    expect(f.cache.stats().evictions == 2, "the two older predictions were replaced");

    slots = prepare(f, 0, {2, 3});
    expect(slots.size() == 2 && slots[0] == 0 && slots[1] == 1, "the demand replaces cache slots");
    expect(f.cache.state().find(0, 6) == 3 && f.cache.state().find(0, 7) == 2,
            "a demand never disturbs a prefetch slot");
    expect(f.cache.state().validate().empty(), f.cache.state().validate().c_str());
}

static void cache_survives_steps() {
    fixture f(1, 2, 1, 8);
    expect(prepare(f, 0, {0, 1})[0] == 0, "install a pair in a first step");
    const int reads = f.pack.reader_calls;

    f.cache.begin_step();
    expect(f.cache.step_stats().calls == 0 && f.cache.step_stats().hits == 0, "a step starts empty");
    expect(prepare(f, 0, {0, 1})[0] == 0, "the next step hits the same pairs");
    expect(f.pack.reader_calls == reads, "the next step reads nothing");
    expect(f.cache.stats().hits == 2, "the residency survived the step");
    expect(f.cache.step_stats().calls == 1 && f.cache.step_stats().hits == 2, "the step counters see the hits");
    expect(f.cache.state().find(0, 0) == 0 && f.cache.state().find(0, 1) == 1, "the slots did not move");

    f.cache.begin_step();
    expect(prepare(f, 0, {0, 1})[0] == 0, "a third step hits too");
    expect(f.cache.stats().hits == 4, "the cumulative counter keeps the hits");
    expect(f.cache.step_stats().hits == 2, "the step counter restarts");
    expect(f.cache.state().validate().empty(), f.cache.state().validate().c_str());
}

static void cache_reader_failure() {
    fixture f(1, 2, 1, 8);
    expect(prepare(f, 0, {0, 1})[0] == 0, "install a pair");
    f.pack.reader_fail = true;
    expect(prepare_throws(f, 0, {2}), "a failed read throws");
    f.pack.reader_fail = false;
    expect(f.cache.state().find(0, 0) == 0 && f.cache.state().find(0, 1) == 1,
            "a failed read changes no slot");
    expect(f.cache.changed_slots().empty(), "a failed read changed no slot");
    expect(f.cache.stats().misses == 2, "a failed read is no install");
    expect(prepare(f, 0, {2})[0] == 0, "the cache serves after a failed read");
    expect(f.cache.state().find(0, 2) == 0, "the retry installed the pair");
    expect(f.cache.state().validate().empty(), f.cache.state().validate().c_str());
}

static void cache_sink_failure() {
    fixture f(1, 2, 1, 8);
    expect(prepare(f, 0, {0})[0] == 0, "install a pair");
    f.pack.sink_fail = true;
    expect(prepare_throws(f, 0, {1}), "a failed upload throws");
    f.pack.sink_fail = false;
    expect(f.cache.state().find(0, 0) == 0 && f.cache.state().find(0, 1) == -1,
            "a failed upload changes no slot of the map");
    expect(f.pack.holds(0, 0, 0), "a failed upload leaves the old record");
    expect(f.cache.changed_slots().empty(), "a failed upload changed no slot");
    expect(prepare(f, 0, {1})[0] == 1, "the cache serves after a failed upload");
    expect(f.cache.state().validate().empty(), f.cache.state().validate().c_str());
}

static void cache_prefetch_failures() {
    fixture f(1, 2, 1, 8);
    expect(prepare(f, 0, {0})[0] == 0, "install a cache pair");
    const int32_t predicted[] = {4};
    f.pack.reader_fail = true;
    expect(f.cache.prefetch(0, predicted, 1) == 0, "a failed prefetch read is dropped");
    f.pack.reader_fail = false;
    expect(f.cache.state().find(0, 4) == -1, "a dropped prefetch installs nothing");

    expect(f.cache.prefetch(0, predicted, 1) == 1, "the next prefetch reads");
    expect(f.cache.state().find(0, 4) == 2, "the prefetch took a prefetch slot");
    const int32_t next[] = {5};
    f.pack.sink_fail = true;
    expect(call_throws([&] { f.cache.prefetch(0, next, 1); }), "a failed prefetch upload throws");
    f.pack.sink_fail = false;
    expect(f.cache.state().find(0, 4) == 2 && f.cache.state().find(0, 5) == -1,
            "a failed prefetch upload changes no slot");
    expect(f.cache.prefetch(0, next, 1) == 1, "the cache serves after a failed prefetch upload");
    expect(f.cache.state().find(0, 5) == 2, "the mixed-up prefetch slot now holds expert 5");
    expect(f.cache.state().validate().empty(), f.cache.state().validate().c_str());
}

static void cache_misuse() {
    llama_moe_slot_cache bare(1, 2, 0, 8);
    bare.prepare(0, nullptr, nullptr, 0);
    expect(bare.prefetch(0, nullptr, 0) == 0, "an empty call needs no reader and no sink");

    fixture f(1, 2, 1, 8);
    expect(prepare_throws(f, 0, {8}), "an expert outside the state throws");
    expect(prepare_throws(f, 1, {0}), "a layer outside the state throws");
    const int32_t bad[] = {9};
    expect(call_throws([&] { f.cache.prefetch(0, bad, 1); }), "a prefetch of an unknown expert throws");

    std::vector<int32_t> same{0};
    expect(call_throws([&] { f.cache.prepare(0, same.data(), same.data(), 1); }),
            "an output that overlaps the input throws");
    expect(f.cache.state().validate().empty(), f.cache.state().validate().c_str());
}

int main() {
    cache_miss_then_hit();
    cache_eviction();
    cache_per_layer_isolation();
    cache_call_protects_needed();
    cache_rejects_a_wider_call();
    cache_no_self_eviction();
    cache_prefetch_accounting();
    cache_survives_steps();
    cache_reader_failure();
    cache_sink_failure();
    cache_prefetch_failures();
    cache_misuse();

    if (n_fail == 0) {
        std::printf("test-moe-slot-cache: all checks passed\n");
        return 0;
    }
    std::printf("test-moe-slot-cache: %d check(s) failed\n", n_fail);
    return n_fail;
}
