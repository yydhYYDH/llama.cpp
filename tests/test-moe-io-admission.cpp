#include "../src/llama-moe-io-admission.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using admission = llama_moe::io_admission;

static int n_fail = 0;

static void expect(bool cond, const char * what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++n_fail;
    }
}

template <class error, class body>
static void expect_throw(body && fn, const char * what) {
    bool threw = false;
    try {
        fn();
    } catch (const error &) {
        threw = true;
    }
    expect(threw, what);
}

static admission::key make_key(int32_t expert, uint64_t generation = 1, int32_t layer = 0, uint64_t binding = 1) {
    return {layer, expert, binding, generation};
}

// Holds a granted permit until the test opens it, so the test controls when a
// slot frees and the grant order stops depending on thread scheduling.
struct latch {
    std::mutex mutex;
    std::condition_variable cv;
    bool open = false;

    void open_latch() {
        std::lock_guard<std::mutex> lock(mutex);
        open = true;
        cv.notify_all();
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return open; });
    }
};

// Records the diagnostic events of the gate. The gate holds its own mutex while
// it calls the observer, so the observer copies into a fixed buffer and never
// allocates.
struct probe {
    static void observe(void * self, const admission::observation & event) noexcept {
        auto & p = *static_cast<probe *>(self);
        std::lock_guard<std::mutex> lock(p.mutex);
        if (p.count >= p.events.size()) {
            std::printf("FAIL: probe buffer overflow\n");
            std::_Exit(1);
        }
        p.events[p.count++] = event;
        p.cv.notify_all();
    }

    size_t size() {
        std::lock_guard<std::mutex> lock(mutex);
        return count;
    }

    size_t total(admission::action action) {
        std::lock_guard<std::mutex> lock(mutex);
        return count_events(action);
    }

    void until(admission::action action, size_t n, const char * what) {
        std::unique_lock<std::mutex> lock(mutex);
        if (!cv.wait_for(lock, std::chrono::seconds(10), [&] { return count_events(action) >= n; })) {
            std::printf("FAIL: timeout waiting for %s\n", what);
            std::_Exit(1);
        }
    }

    // grants from `base` onwards, in the order the gate emitted them
    std::vector<admission::observation> grants_after(size_t base) {
        std::lock_guard<std::mutex> lock(mutex);
        std::vector<admission::observation> out;
        for (size_t i = base; i < count; ++i) {
            if (events[i].event == admission::action::grant) {
                out.push_back(events[i]);
            }
        }
        return out;
    }

private:
    size_t count_events(admission::action action) const {
        size_t n = 0;
        for (size_t i = 0; i < count; ++i) {
            n += events[i].event == action ? 1 : 0;
        }
        return n;
    }

    std::mutex mutex;
    std::condition_variable cv;
    std::array<admission::observation, 4096> events{};
    size_t count = 0;
};

static void balanced(admission & gate) {
    const auto s = gate.snapshot();
    expect(s.active == 0 && s.waiting == 0, "the gate holds no request");
    expect(s.grants == s.releases, "every granted read is released");
}

// The gate never admits more reads than its capacity, and every waiter finishes.
static void capacity_bounds_concurrent_reads() {
    probe p;
    admission gate(8, 32, probe::observe, &p);
    latch release;
    std::vector<std::thread> workers;
    for (int i = 0; i < 16; ++i) {
        workers.emplace_back([&, i] {
            auto permit = gate.acquire(make_key(i), i % 2 ? admission::origin::prefetch : admission::origin::demand);
            release.wait();
        });
    }
    p.until(admission::action::wait, 16, "16 queued requests");
    p.until(admission::action::grant, 8, "8 admitted requests");
    {
        const auto s = gate.snapshot();
        expect(s.active == 8 && s.waiting == 8, "capacity bounds the concurrent reads");
        expect(s.peak == 8, "the peak equals the capacity");
    }
    release.open_latch();
    for (auto & worker : workers) {
        worker.join();
    }
    balanced(gate);
}

// A demand read queued behind twelve prefetches is admitted after at most one
// prefetch read, never after the whole background queue.
static void demand_overtakes_saturated_background() {
    probe p;
    admission gate(1, 32, probe::observe, &p);
    latch release;
    auto blocker = gate.acquire(make_key(0), admission::origin::demand);
    std::vector<std::thread> background;
    for (int i = 0; i < 12; ++i) {
        background.emplace_back([&, i] {
            auto permit = gate.acquire(make_key(10 + i), admission::origin::prefetch);
            release.wait();
        });
        // queue one prefetch at a time, so the FIFO order of this test is fixed
        p.until(admission::action::wait, 2 + i, "background requests queue in order");
    }
    std::vector<std::thread> foreground;
    for (int i = 0; i < 4; ++i) {
        foreground.emplace_back([&, i] {
            auto permit = gate.acquire(make_key(100 + i), admission::origin::demand);
            release.wait();
        });
        p.until(admission::action::wait, 14 + i, "demand requests queue in order");
    }

    const size_t base = p.size();
    const size_t grants_before = p.total(admission::action::grant);
    blocker.reset();
    p.until(admission::action::grant, grants_before + 1, "the first demand read");
    {
        const auto first = p.grants_after(base);
        expect(first.size() == 1 && first[0].request.expert == 100,
                "a demand read is admitted before the queued prefetches");
    }
    release.open_latch();
    for (auto & worker : background) {
        worker.join();
    }
    for (auto & worker : foreground) {
        worker.join();
    }

    const auto order = p.grants_after(base);
    expect(order.size() == 16, "every request is admitted once");
    const int demand[4] = { 0, 2, 4, 6 };
    for (int i = 0; i < 4; ++i) {
        expect(order[demand[i]].request.expert == 100 + i, "each demand read follows at most one prefetch read");
    }
    const auto s = gate.snapshot();
    expect(s.demand_grants == 5 && s.background_grants == 12, "the grant classes are counted");
    balanced(gate);
}

// While demand waits, the background gets one grant per capacity foreground
// grants, so the background queue drains without taking the flash from demand.
static void background_budget_one_grant_per_capacity() {
    probe p;
    admission gate(4, 32, probe::observe, &p);
    latch release;
    std::vector<admission::permit> blockers;
    for (int i = 0; i < 4; ++i) {
        blockers.push_back(gate.acquire(make_key(i), admission::origin::demand));
    }
    std::vector<std::thread> background;
    for (int i = 0; i < 4; ++i) {
        background.emplace_back([&, i] {
            auto permit = gate.acquire(make_key(10 + i), admission::origin::prefetch);
            release.wait();
        });
        // queue one prefetch at a time, so the FIFO order of this test is fixed
        p.until(admission::action::wait, 5 + i, "background requests queue in order");
    }
    std::vector<std::thread> foreground;
    for (int i = 0; i < 8; ++i) {
        foreground.emplace_back([&, i] {
            auto permit = gate.acquire(make_key(100 + i), admission::origin::demand);
            release.wait();
        });
        p.until(admission::action::wait, 9 + i, "demand requests queue in order");
    }

    const size_t base = p.size();
    size_t grants_before = p.total(admission::action::grant);
    for (auto & blocker : blockers) {
        blocker.reset();
    }
    p.until(admission::action::grant, grants_before + 4, "four demand reads take the freed slots");
    grants_before = p.total(admission::action::grant);
    release.open_latch();
    p.until(admission::action::grant, grants_before + 8, "the remaining requests");
    for (auto & worker : background) {
        worker.join();
    }
    for (auto & worker : foreground) {
        worker.join();
    }

    const auto order = p.grants_after(base);
    expect(order.size() == 12, "every request is admitted once");
    for (int i = 0; i < 4; ++i) {
        expect(order[i].request.expert == 100 + i, "the first capacity grants go to demand");
    }
    expect(order[4].request.expert == 10, "one prefetch grant follows capacity foreground grants");
    expect(order[4].category == admission::priority::background, "that prefetch grant is a background one");
    for (int i = 0; i < 4; ++i) {
        expect(order[5 + i].request.expert == 104 + i, "demand resumes after the prefetch grant");
    }
    expect(order[9].request.expert == 11, "the next prefetch grant waits for another capacity foreground grants");
    expect(order[10].request.expert == 12 && order[11].request.expert == 13, "spare prefetch grants run after demand is admitted");
    const auto s = gate.snapshot();
    expect(s.background_grants == 4 && s.demand_grants == 12, "the background never exceeds its budget");
    balanced(gate);
}

// A prefetch queued before a needed scope is promoted when its exact ticket is
// published. A request for the same expert and slot with another generation
// keeps its background class.
static void needed_scope_promotes_queued_prefetch() {
    probe p;
    admission gate(1, 32, probe::observe, &p);
    latch release;
    auto blocker = gate.acquire(make_key(0), admission::origin::demand);
    std::thread stale([&] {
        auto permit = gate.acquire(make_key(7, 8, 2, 4), admission::origin::prefetch);
        release.wait();
    });
    std::thread wanted([&] {
        auto permit = gate.acquire(make_key(7, 9, 2, 4), admission::origin::prefetch);
        release.wait();
    });
    p.until(admission::action::wait, 3, "2 queued prefetches");

    const size_t base = p.size();
    const auto ticket = make_key(7, 9, 2, 4);
    auto scope = gate.begin_needed(&ticket, 1);
    expect(gate.snapshot().boosted == 1, "only the exact ticket is promoted");
    const size_t grants_before = p.total(admission::action::grant);
    blocker.reset();
    p.until(admission::action::grant, grants_before + 1, "the promoted prefetch");
    scope.reset();
    release.open_latch();
    stale.join();
    wanted.join();

    const auto order = p.grants_after(base);
    expect(order.size() == 2, "both prefetches are admitted");
    expect(order[0].request.expert == 7 && order[0].request.generation == 9 &&
            order[0].category == admission::priority::needed_prefetch,
            "the promoted prefetch runs first as foreground");
    expect(order[1].request.expert == 7 && order[1].request.generation == 8 &&
            order[1].category == admission::priority::background,
            "a stale generation keeps its background class");
    const auto s = gate.snapshot();
    expect(s.needed_grants == 1 && s.background_grants == 1, "the grant classes are counted");
    balanced(gate);
}

// A prefetch queued while a needed scope is open is classified foreground at
// acquire, and the same ticket is background again once the scope ends.
static void needed_scope_classifies_new_prefetch() {
    probe p;
    admission gate(1, 32, probe::observe, &p);
    latch release;
    auto blocker = gate.acquire(make_key(0), admission::origin::demand);
    const auto ticket = make_key(7, 9, 2, 4);
    auto scope = gate.begin_needed(&ticket, 1);
    std::thread needed([&] {
        auto permit = gate.acquire(ticket, admission::origin::prefetch);
        release.wait();
    });
    p.until(admission::action::wait, 2, "a prefetch queued during a needed scope");
    const size_t base_event = p.size();
    const size_t grants_before = p.total(admission::action::grant);
    blocker.reset();
    p.until(admission::action::grant, grants_before + 1, "the needed prefetch");
    scope.reset();

    const size_t waits_before = p.total(admission::action::wait);
    std::thread background([&] {
        auto permit = gate.acquire(ticket, admission::origin::prefetch);
        release.wait();
    });
    p.until(admission::action::wait, waits_before + 1, "a prefetch queued after the scope ended");
    release.open_latch();
    p.until(admission::action::grant, grants_before + 2, "the late prefetch");
    needed.join();
    background.join();

    const auto order = p.grants_after(base_event);
    expect(order.size() == 2, "both prefetches are admitted");
    expect(order[0].category == admission::priority::needed_prefetch, "the scope admits its prefetch as foreground");
    expect(order[1].category == admission::priority::background, "the released ticket is background again");
    expect(gate.snapshot().boosted == 0, "no queued request needed a promotion");
    balanced(gate);
}

// When the needed scope ends before the promoted request is granted, the
// request returns to the background queue and no longer runs ahead of demand.
static void needed_scope_end_demotes_queued_prefetch() {
    probe p;
    admission gate(1, 32, probe::observe, &p);
    latch release;
    auto blocker = gate.acquire(make_key(0), admission::origin::demand);
    std::thread prefetch([&] {
        auto permit = gate.acquire(make_key(7, 9, 2, 4), admission::origin::prefetch);
        release.wait();
    });
    p.until(admission::action::wait, 2, "a queued prefetch");

    const size_t base = p.size();
    const auto ticket = make_key(7, 9, 2, 4);
    auto scope = gate.begin_needed(&ticket, 1);
    expect(gate.snapshot().boosted == 1, "the queued prefetch is promoted");
    scope.reset();
    expect(gate.snapshot().needed_grants == 0, "an abandoned ticket grants nothing");

    std::thread demand([&] {
        auto permit = gate.acquire(make_key(300), admission::origin::demand);
        release.wait();
    });
    p.until(admission::action::wait, 3, "a demand read queued after the scope ended");
    const size_t grants_before = p.total(admission::action::grant);
    blocker.reset();
    p.until(admission::action::grant, grants_before + 1, "the demand read");
    release.open_latch();
    prefetch.join();
    demand.join();

    const auto order = p.grants_after(base);
    expect(order.size() == 2, "both requests are admitted");
    expect(order[0].request.expert == 300, "the abandoned request yields to demand");
    expect(order[1].request.expert == 7 && order[1].request.generation == 9 &&
            order[1].category == admission::priority::background,
            "the demoted request runs as background");
    const auto s = gate.snapshot();
    expect(s.needed_grants == 0 && s.background_grants == 1, "the abandoned request is never admitted as needed");
    balanced(gate);
}

// close cancels queued requests. They are never granted; a read already
// admitted keeps its slot and gives it back normally.
static void close_cancels_queued_requests() {
    probe p;
    admission gate(1, 32, probe::observe, &p);
    std::atomic<int> cancelled{0};
    std::atomic<int> admitted{0};
    auto active = gate.acquire(make_key(0), admission::origin::demand);
    std::vector<std::thread> workers;
    for (int i = 1; i <= 3; ++i) {
        workers.emplace_back([&, i] {
            const auto origin = i % 2 ? admission::origin::prefetch : admission::origin::demand;
            try {
                auto permit = gate.acquire(make_key(i), origin);
                ++admitted;
            } catch (const llama_moe::io_admission_cancelled &) {
                ++cancelled;
            }
        });
    }
    p.until(admission::action::wait, 4, "3 queued requests behind one read in flight");
    gate.close();
    for (auto & worker : workers) {
        worker.join();
    }

    expect(cancelled == 3 && admitted == 0, "close cancels every queued request");
    {
        const auto s = gate.snapshot();
        expect(s.active == 1 && s.waiting == 0, "the read in flight survives close");
        expect(s.cancelled == 3 && s.grants == 1, "a cancelled request is never granted");
        expect(s.closed, "the gate reports itself closed");
    }
    active.reset();
    {
        const auto s = gate.snapshot();
        expect(s.active == 0 && s.releases == 1, "the read in flight releases its slot normally");
    }
    expect_throw<llama_moe::io_admission_cancelled>([&] {
        auto permit = gate.acquire(make_key(9), admission::origin::demand);
    }, "a closed gate refuses new reads");
    const auto ticket = make_key(1, 1, 0, 1);
    expect_throw<llama_moe::io_admission_cancelled>([&] {
        auto scope = gate.begin_needed(&ticket, 1);
    }, "a closed gate refuses needed scopes");
    balanced(gate);
}

static void permit_move_transfers_the_slot() {
    admission gate(1, 8);
    {
        auto first = gate.acquire(make_key(1), admission::origin::demand);
        admission::permit second(std::move(first));
        admission::permit third;
        third = std::move(second);
        expect(gate.snapshot().active == 1, "a moved permit still holds its slot");
    }
    const auto s = gate.snapshot();
    expect(s.grants == 1 && s.releases == 1 && s.active == 0, "a moved permit releases exactly once");
    balanced(gate);
}

static void invalid_dimensions_and_tickets() {
    expect_throw<std::invalid_argument>([] {
        admission gate(0, 8);
    }, "a zero capacity is rejected");
    expect_throw<std::invalid_argument>([] {
        admission gate(65, 8);
    }, "a capacity above 64 is rejected");
    expect_throw<std::invalid_argument>([] {
        admission gate(1, 0);
    }, "an empty expert table is rejected");

    admission gate(1, 8);
    const auto bad_expert = make_key(9);
    expect_throw<std::invalid_argument>([&] {
        auto scope = gate.begin_needed(&bad_expert, 1);
    }, "an expert outside the table is rejected");
    const auto bad_generation = make_key(1, 0);
    expect_throw<std::invalid_argument>([&] {
        auto scope = gate.begin_needed(&bad_generation, 1);
    }, "a zero generation is rejected");
    const admission::key two_layers[2] = { make_key(1, 1, 0, 4), make_key(2, 1, 1, 4) };
    expect_throw<std::invalid_argument>([&] {
        auto scope = gate.begin_needed(two_layers, 2);
    }, "tickets of two layers are rejected");
    const admission::key two_bindings[2] = { make_key(1, 1, 0, 4), make_key(2, 1, 0, 5) };
    expect_throw<std::invalid_argument>([&] {
        auto scope = gate.begin_needed(two_bindings, 2);
    }, "tickets of two bindings are rejected");
    expect_throw<std::logic_error>([&] {
        auto scope = gate.begin_needed(&bad_expert, 9);
    }, "a scope wider than the expert table is rejected");

    {
        auto empty = gate.begin_needed(nullptr, 0);
        auto permit = gate.acquire(make_key(1), admission::origin::prefetch);
        expect(gate.snapshot().background_grants == 1, "an empty scope covers no expert");
    }
    const auto ticket = make_key(1, 1, 0, 4);
    {
        auto scope = gate.begin_needed(&ticket, 1);
        expect_throw<std::logic_error>([&] {
            auto inner = gate.begin_needed(&ticket, 1);
        }, "an overlapping needed scope is rejected");
        auto permit = gate.acquire(ticket, admission::origin::prefetch);
        expect(gate.snapshot().needed_grants == 1, "a rejected scope leaves the active one intact");
    }
    balanced(gate);
}

// The tiled bank owns the gate, and the permit covers only the record read, so
// the bank keeps its slot bookkeeping and its ownership.
static void fits_a_bank_owned_read_path() {
    struct bank {
        llama_moe::io_admission gate{1, 8};
        int records = 0;
        void read(int32_t layer, int32_t expert, admission::origin origin) {
            auto permit = gate.acquire(make_key(expert, 1, layer, 1), origin);
            ++records;
        }
    };
    bank b;
    b.read(1, 3, admission::origin::demand);
    b.read(1, 4, admission::origin::prefetch);
    const auto s = b.gate.snapshot();
    expect(b.records == 2, "the bank read path admits a demand and a prefetch read");
    expect(s.demand_grants == 1 && s.background_grants == 1, "the bank read path keeps the classes apart");
    expect(s.active == 0 && s.grants == s.releases, "the permit ends with the record read");
}

// Liveness under contention: no lost wakeup, no over-admission.
static void concurrent_stress_stays_balanced() {
    admission gate(4, 16);
    std::atomic<int> over{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < 8; ++t) {
        workers.emplace_back([&, t] {
            for (int i = 0; i < 200; ++i) {
                const auto source = (i + t) % 3 ? admission::origin::prefetch : admission::origin::demand;
                auto permit = gate.acquire(make_key((i + t) % 16, 1), source);
                if (gate.snapshot().active > 4) {
                    ++over;
                }
                std::this_thread::yield();
            }
        });
    }
    for (auto & worker : workers) {
        worker.join();
    }
    const auto s = gate.snapshot();
    expect(s.grants == 1600 && s.releases == 1600, "every read is granted and released once");
    expect(s.peak <= 4, "the peak never exceeds the capacity");
    expect(over == 0, "the capacity holds under contention");
    balanced(gate);
}

int main() {
    struct test {
        const char * name;
        void (*run)();
    };
    const test tests[] = {
        {"capacity bounds", capacity_bounds_concurrent_reads},
        {"demand overtakes saturated background", demand_overtakes_saturated_background},
        {"background budget", background_budget_one_grant_per_capacity},
        {"needed promotes queued prefetch", needed_scope_promotes_queued_prefetch},
        {"needed classifies new prefetch", needed_scope_classifies_new_prefetch},
        {"needed end demotes prefetch", needed_scope_end_demotes_queued_prefetch},
        {"close cancels queued", close_cancels_queued_requests},
        {"permit move", permit_move_transfers_the_slot},
        {"invalid arguments", invalid_dimensions_and_tickets},
        {"bank read path", fits_a_bank_owned_read_path},
        {"contention balance", concurrent_stress_stays_balanced},
    };
    for (const auto & t : tests) {
        t.run();
        std::printf("PASS %s\n", t.name);
    }
    if (n_fail == 0) {
        std::printf("test-moe-io-admission: all checks passed\n");
        return 0;
    }
    std::printf("test-moe-io-admission: %d check(s) failed\n", n_fail);
    return 1;
}
