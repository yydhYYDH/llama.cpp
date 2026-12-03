#pragma once

// Ordering and budget for external MoE expert record reads. Pure host policy:
// it decides which read may start now, the caller runs the read itself. It
// starts no thread and calls no IO.
//
// The gate is independent of the layer, bank and slot locks: no method takes
// one, and no method calls back into one. A caller must release such a lock
// before it enters the gate, and must release its permit before it takes one:
// an admitted read can block behind the other admitted reads, so holding a lock
// across the gate would stall every reader that needs the same lock. An
// admitted read is never interrupted; the holder keeps the slot until its
// permit is released.
//
// One request is one (layer, expert) record of one slot generation, given by
// `key`. The binding and the generation move with the slot, so a lookahead
// request queued before a refill can never be promoted for the new owner.
//
// A request is demand or prefetch. A prefetch whose record the layer being
// computed needs is foreground, like demand; every other prefetch is
// background. While both classes wait, a background request gets one grant per
// `capacity` foreground grants, so a demand read waits for at most the one
// prefetch read already in flight and never for a queue of them.
//
// `begin_needed` publishes the records the current layer needs. A queued
// prefetch for exactly one of those records is promoted to foreground for the
// length of the scope. When the scope ends, a promoted request that has not
// been granted yet goes back to the background queue at its original order, so
// an abandoned lookahead stops competing for the flash.
//
// `close` cancels every queued request and makes later ones fail with
// io_admission_cancelled. Call it after the producers have joined on a normal
// shutdown, or first on an abort: queued owners wake and fail outside this gate.

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace llama_moe {

class io_admission_cancelled : public std::runtime_error {
public:
    io_admission_cancelled() : std::runtime_error("expert IO admission closed") {}
};

class io_admission {
public:
    struct key {
        int32_t layer = -1;
        int32_t expert = -1;
        uint64_t binding = 0;
        uint64_t generation = 0;
    };

    enum class origin { demand, prefetch };
    enum class priority { background, demand, needed_prefetch };
    enum class action { wait, grant, release, cancel, boost, needed_begin, needed_end };

    // Diagnostic callback only, emitted under the admission mutex. The observer
    // must be noexcept and nonblocking, and must not call this gate.
    struct observation {
        action event;
        key request;
        origin source;
        priority category;
        uint64_t sequence;
        uint32_t active;
        uint32_t waiting;
        uint32_t capacity;
        const void * payload;
    };

    // A plain function pointer, not std::function, so the gate allocates
    // nothing when it is built without an observer.
    using observer = void (*)(void *, const observation &);

    struct statistics {
        uint64_t grants = 0;
        uint64_t releases = 0;
        uint64_t cancelled = 0;
        uint64_t boosted = 0;
        uint64_t demand_grants = 0;
        uint64_t needed_grants = 0;
        uint64_t background_grants = 0;
        uint32_t active = 0;
        uint32_t waiting = 0;
        uint32_t peak = 0;
        bool closed = false;
    };

private:
    struct waiter {
        key request;
        origin source;
        priority category;
        uint64_t sequence;
        const void * payload;
        waiter * previous = nullptr;
        waiter * next = nullptr;
        bool foreground = false;
        bool queued = false;
        bool granted = false;
        bool cancelled = false;
    };

    struct fifo {
        waiter * first = nullptr;
        waiter * last = nullptr;
    };

    std::mutex mutex;
    std::condition_variable changed;
    // concurrent read slots, and the period of the background budget
    const uint32_t limit;
    observer observe;
    void * observer_context;
    statistics stats;
    uint64_t next_sequence = 0;
    uint32_t foreground_streak = 0;
    fifo foreground;
    fifo background;
    // generation of each expert that a needed scope currently covers, 0 when
    // no scope covers it
    std::vector<uint64_t> needed_generations;
    // experts whose entry above is set, so a scope end clears only those
    std::vector<int32_t> needed_ids;
    size_t needed_count = 0;
    int32_t needed_layer = -1;
    uint64_t needed_binding = 0;
    bool needed_active = false;
    const void * needed_payload = nullptr;

    void emit(action event, const waiter & w) noexcept {
        if (observe) {
            observe(observer_context, {event, w.request, w.source, w.category, w.sequence,
                stats.active, stats.waiting, limit, w.payload});
        }
    }

    void emit_scope(action event) noexcept {
        if (observe) {
            observe(observer_context, {event, {needed_layer, -1, needed_binding, 0}, origin::demand,
                priority::demand, 0, stats.active, stats.waiting, limit, needed_payload});
        }
    }

    bool needed(const key & request) const {
        return needed_active && request.layer == needed_layer && request.binding == needed_binding &&
            request.expert >= 0 && (size_t) request.expert < needed_generations.size() &&
            request.generation != 0 && needed_generations[(size_t) request.expert] == request.generation;
    }

    fifo & queue_of(waiter & w) noexcept { return w.foreground ? foreground : background; }

    static void remove(fifo & queue, waiter & w) noexcept {
        if (w.previous) {
            w.previous->next = w.next;
        } else {
            queue.first = w.next;
        }
        if (w.next) {
            w.next->previous = w.previous;
        } else {
            queue.last = w.previous;
        }
        w.previous = w.next = nullptr;
        w.queued = false;
    }

    static void append(fifo & queue, waiter & w) noexcept {
        w.previous = queue.last;
        w.next = nullptr;
        w.queued = true;
        if (queue.last) {
            queue.last->next = &w;
        } else {
            queue.first = &w;
        }
        queue.last = &w;
    }

    // A promotion or demotion keeps the original sequence, so the wait time of
    // a request does not depend on how often its class changed. The walk is
    // bounded by the waiting callers, never by the number of experts.
    static void ordered_insert(fifo & queue, waiter & w) noexcept {
        waiter * at = queue.last;
        while (at && at->sequence > w.sequence) {
            at = at->previous;
        }
        if (!at) {
            w.previous = nullptr;
            w.next = queue.first;
            if (queue.first) {
                queue.first->previous = &w;
            } else {
                queue.last = &w;
            }
            queue.first = &w;
        } else {
            w.previous = at;
            w.next = at->next;
            if (at->next) {
                at->next->previous = &w;
            } else {
                queue.last = &w;
            }
            at->next = &w;
        }
        w.queued = true;
    }

    void dispatch() noexcept {
        while (!stats.closed && stats.active < limit && (foreground.first || background.first)) {
            // While both classes have work, a foreground grant counts towards
            // the streak and a background grant resets it, so no `limit`
            // foreground grants pass without one background grant.
            const bool high = foreground.first && (!background.first || foreground_streak < limit);
            fifo & queue = high ? foreground : background;
            waiter & w = *queue.first;
            if (high && background.first) {
                ++foreground_streak;
            } else {
                foreground_streak = 0;
            }
            remove(queue, w);
            --stats.waiting;
            w.granted = true;
            ++stats.active;
            ++stats.grants;
            stats.peak = std::max(stats.peak, stats.active);
            if (w.category == priority::demand) {
                ++stats.demand_grants;
            } else if (w.category == priority::needed_prefetch) {
                ++stats.needed_grants;
            } else {
                ++stats.background_grants;
            }
            emit(action::grant, w);
        }
        changed.notify_all();
    }

    void release(const key & request, origin source, priority category, uint64_t sequence, const void * payload) noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        --stats.active;
        ++stats.releases;
        const waiter w{request, source, category, sequence, payload};
        emit(action::release, w);
        dispatch();
    }

    void end_needed() noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        emit_scope(action::needed_end);
        for (waiter * w = foreground.first; w;) {
            waiter * next = w->next;
            if (w->source == origin::prefetch) {
                remove(foreground, *w);
                w->foreground = false;
                w->category = priority::background;
                ordered_insert(background, *w);
            }
            w = next;
        }
        while (needed_count) {
            needed_generations[(size_t) needed_ids[--needed_count]] = 0;
        }
        needed_active = false;
        needed_layer = -1;
        needed_binding = 0;
        needed_payload = nullptr;
        dispatch();
    }

public:
    // Holds one of the `capacity` read slots until it is destroyed or reset.
    // Release it before taking a lock that another admitted reader may need.
    class permit {
        friend class io_admission;
        io_admission * gate = nullptr;
        key request;
        origin source = origin::demand;
        priority category = priority::demand;
        uint64_t sequence = 0;
        const void * payload = nullptr;
        permit(io_admission & owner, const waiter & w) noexcept : gate(&owner), request(w.request),
            source(w.source), category(w.category), sequence(w.sequence), payload(w.payload) {}

    public:
        permit() = default;
        permit(const permit &) = delete;
        permit & operator=(const permit &) = delete;
        permit(permit && other) noexcept : gate(std::exchange(other.gate, nullptr)), request(other.request),
            source(other.source), category(other.category), sequence(other.sequence), payload(other.payload) {}
        permit & operator=(permit && other) noexcept {
            if (this != &other) {
                reset();
                gate = std::exchange(other.gate, nullptr);
                request = other.request;
                source = other.source;
                category = other.category;
                sequence = other.sequence;
                payload = other.payload;
            }
            return *this;
        }
        ~permit() { reset(); }
        void reset() noexcept {
            if (gate) {
                io_admission * owner = std::exchange(gate, nullptr);
                owner->release(request, source, category, sequence, payload);
            }
        }
    };

    // Covers the records of the layer being computed. Destroying it demotes the
    // promoted prefetches that were never granted.
    class needed_scope {
        friend class io_admission;
        io_admission * gate = nullptr;
        explicit needed_scope(io_admission & owner) noexcept : gate(&owner) {}
    public:
        needed_scope() = default;
        needed_scope(const needed_scope &) = delete;
        needed_scope & operator=(const needed_scope &) = delete;
        needed_scope(needed_scope && other) noexcept : gate(std::exchange(other.gate, nullptr)) {}
        needed_scope & operator=(needed_scope && other) noexcept {
            if (this != &other) {
                reset();
                gate = std::exchange(other.gate, nullptr);
            }
            return *this;
        }
        ~needed_scope() { reset(); }
        void reset() noexcept {
            if (gate) {
                std::exchange(gate, nullptr)->end_needed();
            }
        }
    };

    // capacity is the depth of the flash queue, in concurrent reads; it is also
    // the number of foreground grants that one background grant waits behind.
    io_admission(uint32_t capacity, size_t experts, observer callback = nullptr, void * context = nullptr) :
        limit(capacity), observe(callback), observer_context(context),
        needed_generations(experts, 0), needed_ids(experts) {
        if (!capacity || capacity > 64 || !experts) {
            throw std::invalid_argument("invalid expert IO admission dimensions");
        }
    }
    io_admission(const io_admission &) = delete;
    io_admission & operator=(const io_admission &) = delete;

    // Blocks until a read slot is free. Throws io_admission_cancelled when the
    // gate closes while this request waits.
    permit acquire(key request, origin source, const void * payload = nullptr) {
        std::unique_lock<std::mutex> lock(mutex);
        const priority category = source == origin::demand ? priority::demand :
            needed(request) ? priority::needed_prefetch : priority::background;
        waiter w{request, source, category, ++next_sequence, payload};
        w.foreground = category != priority::background;
        fifo & queue = queue_of(w);
        append(queue, w);
        ++stats.waiting;
        emit(action::wait, w);
        if (stats.closed) {
            remove(queue, w);
            --stats.waiting;
            ++stats.cancelled;
            emit(action::cancel, w);
            throw io_admission_cancelled();
        }
        dispatch();
        try {
            changed.wait(lock, [&] { return w.granted || w.cancelled; });
        } catch (...) {
            // The caller was interrupted while queued or just granted: give
            // the slot back before the exception leaves this gate.
            if (w.queued) {
                remove(queue_of(w), w);
                --stats.waiting;
            }
            if (w.granted) {
                --stats.active;
                ++stats.releases;
                emit(action::release, w);
            } else if (!w.cancelled) {
                ++stats.cancelled;
                emit(action::cancel, w);
            }
            dispatch();
            throw;
        }
        if (w.cancelled) {
            throw io_admission_cancelled();
        }
        return permit(*this, w);
    }

    // All requests are validated before any state is published, so a rejected
    // call leaves no scope behind.
    needed_scope begin_needed(const key * requests, size_t count, const void * payload = nullptr) {
        std::lock_guard<std::mutex> lock(mutex);
        if (stats.closed) {
            throw io_admission_cancelled();
        }
        if (needed_active || count > needed_generations.size()) {
            throw std::logic_error("overlapping expert IO needed scopes");
        }
        for (size_t i = 0; i < count; ++i) {
            if (requests[i].expert < 0 || (size_t) requests[i].expert >= needed_generations.size() ||
                    !requests[i].generation || requests[i].layer != requests[0].layer ||
                    requests[i].binding != requests[0].binding) {
                throw std::invalid_argument("invalid expert IO needed ticket");
            }
        }
        needed_active = true;
        needed_payload = payload;
        if (count) {
            needed_layer = requests[0].layer;
            needed_binding = requests[0].binding;
        }
        for (size_t i = 0; i < count; ++i) {
            const key & request = requests[i];
            if (!needed_generations[(size_t) request.expert]) {
                needed_ids[needed_count++] = request.expert;
            }
            needed_generations[(size_t) request.expert] = request.generation;
        }
        emit_scope(action::needed_begin);
        for (waiter * w = background.first; w;) {
            waiter * next = w->next;
            if (needed(w->request)) {
                remove(background, *w);
                w->foreground = true;
                w->category = priority::needed_prefetch;
                ordered_insert(foreground, *w);
                ++stats.boosted;
                emit(action::boost, *w);
            }
            w = next;
        }
        dispatch();
        return needed_scope(*this);
    }

    // Cancel every queued request and refuse new ones. An admitted read keeps
    // its permit and releases it normally.
    void close() noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        stats.closed = true;
        for (fifo * queue : { &foreground, &background }) {
            while (queue->first) {
                waiter & w = *queue->first;
                remove(*queue, w);
                --stats.waiting;
                w.cancelled = true;
                ++stats.cancelled;
                emit(action::cancel, w);
            }
        }
        changed.notify_all();
    }

    statistics snapshot() {
        std::lock_guard<std::mutex> lock(mutex);
        return stats;
    }
};

} // namespace llama_moe
