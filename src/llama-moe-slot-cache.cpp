#include "llama-moe-slot-cache.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

// Closes the manager call on every exit path, including an exception from the
// reader or the sink.
class open_call {
public:
    explicit open_call(llama_moe_slot_manager & manager) : manager_(manager) {}

    ~open_call() {
        if (open_) {
            manager_.end();
        }
    }

    void arm() { open_ = true; }

    void close() {
        if (open_) {
            open_ = false;
            manager_.end();
        }
    }

private:
    llama_moe_slot_manager & manager_;
    bool open_ = false;
};

} // namespace

llama_moe_slot_cache::llama_moe_slot_cache(int32_t n_layer, int32_t cache_slots, int32_t prefetch_slots, int32_t n_expert) :
        state_(n_layer, cache_slots, prefetch_slots, n_expert),
        assign_((size_t) n_expert, -1),
        seen_((size_t) n_expert, -1) {
    managers_.reserve((size_t) n_layer);
    for (int32_t layer = 0; layer < n_layer; ++layer) {
        managers_.push_back(std::make_unique<llama_moe_slot_manager>(state_, layer));
    }
}

void llama_moe_slot_cache::set_reader(llama_moe_slot_reader reader) {
    reader_ = std::move(reader);
}

void llama_moe_slot_cache::set_sink(llama_moe_slot_sink sink) {
    sink_ = std::move(sink);
}

void llama_moe_slot_cache::begin_step() {
    step_ = llama_moe_slot_cache_stats{};
}

void llama_moe_slot_cache::check_layer(int32_t layer) const {
    if (layer < 0 || layer >= state_.n_layer()) {
        throw std::out_of_range("external MoE slot cache layer is out of range");
    }
}

const llama_moe_slot_manager & llama_moe_slot_cache::manager(int32_t layer) const {
    check_layer(layer);
    return *managers_[(size_t) layer];
}

void llama_moe_slot_cache::prepare(int32_t layer, const int32_t * input, int32_t * output, size_t count) {
    if ((!input && count) || (!output && count) || count > std::numeric_limits<size_t>::max() / sizeof(int32_t)) {
        throw std::invalid_argument("invalid external MoE demand buffer");
    }
    const size_t bytes = count * sizeof(int32_t);
    const uintptr_t src = reinterpret_cast<uintptr_t>(input);
    const uintptr_t dst = reinterpret_cast<uintptr_t>(output);
    if (count && (src >= dst ? src - dst < bytes : dst - src < bytes)) {
        throw std::invalid_argument("external MoE demand output overlaps the original route IDs");
    }
    check_layer(layer);
    if (count == 0) {
        return;
    }
    if (!reader_) {
        throw std::logic_error("external MoE slot cache has no reader");
    }
    if (!sink_) {
        throw std::logic_error("external MoE slot cache has no sink");
    }

    // one read per pair, in the order the call first needs it
    std::fill(assign_.begin(), assign_.end(), -1);
    std::fill(seen_.begin(), seen_.end(), -1);
    std::vector<int32_t> unique;
    unique.reserve(std::min(count, (size_t) state_.n_expert()));
    for (size_t index = 0; index < count; ++index) {
        const int32_t expert = input[index];
        if (expert < 0 || expert >= state_.n_expert()) {
            throw std::out_of_range("external MoE demand expert ID is out of range");
        }
        if (seen_[(size_t) expert] >= 0) {
            continue;
        }
        seen_[(size_t) expert] = 1;
        unique.push_back(expert);
    }

    llama_moe_slot_manager & slot_manager = *managers_[(size_t) layer];
    std::vector<int32_t> miss;
    std::vector<int32_t> target;
    std::vector<int32_t> victim;
    miss.reserve(unique.size());
    target.reserve(unique.size());
    victim.reserve(unique.size());
    changed_.clear();

    size_t read_bytes = 0;
    {
        open_call call(slot_manager);
        if (!slot_manager.begin(llama_moe_slot_manager::use::demand, unique.data(), unique.size())) {
            ++stats_.rejected;
            ++step_.rejected;
            throw std::runtime_error("external MoE layer " + std::to_string(layer) + " selects " +
                    std::to_string(unique.size()) + " experts but its window cannot serve them");
        }
        call.arm();

        for (const int32_t expert : unique) {
            llama_moe_slot_manager::choice choice;
            if (!slot_manager.pick(expert, choice)) {
                ++stats_.rejected;
                ++step_.rejected;
                throw std::runtime_error("external MoE slot manager ran out of slots for layer " +
                        std::to_string(layer));
            }
            assign_[(size_t) expert] = choice.slot;
            if (choice.hit) {
                ++stats_.hits;
                ++step_.hits;
                if (choice.prefetch_slot) {
                    ++stats_.prefetch_hits;
                    ++step_.prefetch_hits;
                }
                continue;
            }
            miss.push_back(expert);
            target.push_back(choice.slot);
            victim.push_back(choice.victim_expert);
        }

        ++stats_.calls;
        ++step_.calls;
        stats_.union_max = std::max(stats_.union_max, unique.size());

        if (miss.empty()) {
            ++stats_.unchanged;
            ++step_.unchanged;
        } else {
            std::vector<std::vector<uint8_t>> records;
            if (!reader_(layer, miss, records) || records.size() != miss.size()) {
                throw std::runtime_error("failed to read external MoE expert records of layer " +
                        std::to_string(layer));
            }
            for (size_t index = 0; index < miss.size(); ++index) {
                read_bytes += records[index].size();
            }
            // hand every record to the window before the residency map follows
            // it, so a failed install leaves no slot mapped to a record it lacks
            for (size_t index = 0; index < miss.size(); ++index) {
                if (!sink_(layer, target[index], miss[index], records[index])) {
                    throw std::runtime_error("failed to install an external MoE expert record of layer " +
                            std::to_string(layer));
                }
            }
            for (size_t index = 0; index < miss.size(); ++index) {
                const int32_t slot = target[index];
                if (victim[index] >= 0) {
                    state_.evict(layer, slot);
                    ++stats_.evictions;
                    ++step_.evictions;
                }
                if (!state_.install(layer, slot, miss[index])) {
                    throw std::logic_error("external MoE slot cache install disagrees with its plan");
                }
                slot_manager.installed(slot);
                changed_.push_back(slot);
            }
            stats_.misses += miss.size();
            step_.misses += miss.size();
            stats_.bytes_read += read_bytes;
            step_.bytes_read += read_bytes;
        }
        call.close();
    }

    for (size_t index = 0; index < count; ++index) {
        output[index] = assign_[(size_t) input[index]];
    }
}

size_t llama_moe_slot_cache::prefetch(int32_t layer, const int32_t * experts, size_t count) {
    if (!experts && count) {
        throw std::invalid_argument("invalid external MoE prefetch buffer");
    }
    check_layer(layer);
    if (count == 0) {
        return 0;
    }
    if (!reader_) {
        throw std::logic_error("external MoE slot cache has no reader");
    }
    if (!sink_) {
        throw std::logic_error("external MoE slot cache has no sink");
    }

    std::fill(seen_.begin(), seen_.end(), -1);
    std::vector<int32_t> unique;
    unique.reserve(std::min(count, (size_t) state_.n_expert()));
    for (size_t index = 0; index < count; ++index) {
        const int32_t expert = experts[index];
        if (expert < 0 || expert >= state_.n_expert()) {
            throw std::out_of_range("external MoE prefetch expert ID is out of range");
        }
        if (seen_[(size_t) expert] >= 0) {
            continue;
        }
        seen_[(size_t) expert] = 1;
        if (state_.find(layer, expert) >= 0) {
            continue; // already resident, nothing to stage
        }
        unique.push_back(expert);
    }
    if (unique.empty()) {
        return 0;
    }

    llama_moe_slot_manager & slot_manager = *managers_[(size_t) layer];
    std::vector<int32_t> miss;
    std::vector<int32_t> target;
    std::vector<int32_t> victim;
    miss.reserve(unique.size());
    target.reserve(unique.size());
    victim.reserve(unique.size());
    size_t installed = 0;
    size_t read_bytes = 0;
    {
        open_call call(slot_manager);
        if (!slot_manager.begin(llama_moe_slot_manager::use::prefetch, unique.data(), unique.size())) {
            return 0;
        }
        call.arm();

        for (const int32_t expert : unique) {
            llama_moe_slot_manager::choice choice;
            if (!slot_manager.pick(expert, choice)) {
                break; // the prefetch slots are full, drop the rest of the prediction
            }
            if (choice.hit) {
                continue;
            }
            miss.push_back(expert);
            target.push_back(choice.slot);
            victim.push_back(choice.victim_expert);
        }
        if (miss.empty()) {
            call.close();
            return 0;
        }

        std::vector<std::vector<uint8_t>> records;
        if (!reader_(layer, miss, records) || records.size() != miss.size()) {
            call.close();
            return 0; // a speculative read may fail, the window just does not get it
        }
        for (size_t index = 0; index < miss.size(); ++index) {
            read_bytes += records[index].size();
        }
        for (size_t index = 0; index < miss.size(); ++index) {
            if (!sink_(layer, target[index], miss[index], records[index])) {
                throw std::runtime_error("failed to install a prefetched external MoE expert record");
            }
        }
        for (size_t index = 0; index < miss.size(); ++index) {
            const int32_t slot = target[index];
            if (victim[index] >= 0) {
                state_.evict(layer, slot);
                ++stats_.evictions;
                ++step_.evictions;
            }
            if (!state_.install(layer, slot, miss[index])) {
                throw std::logic_error("external MoE slot cache prefetch disagrees with its plan");
            }
            slot_manager.installed(slot);
            ++installed;
        }
        stats_.prefetch_reads += installed;
        step_.prefetch_reads += installed;
        stats_.bytes_read += read_bytes;
        step_.bytes_read += read_bytes;
        call.close();
    }
    return installed;
}
