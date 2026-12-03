#include "llama-moe-slot-state.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

void set_error(std::string & err, std::string message) {
    if (err.empty()) {
        err = std::move(message);
    }
}

} // namespace

llama_moe_slot_state::llama_moe_slot_state(int32_t n_layer, int32_t cache_slots, int32_t prefetch_slots, int32_t n_expert) {
    const int32_t window = cache_slots > std::numeric_limits<int32_t>::max() - prefetch_slots
            ? -1 : cache_slots + prefetch_slots;
    if (n_layer <= 0 || n_expert <= 0 || cache_slots <= 0 || prefetch_slots < 0 || window <= 0 ||
            (int64_t) n_layer * window > (int64_t) std::numeric_limits<int32_t>::max() ||
            (int64_t) n_layer * n_expert > (int64_t) std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("invalid external MoE slot window dimensions");
    }
    geometry_.cache    = cache_slots;
    geometry_.prefetch = prefetch_slots;
    n_layer_  = n_layer;
    n_expert_ = n_expert;
    slots_.assign((size_t) n_layer * (size_t) window, llama_moe_slot_info{});
    expert_slot_.assign((size_t) n_layer * (size_t) n_expert, -1);
}

llama_moe_slot_info & llama_moe_slot_state::at(int32_t layer, int32_t slot) {
    return slots_[slot_index(layer, slot)];
}

const llama_moe_slot_info & llama_moe_slot_state::at(int32_t layer, int32_t slot) const {
    return slots_[slot_index(layer, slot)];
}

size_t llama_moe_slot_state::slot_index(int32_t layer, int32_t slot) const {
    return (size_t) layer * (size_t) geometry_.slots() + (size_t) slot;
}

size_t llama_moe_slot_state::pair_index(int32_t layer, int32_t expert) const {
    return (size_t) layer * (size_t) n_expert_ + (size_t) expert;
}

void llama_moe_slot_state::check_slot(int32_t layer, int32_t slot) const {
    if (layer < 0 || layer >= n_layer_ || !geometry_.contains(slot)) {
        throw std::out_of_range("external MoE slot index is out of range");
    }
}

void llama_moe_slot_state::check_pair(int32_t layer, int32_t expert) const {
    if (layer < 0 || layer >= n_layer_ || expert < 0 || expert >= n_expert_) {
        throw std::out_of_range("external MoE slot pair is out of range");
    }
}

int32_t llama_moe_slot_state::find(int32_t layer, int32_t expert) const {
    check_pair(layer, expert);
    return expert_slot_[pair_index(layer, expert)];
}

llama_moe_slot_info llama_moe_slot_state::info(int32_t layer, int32_t slot) const {
    check_slot(layer, slot);
    return at(layer, slot);
}

int32_t llama_moe_slot_state::expert_of(int32_t layer, int32_t slot) const {
    check_slot(layer, slot);
    return at(layer, slot).expert;
}

bool llama_moe_slot_state::empty(int32_t layer, int32_t slot) const {
    return expert_of(layer, slot) < 0;
}

int32_t llama_moe_slot_state::resident(int32_t layer) const {
    if (layer < 0 || layer >= n_layer_) {
        throw std::out_of_range("external MoE slot layer is out of range");
    }
    int32_t count = 0;
    for (int32_t slot = 0; slot < geometry_.slots(); ++slot) {
        if (at(layer, slot).expert >= 0) {
            ++count;
        }
    }
    return count;
}

bool llama_moe_slot_state::install(int32_t layer, int32_t slot, int32_t expert) {
    check_slot(layer, slot);
    check_pair(layer, expert);
    llama_moe_slot_info & cell = at(layer, slot);
    if (cell.expert >= 0 && cell.expert != expert) {
        return false; // the caller must evict first
    }
    if (cell.expert == expert) {
        cell.epoch = ++epoch_seq_;
        ++stats_.reinstalls;
        return true;
    }
    int32_t & owner = expert_slot_[pair_index(layer, expert)];
    if (owner >= 0 && owner != slot) {
        return false; // one slot per pair
    }
    cell.expert = expert;
    cell.epoch  = ++epoch_seq_;
    owner       = slot;
    ++stats_.installs;
    return true;
}

bool llama_moe_slot_state::evict(int32_t layer, int32_t slot) {
    check_slot(layer, slot);
    llama_moe_slot_info & cell = at(layer, slot);
    if (cell.expert < 0) {
        return false;
    }
    int32_t & owner = expert_slot_[pair_index(layer, cell.expert)];
    if (owner == slot) {
        owner = -1;
    }
    cell.expert = -1;
    cell.epoch  = ++epoch_seq_;
    ++stats_.evictions;
    return true;
}

void llama_moe_slot_state::clear() {
    for (auto & cell : slots_) {
        cell = llama_moe_slot_info{};
    }
    std::fill(expert_slot_.begin(), expert_slot_.end(), -1);
}

std::string llama_moe_slot_state::validate() const {
    std::string err;
    for (int32_t layer = 0; layer < n_layer_; ++layer) {
        int32_t held = 0;
        for (int32_t slot = 0; slot < geometry_.slots(); ++slot) {
            const llama_moe_slot_info & cell = at(layer, slot);
            if (cell.expert < 0) {
                continue;
            }
            ++held;
            if (cell.expert >= n_expert_) {
                set_error(err, "layer " + std::to_string(layer) + " slot " + std::to_string(slot) +
                        " holds an expert of another layer");
                continue;
            }
            const int32_t mapped = expert_slot_[pair_index(layer, cell.expert)];
            if (mapped != slot) {
                set_error(err, "layer " + std::to_string(layer) + " slot " + std::to_string(slot) +
                        " is not in expert_slot");
            }
        }
        int32_t mapped = 0;
        for (int32_t expert = 0; expert < n_expert_; ++expert) {
            const int32_t slot = expert_slot_[pair_index(layer, expert)];
            if (slot < 0) {
                continue;
            }
            ++mapped;
            if (!geometry_.contains(slot) || at(layer, slot).expert != expert) {
                set_error(err, "layer " + std::to_string(layer) + " expert " + std::to_string(expert) +
                        " maps to a slot that holds another expert");
            }
        }
        if (mapped != held) {
            set_error(err, "layer " + std::to_string(layer) + " expert map size " + std::to_string(mapped) +
                    " disagrees with the resident slots " + std::to_string(held));
        }
    }
    return err;
}

llama_moe_slot_manager::llama_moe_slot_manager(llama_moe_slot_state & state, int32_t layer) : state_(state), layer_(layer) {
    if (layer < 0 || layer >= state.n_layer()) {
        throw std::invalid_argument("external MoE slot manager layer is out of range");
    }
    age_.assign((size_t) state.geometry().slots(), 0);
    needed_.assign((size_t) state.n_expert(), 0);
    reserved_.assign((size_t) state.geometry().slots(), 0);
}

bool llama_moe_slot_manager::begin(use kind, const int32_t * experts, size_t count) {
    if (active_) {
        throw std::logic_error("external MoE slot call is already open");
    }
    if (!experts && count) {
        throw std::invalid_argument("invalid external MoE slot call");
    }
    std::fill(needed_.begin(), needed_.end(), 0);
    std::fill(reserved_.begin(), reserved_.end(), 0);

    size_t union_count = 0;
    for (size_t index = 0; index < count; ++index) {
        const int32_t expert = experts[index];
        if (expert < 0 || expert >= state_.n_expert()) {
            throw std::out_of_range("external MoE slot call expert is out of range");
        }
        if (!needed_[(size_t) expert]) {
            needed_[(size_t) expert] = 1;
            ++union_count;
        }
    }

    const llama_moe_slot_geometry & geometry = state_.geometry();
    if (kind == use::prefetch) {
        if (union_count == 0 || geometry.prefetch == 0) {
            return false;
        }
    } else {
        // a demand call takes only cache slots, so count what it misses and what
        // it may replace before it plans one slot
        int32_t cached = 0;
        for (int32_t expert = 0; expert < state_.n_expert(); ++expert) {
            if (needed_[(size_t) expert] && state_.find(layer_, expert) >= 0) {
                ++cached;
            }
        }
        int32_t free_cache  = 0;
        int32_t replaceable = 0;
        for (int32_t slot = 0; slot < geometry.cache; ++slot) {
            const int32_t held = state_.expert_of(layer_, slot);
            if (held < 0) {
                ++free_cache;
            } else if (!needed_[(size_t) held]) {
                ++replaceable;
            }
        }
        if ((int32_t) union_count - cached > free_cache + replaceable) {
            return false;
        }
    }
    kind_   = kind;
    active_ = true;
    return true;
}

void llama_moe_slot_manager::end() {
    if (!active_) {
        throw std::logic_error("external MoE slot call is not open");
    }
    active_ = false;
    kind_   = use::demand;
    std::fill(needed_.begin(), needed_.end(), 0);
    std::fill(reserved_.begin(), reserved_.end(), 0);
}

bool llama_moe_slot_manager::pick(int32_t expert, choice & out) {
    if (!active_) {
        throw std::logic_error("external MoE slot call is not open");
    }
    if (expert < 0 || expert >= state_.n_expert()) {
        throw std::out_of_range("external MoE slot pick expert is out of range");
    }
    if (!needed_[(size_t) expert]) {
        throw std::logic_error("external MoE slot pick is outside the call union");
    }
    out = choice{};

    const llama_moe_slot_geometry & geometry = state_.geometry();
    const int32_t resident = state_.find(layer_, expert);
    if (resident >= 0) {
        if (reserved_[(size_t) resident]) {
            throw std::logic_error("external MoE slot call planned one slot twice");
        }
        reserved_[(size_t) resident] = 1;
        age_[(size_t) resident]      = ++clock_;
        out.slot                     = resident;
        out.hit                      = true;
        out.prefetch_slot            = geometry.prefetch_slot(resident);
        return true;
    }

    const int32_t first = kind_ == use::demand ? 0 : geometry.cache;
    const int32_t last  = kind_ == use::demand ? geometry.cache : geometry.slots();
    int32_t target = -1;
    for (int32_t slot = first; slot < last; ++slot) {
        if (!reserved_[(size_t) slot] && state_.expert_of(layer_, slot) < 0) {
            target = slot; // a free slot costs no eviction
            break;
        }
    }
    if (target < 0) {
        uint64_t oldest = 0;
        for (int32_t slot = first; slot < last; ++slot) {
            if (reserved_[(size_t) slot]) {
                continue;
            }
            const int32_t held = state_.expert_of(layer_, slot);
            if (held < 0 || needed_[(size_t) held]) {
                continue; // a member of the call is never a victim
            }
            if (target < 0 || age_[(size_t) slot] < oldest) {
                target = slot;
                oldest = age_[(size_t) slot];
            }
        }
    }
    if (target < 0) {
        return false;
    }
    out.slot          = target;
    out.victim_expert = state_.expert_of(layer_, target);
    out.prefetch_slot = geometry.prefetch_slot(target);
    reserved_[(size_t) target] = 1;
    return true;
}

void llama_moe_slot_manager::installed(int32_t slot) {
    if (!active_) {
        throw std::logic_error("external MoE slot call is not open");
    }
    if (!state_.geometry().contains(slot)) {
        throw std::out_of_range("external MoE installed slot is out of range");
    }
    if (!reserved_[(size_t) slot]) {
        throw std::logic_error("external MoE installed slot is not planned by the call");
    }
    age_[(size_t) slot] = ++clock_;
}
