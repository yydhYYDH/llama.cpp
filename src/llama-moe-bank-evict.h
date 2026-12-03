#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Eviction policy of the external MoE bank, spelled as in moe-exp: lru | lfu | lfu<N>.
// lfu<N> sets the half-life of the frequency decay to N uses; 0 selects the default.
struct llama_moe_bank_policy {
    enum class kind { lru, lfu };

    kind     type      = kind::lru;
    uint32_t half_life = 0;
};

// Throws on an unknown spelling.
inline llama_moe_bank_policy llama_moe_bank_policy_parse(const std::string & text) {
    const std::string error = "LLAMA_MOE_BANK_EVICT must be lru | lfu | lfu<N>";
    if (text == "lru") {
        return { llama_moe_bank_policy::kind::lru, 0 };
    }
    if (text == "lfu") {
        return { llama_moe_bank_policy::kind::lfu, 0 };
    }
    if (text.size() > 3 && text.compare(0, 3, "lfu") == 0) {
        uint32_t half_life = 0;
        for (size_t index = 3; index < text.size(); ++index) {
            const char digit = text[index];
            if (digit < '0' || digit > '9') {
                throw std::runtime_error(error);
            }
            if (half_life > (std::numeric_limits<uint32_t>::max() - (uint32_t) (digit - '0')) / 10) {
                throw std::runtime_error(error);
            }
            half_life = half_life * 10 + (uint32_t) (digit - '0');
        }
        return { llama_moe_bank_policy::kind::lfu, half_life };
    }
    throw std::runtime_error(error);
}

// Indexed LRU lists over the slots of the bank, one list per frequency class, as the MoE
// cache of this tree does. A key is one (layer, expert) pair, since a slot serves the
// record of that pair only. class = floor(log2(CRF)), CRF = uses decayed with a half-life.
// The victim is the slot of largest age/2^class that the current call can spare, so the
// cost of a victim does not depend on the slot count. Age is counted in steps. lru is one
// class, lfu 8 classes, lfu<N> shorter half-lives.
class llama_moe_bank_evict {
public:
    // needed[e] marks the experts the layer of the current call needs, reserved[s] the
    // slots it has already taken.
    void init(int32_t n_slot, int32_t n_layer, int32_t n_expert, const llama_moe_bank_policy & policy) {
        if (n_slot <= 0 || n_layer <= 0 || n_expert <= 0 ||
                (size_t) n_layer * (size_t) n_expert > (size_t) std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument("invalid external MoE bank eviction dimensions");
        }
        n_class = 1;
        half_life = 128.0f;
        if (policy.type == llama_moe_bank_policy::kind::lfu) {
            if (policy.half_life) {
                half_life = (float) policy.half_life;
            }
            // one class per octave of CRF up to the reach of the decay
            const float classes = std::log2(1.0f / (1.0f - std::exp2(-1.0f / half_life)));
            n_class = std::min(8, std::max(1, (int32_t) classes + 1));
        }
        this->n_expert = n_expert;
        key_of.assign(n_slot, -1);
        slot_of.assign((size_t) n_layer * (size_t) n_expert, -1);
        prev.resize(n_slot);
        next.resize(n_slot);
        list_of.assign(n_slot, 0);
        for (int32_t slot = 0; slot < n_slot; ++slot) {
            prev[slot] = slot - 1;
            next[slot] = slot + 1 < n_slot ? slot + 1 : -1;
        }
        head.assign(n_class, -1);
        tail.assign(n_class, -1);
        head[0] = 0;
        tail[0] = n_slot - 1;
        crf.assign((size_t) n_layer * (size_t) n_expert, 0.0f);
        last_use.assign((size_t) n_layer * (size_t) n_expert, 0);
        clock = 0;
    }

    // slots that hold a record, the rest are free
    int32_t resident() const { return n_resident; }

    int32_t slot_of_pair(int32_t layer, int32_t expert) const { return slot_of[key(layer, expert)]; }
    int32_t layer_of_slot(int32_t slot) const { return key_of[slot] < 0 ? -1 : key_of[slot] / n_expert; }
    int32_t expert_of_slot(int32_t slot) const { return key_of[slot] < 0 ? -1 : key_of[slot] % n_expert; }

    // one step of the clock, so a half-life counts ubatches and not uses
    void tick() { ++clock; }

    // one use of a pair, a hit and an install both count
    void use(int32_t layer, int32_t expert) {
        const int32_t key = this->key(layer, expert);
        crf[key] = crf[key] * std::exp2(-(float) (clock - last_use[key]) / half_life) + 1.0f;
        last_use[key] = clock;
    }

    // a hit: the slot moves to the most recently used end of its class
    void touch(int32_t slot, int32_t layer, int32_t expert) {
        move(slot, class_of(key(layer, expert)));
    }

    // the record of the pair is installed in the slot, replacing the one it held
    void install(int32_t slot, int32_t layer, int32_t expert) {
        const int32_t key = this->key(layer, expert);
        const int32_t replaced = key_of[slot];
        if (replaced >= 0) {
            slot_of[replaced] = -1;
        } else {
            ++n_resident;
        }
        key_of[slot] = key;
        slot_of[key] = slot;
        move(slot, class_of(key));
    }

    // the slot an install may take, -1 when the call needs every resident slot
    int32_t victim(int32_t layer, const uint8_t * needed, const uint8_t * reserved) const {
        int32_t best = -1;
        double best_score = -1.0;
        for (int32_t list = 0; list < n_class; ++list) {
            for (int32_t slot = head[list]; slot >= 0; slot = next[slot]) {
                if (reserved[slot]) {
                    continue;
                }
                const int32_t key = key_of[slot];
                if (key < 0) {
                    return slot; // a free slot costs no eviction
                }
                if (key / n_expert == layer && needed[key % n_expert]) {
                    continue;
                }
                const double score = std::ldexp((double) (clock - last_use[key]), -list);
                if (score > best_score) {
                    best = slot;
                    best_score = score;
                }
                break;
            }
        }
        return best;
    }

private:
    int32_t key(int32_t layer, int32_t expert) const { return layer * n_expert + expert; }

    int32_t class_of(int32_t key) const {
        if (n_class == 1) {
            return 0;
        }
        const float value = crf[key];
        return value < 2.0f ? 0 : std::min(n_class - 1, (int32_t) std::log2(value));
    }

    void move(int32_t slot, int32_t list) {
        const int32_t from = list_of[slot];
        if (from == list && slot == tail[list]) {
            return;
        }
        if (prev[slot] >= 0) {
            next[prev[slot]] = next[slot];
        } else {
            head[from] = next[slot];
        }
        if (next[slot] >= 0) {
            prev[next[slot]] = prev[slot];
        } else {
            tail[from] = prev[slot];
        }
        prev[slot] = tail[list];
        next[slot] = -1;
        if (tail[list] >= 0) {
            next[tail[list]] = slot;
        } else {
            head[list] = slot;
        }
        tail[list] = slot;
        list_of[slot] = (int8_t) list;
    }

    // key of the pair in each slot, -1 when the slot holds nothing
    std::vector<int32_t> key_of;
    // slot of each pair, -1 when the pair is not resident
    std::vector<int32_t> slot_of;
    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    std::vector<int8_t>  list_of;
    std::vector<int32_t> head;
    std::vector<int32_t> tail;
    // uses of each pair and the clock of its last use, kept across evictions
    std::vector<float>   crf;
    std::vector<int64_t> last_use;
    int64_t clock = 0;
    int32_t n_resident = 0;
    int32_t n_expert = 0;
    int32_t n_class = 1;
    float   half_life = 128.0f;
};
