#include "llama-moe-tiled-bank.h"

#include "llama-moe-admission.h"
#include "llama-moe-experts.h"

#include "ggml-cpp.h"
#include "ggml-hexagon.h"

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>

void llama_moe_tiled_selection::assign(const int32_t * ids, size_t count, int32_t expert_count, int32_t capacity) {
    if ((!ids && count) || expert_count <= 0 || capacity <= 0 || capacity > expert_count ||
            count > std::numeric_limits<size_t>::max() / sizeof(int32_t)) {
        throw std::invalid_argument("invalid external MoE demand dimensions");
    }
    expert_to_slot.assign(expert_count, -1);
    experts.clear();
    slots.resize(count);
    for (size_t index = 0; index < count; ++index) {
        const int32_t expert = ids[index];
        if (expert < 0 || expert >= expert_count) {
            throw std::out_of_range("external MoE demand expert ID is out of range");
        }
        auto & slot = expert_to_slot[expert];
        if (slot < 0) {
            if (experts.size() == (size_t) capacity) {
                throw std::runtime_error("external MoE demand exceeds the physical bank capacity");
            }
            slot = (int32_t) experts.size();
            experts.push_back(expert);
        }
        slots[index] = slot;
    }
}

struct llama_moe_tiled_bank::impl {
    struct binding {
        llama_moe_experts_entry entry;
        ggml_tensor * bank;
        size_t offset;
        size_t size;
    };

    using key = std::tuple<std::string, ggml_type, int64_t, int64_t>;

    impl(const llama_moe_experts & manifest, ggml_backend_dev_t device, int32_t capacity, size_t io_threads, bool direct_io) :
        dev(device), n_expert(manifest.expert_count()), n_slots(capacity), io_threads(io_threads) {
        if (!dev || manifest.layout() != llama_moe_experts_layout::hexagon_tiled ||
                n_slots <= 0 || (int64_t) n_slots > (int64_t) n_expert * (int64_t) manifest.layer_count()) {
            throw std::invalid_argument("external MoE bank requires a tiled pack, device and valid capacity");
        }
        const auto registry = ggml_backend_dev_backend_reg(dev);
        if (!registry) {
            throw std::runtime_error("external MoE device has no backend registry");
        }
        auto proc = [&](const char * name) {
            auto * address = ggml_backend_reg_get_proc_address(registry, name);
            if (!address) {
                throw std::runtime_error(std::string("external MoE backend is missing ") + name);
            }
            return address;
        };
        const auto expert_buft = reinterpret_cast<ggml_backend_hexagon_expert_buft_t>(
                proc("ggml_backend_hexagon_expert_buft"));
        const auto slot_size = reinterpret_cast<ggml_backend_hexagon_expert_slot_size_t>(
                proc("ggml_backend_hexagon_expert_slot_size"));
        upload = reinterpret_cast<ggml_backend_hexagon_set_tiled_expert_t>(proc("ggml_backend_hexagon_set_tiled_expert"));
        const auto pack = reinterpret_cast<llama_moe_tiled_experts::pack_fn>(proc("ggml_backend_pack_moe_expert"));
        buft = expert_buft(dev);
        if (!buft || !ggml_backend_dev_supports_buft(dev, buft)) {
            throw std::runtime_error("external MoE backend does not support an expert bank");
        }
        reader = std::make_unique<llama_moe_tiled_experts>(manifest, pack, direct_io);
        const size_t overhead = ggml_tensor_overhead();
        if (manifest.tensors().size() > std::numeric_limits<size_t>::max() / overhead) {
            throw std::overflow_error("external MoE tensor metadata size overflows");
        }
        ctx.reset(ggml_init({manifest.tensors().size() * overhead, nullptr, true}));
        if (!ctx) {
            throw std::runtime_error("failed to create external MoE tensor context");
        }

        std::map<key, ggml_tensor *> banks;
        for (const auto & [name, entry] : manifest.tensors()) {
            if (entry.type != GGML_TYPE_Q2_K && entry.type != GGML_TYPE_Q3_K) {
                throw std::runtime_error("external MoE bank supports Q2_K and Q3_K: " + name);
            }
            const auto span = reader->tensor_span(name);
            const key geometry{entry.tensor_family, entry.type, entry.shape[0], entry.shape[1]};
            auto & bank = banks[geometry];
            if (!bank) {
                bank = ggml_new_tensor_3d(ctx.get(), entry.type, entry.shape[0], entry.shape[1], n_slots);
                ggml_format_name(bank, "moe-bank.%zu", buffers.size());
                if (span.second > std::numeric_limits<size_t>::max() / (size_t) n_slots) {
                    throw std::overflow_error("external MoE physical bank size overflows");
                }
                const size_t bytes = span.second * n_slots;
                if (ggml_backend_buft_get_alloc_size(buft, bank) != bytes ||
                        bytes > ggml_backend_buft_get_max_size(buft)) {
                    throw std::runtime_error("external MoE physical bank size disagrees with backend: " + name);
                }
                ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer(buft, bytes));
                if (!buffer || ggml_backend_tensor_alloc(buffer.get(), bank, ggml_backend_buffer_get_base(buffer.get())) !=
                        GGML_STATUS_SUCCESS || slot_size(bank) != span.second) {
                    throw std::runtime_error("failed to allocate external MoE bank: " + name);
                }
                ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                const size_t allocated = ggml_backend_buffer_get_size(buffer.get());
                if (allocated > std::numeric_limits<size_t>::max() - size) {
                    throw std::overflow_error("external MoE total bank size overflows");
                }
                size += allocated;
                buffers.push_back(std::move(buffer));
            }
            tensors.emplace(name, binding{entry, bank, span.first, span.second});
            layers[entry.layer][entry.path].push_back(name);
        }

        // a resident slot serves every layer, so the record of an expert must sit at its own position
        for (const auto & [layer_id, paths] : layers) {
            const auto * order = manifest.expert_order(layer_id);
            if (!order) {
                continue;
            }
            for (int32_t expert = 0; expert < n_expert; ++expert) {
                if ((*order)[expert] != expert) {
                    throw std::runtime_error("external MoE bank needs an identity expert order");
                }
            }
        }
        slot_layer.assign(n_slots, -1);
        slot_expert.assign(n_slots, -1);
    }

    ggml_backend_dev_t dev;
    ggml_backend_buffer_type_t buft = nullptr;
    int32_t n_expert;
    int32_t n_slots;
    ggml_backend_hexagon_set_tiled_expert_t upload = nullptr;
    size_t size = 0;
    ggml_context_ptr ctx;
    std::vector<ggml_backend_buffer_ptr> buffers;
    std::unique_ptr<llama_moe_tiled_experts> reader;
    std::unordered_map<std::string, binding> tensors;
    std::unordered_map<int32_t, std::map<std::filesystem::path, std::vector<std::string>>> layers;
    llama_moe_tiled_selection selection;
    std::vector<std::vector<uint8_t>> records;
    size_t io_threads = 0;

    // a slot holds the record of one (layer, expert) pair. The shard is per layer, so the
    // same expert id of two layers is different bytes and the two must not share a slot.
    std::vector<int32_t> slot_layer;   // [n_slots] layer of the record, -1 when empty
    std::vector<int32_t> slot_expert;  // [n_slots] expert of the record, -1 when empty
    // layer -> [n_expert] slot holding that pair, -1 when not resident
    std::unordered_map<int32_t, std::vector<int32_t>> expert_slot;
    // slot taken by the next miss, the slots are reused in turn
    int32_t next_slot = 0;
    llama_moe_tiled_bank_stats stats;
    // counters of the current step, reset by begin_step
    size_t step_evicted = 0;
};

llama_moe_tiled_bank::llama_moe_tiled_bank(const llama_moe_experts & manifest, ggml_backend_dev_t device, int32_t capacity, size_t io_threads, bool direct_io) :
    pimpl(std::make_unique<impl>(manifest, device, capacity, io_threads, direct_io)) {}

llama_moe_tiled_bank::~llama_moe_tiled_bank() = default;

ggml_tensor * llama_moe_tiled_bank::get_experts(const ggml_tensor * logical) const {
    if (!logical) {
        return nullptr;
    }
    const auto found = pimpl->tensors.find(ggml_get_name(logical));
    if (found == pimpl->tensors.end()) {
        return nullptr;
    }
    const auto & binding = found->second;
    if (logical->type != binding.entry.type || logical->ne[0] != binding.entry.shape[0] ||
            logical->ne[1] != binding.entry.shape[1] || logical->ne[2] != pimpl->n_expert || logical->ne[3] != 1) {
        throw std::runtime_error("external MoE logical tensor disagrees with its manifest: " + binding.entry.tensor_name);
    }
    return binding.bank;
}

ggml_backend_buffer_type_t llama_moe_tiled_bank::buffer_type() const {
    return pimpl->buft;
}

size_t llama_moe_tiled_bank::memory_size() const {
    return pimpl->size;
}

const llama_moe_tiled_bank_stats & llama_moe_tiled_bank::stats() const {
    return pimpl->stats;
}

void llama_moe_tiled_bank::begin_step() {
    pimpl->step_evicted = 0;
}

void llama_moe_tiled_bank::prepare(int32_t layer, const int32_t * input, int32_t * output, size_t count) {
    if ((!input && count) || (!output && count) || count > std::numeric_limits<size_t>::max() / sizeof(int32_t)) {
        throw std::invalid_argument("invalid external MoE demand buffer");
    }
    const size_t bytes = count * sizeof(int32_t);
    const uintptr_t src = reinterpret_cast<uintptr_t>(input);
    const uintptr_t dst = reinterpret_cast<uintptr_t>(output);
    if (count && (src >= dst ? src - dst < bytes : dst - src < bytes)) {
        throw std::invalid_argument("external MoE demand output overlaps the original route IDs");
    }
    const auto found = pimpl->layers.find(layer);
    if (found == pimpl->layers.end()) {
        throw std::out_of_range("external MoE demand layer is absent from the manifest");
    }

    pimpl->selection.assign(input, count, pimpl->n_expert, pimpl->n_expert);
    const auto & uniq = pimpl->selection.experts;

    auto & resident = pimpl->expert_slot[layer];
    if (resident.empty()) {
        resident.assign(pimpl->n_expert, -1);
    }

    std::vector<uint8_t> demand(pimpl->n_expert, 0);
    for (const int32_t expert : uniq) {
        demand[expert] = 1;
    }

    // decide before planning: a demand wider than the bank must not fail halfway through a plan
    int32_t held = 0;
    for (const int32_t expert : uniq) {
        held += resident[expert] >= 0;
    }
    int32_t free_slots = 0;
    for (int32_t slot = 0; slot < pimpl->n_slots; ++slot) {
        free_slots += pimpl->slot_expert[slot] < 0;
    }
    const int32_t evictable = pimpl->n_slots - free_slots - held;
    const auto decision = llama_moe_bank::decide_layer((int32_t) uniq.size(), free_slots + held, evictable);
    pimpl->stats.union_max = std::max(pimpl->stats.union_max, uniq.size());
    if (decision.v == llama_moe_bank::admit::reject) {
        throw std::runtime_error("external MoE bank holds " + std::to_string(pimpl->n_slots) + " slots but layer " +
                std::to_string(layer) + " selects " + std::to_string(uniq.size()) + " experts");
    }

    // supply runs for one layer right before that layer computes, and every upload waits for
    // the DSP to go idle, so only this layer's demand has to survive: a slot may be reused
    // for another layer as soon as this layer no longer needs it
    std::vector<uint8_t> taken(pimpl->n_slots, 0);
    auto take_slot = [&](const std::vector<uint8_t> & demand) {
        // this layer keeps the slots it was given in this call
        for (int32_t step = 0; step < pimpl->n_slots; ++step) {
            const int32_t slot = (pimpl->next_slot + step) % pimpl->n_slots;
            const int32_t occupant = pimpl->slot_expert[slot];
            const bool kept = pimpl->slot_layer[slot] == layer && occupant >= 0 && demand[occupant];
            if (!taken[slot] && !kept) {
                taken[slot] = 1;
                pimpl->next_slot = (slot + 1) % pimpl->n_slots;
                return slot;
            }
        }
        // unreachable: the admission check above guarantees a slot for every miss
        throw std::runtime_error("external MoE bank admission disagrees with the slot plan");
    };

    // plan every slot the layer needs before reading, so a failed read or upload changes nothing
    std::vector<int32_t> miss;
    std::vector<int32_t> target;
    for (size_t index = 0; index < uniq.size(); ++index) {
        const int32_t expert = uniq[index];
        const int32_t slot = resident[expert];
        if (slot >= 0) {
            ++pimpl->stats.hits;
            pimpl->selection.slots[index] = slot;
            continue;
        }
        ++pimpl->stats.misses;
        const int32_t fresh = take_slot(demand);
        miss.push_back(expert);
        target.push_back(fresh);
        pimpl->selection.slots[index] = fresh;
    }
    if (miss.empty()) {
        ++pimpl->stats.unchanged;
    }

    // read every record of the layer before uploading, so the reads of one shard share one pass
    for (const auto & [path, names] : found->second) {
        if (miss.empty()) {
            continue;
        }
        pimpl->records.clear();
        pimpl->reader->read_records(names.front(), miss, pimpl->io_threads, pimpl->records);
        for (size_t index = 0; index < miss.size(); ++index) {
            const auto & record = pimpl->records[index];
            for (const auto & name : names) {
                const auto & binding = pimpl->tensors.at(name);
                if (binding.offset > record.size() || binding.size > record.size() - binding.offset ||
                        !pimpl->upload(binding.bank, target[index], record.data() + binding.offset, binding.size)) {
                    throw std::runtime_error("failed to upload external MoE expert tensor: " + name);
                }
            }
            pimpl->stats.bytes_read += record.size();
        }
    }

    // the slots hold their new records, so the map can follow them
    for (size_t index = 0; index < miss.size(); ++index) {
        const int32_t slot = target[index];
        const int32_t old_layer  = pimpl->slot_layer[slot];
        const int32_t old_expert = pimpl->slot_expert[slot];
        if (old_expert >= 0) {
            const auto victim = pimpl->expert_slot.find(old_layer);
            if (victim != pimpl->expert_slot.end() && victim->second[old_expert] == slot) {
                victim->second[old_expert] = -1;
            }
            ++pimpl->stats.evictions;
            ++pimpl->step_evicted;
        }
        pimpl->slot_layer[slot]  = layer;
        pimpl->slot_expert[slot] = miss[index];
        resident[miss[index]]    = slot;
    }
    std::copy(pimpl->selection.slots.begin(), pimpl->selection.slots.end(), output);
}
