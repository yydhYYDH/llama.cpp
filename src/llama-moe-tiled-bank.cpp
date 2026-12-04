#include "llama-moe-tiled-bank.h"

#include "llama-impl.h"
#include "llama-moe-admission.h"
#include "llama-moe-bank-evict.h"
#include "llama-moe-experts.h"

#include "ggml-cpp.h"
#include "ggml-hexagon.h"

#include <algorithm>
#include <cstdlib>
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

        // the tensors of one layer grouped by shard, in the order the reader lays them out
        for (const auto & [layer_id, paths] : layers) {
            for (const auto & [path, names] : paths) {
                shard_layout shard;
                shard.reader_name = names.front();
                std::vector<const binding *> parts;
                for (const auto & name : names) {
                    parts.push_back(&tensors.at(name));
                }
                std::sort(parts.begin(), parts.end(), [](const binding * a, const binding * b) {
                    return a->offset < b->offset;
                });
                const auto spans = reader->shard_parts(shard.reader_name);
                if (spans.size() != parts.size()) {
                    throw std::runtime_error("external MoE shard layout disagrees with the manifest: " + path.string());
                }
                for (size_t index = 0; index < parts.size(); ++index) {
                    if (spans[index].offset != parts[index]->offset || spans[index].size != parts[index]->size) {
                        throw std::runtime_error("external MoE shard part disagrees with the manifest: " + path.string());
                    }
                    shard.names.push_back(parts[index]->entry.tensor_name);
                }
                shard.record_size = spans.back().offset + spans.back().size;
                layout[layer_id].push_back(std::move(shard));
            }
        }

        // a resident slot serves every layer, so the record of an expert must sit at its own position
        int32_t n_layer = 0;
        for (const auto & [layer_id, paths] : layers) {
            n_layer = std::max(n_layer, layer_id + 1);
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
        // the layer ids of the pack index the resident pairs
        const char * LLAMA_MOE_IO_CRC = getenv("LLAMA_MOE_IO_CRC");
        io_crc = LLAMA_MOE_IO_CRC ? (atoi(LLAMA_MOE_IO_CRC) != 0) : false;
        if (io_crc) {
            LLAMA_LOG_INFO("%s: expert reads verify the record checksum\n", __func__);
        }

        const char * LLAMA_MOE_BANK_EVICT = getenv("LLAMA_MOE_BANK_EVICT");
        evict_name = LLAMA_MOE_BANK_EVICT ? LLAMA_MOE_BANK_EVICT : "lru";
        evict.init(n_slots, n_layer, n_expert, llama_moe_bank_policy_parse(evict_name));
        demand.assign(n_expert, 0);
        reserved.assign(n_slots, 0);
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
    // unique expert index -> bank slot of the open call. The selection keeps the
    // position -> unique index map and this holds the slots, so a multi-row demand that
    // asks one expert once per row still answers each row with that expert's slot.
    std::vector<int32_t> uniq_slots;
    std::vector<std::vector<uint8_t>> records;
    size_t io_threads = 0;
    // read the shard records into their slots instead of staging them on the host
    bool io_crc = false;

    // one shard of a layer, with its tensors in increasing file offset order
    struct shard_layout {
        std::string reader_name;             // any tensor of the shard, the reader keys the shard by it
        std::vector<std::string> names;      // tensors of the shard, in part order
        size_t record_size = 0;              // bytes of the whole shard record
    };
    std::unordered_map<int32_t, std::vector<shard_layout>> layout;

    // the record of every slot, one (layer, expert) pair per slot, and the victim order
    llama_moe_bank_evict evict;
    std::string evict_name;
    // experts the layer of the current call needs
    std::vector<uint8_t> demand;
    // slots the current call has planned a miss into
    std::vector<uint8_t> reserved;
    llama_moe_tiled_bank_stats stats;
    // counters of the current step, reset by begin_step
    size_t step_evicted = 0;
};

llama_moe_tiled_bank::llama_moe_tiled_bank(const llama_moe_experts & manifest, ggml_backend_dev_t device, int32_t capacity, size_t io_threads, bool direct_io) :
    pimpl(std::make_unique<impl>(manifest, device, capacity, io_threads, direct_io)) {
    LLAMA_LOG_INFO("%s: external MoE bank eviction policy %s, %d slots\n", __func__,
            pimpl->evict_name.c_str(), pimpl->n_slots);
}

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
    pimpl->evict.tick();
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
    pimpl->uniq_slots.assign(uniq.size(), -1);

    // supply runs for one layer right before that layer computes, and every upload waits for
    // the DSP to go idle, so only this layer's demand has to survive: a slot may be reused
    // for another layer as soon as this layer no longer needs it
    std::fill(pimpl->demand.begin(), pimpl->demand.end(), 0);
    std::fill(pimpl->reserved.begin(), pimpl->reserved.end(), 0);
    int32_t held = 0;
    for (const int32_t expert : uniq) {
        pimpl->demand[expert] = 1;
        pimpl->evict.use(layer, expert);
        held += pimpl->evict.slot_of_pair(layer, expert) >= 0;
    }

    // decide before planning: a demand wider than the bank must not fail halfway through a plan
    const int32_t resident = pimpl->evict.resident();
    const auto decision = llama_moe_bank::decide_layer((int32_t) uniq.size(),
            pimpl->n_slots - resident + held, resident - held);
    pimpl->stats.union_max = std::max(pimpl->stats.union_max, uniq.size());
    if (decision.v == llama_moe_bank::admit::reject) {
        throw std::runtime_error("external MoE bank holds " + std::to_string(pimpl->n_slots) + " slots but layer " +
                std::to_string(layer) + " selects " + std::to_string(uniq.size()) + " experts");
    }

    // plan every slot the layer needs before reading, so a failed read or upload changes nothing
    std::vector<int32_t> miss;
    std::vector<int32_t> target;
    for (size_t index = 0; index < uniq.size(); ++index) {
        const int32_t expert = uniq[index];
        const int32_t slot = pimpl->evict.slot_of_pair(layer, expert);
        if (slot >= 0) {
            ++pimpl->stats.hits;
            pimpl->uniq_slots[index] = slot;
            pimpl->evict.touch(slot, layer, expert);
            continue;
        }
        ++pimpl->stats.misses;
        const int32_t fresh = pimpl->evict.victim(layer, pimpl->demand.data(), pimpl->reserved.data());
        if (fresh < 0) {
            // unreachable: the admission check above guarantees a slot for every miss
            throw std::runtime_error("external MoE bank admission disagrees with the slot plan");
        }
        pimpl->reserved[fresh] = 1;
        miss.push_back(expert);
        target.push_back(fresh);
        pimpl->uniq_slots[index] = fresh;
    }
    if (miss.empty()) {
        ++pimpl->stats.unchanged;
    }

    // The shard bytes go straight into the target slots: one read per record part copies
    // the pack once, where staging on the host would copy it two more times. A failed
    // direct read falls back to the staged path once, for a host that cannot read into
    // the device mapping.
    if (!miss.empty() && !pimpl->io_crc) {
        try {
            const auto & shards = pimpl->layout.at(layer);
            for (const auto & shard : shards) {
                std::vector<std::vector<uint8_t *>> dest(miss.size());
                for (size_t index = 0; index < miss.size(); ++index) {
                    dest[index].resize(shard.names.size());
                    for (size_t part = 0; part < shard.names.size(); ++part) {
                        const auto & binding = pimpl->tensors.at(shard.names[part]);
                        // the bank stride is the packed tiled size of the tensor, which is
                        // not the raw ggml row stride of the bank tensor (nb[2])
                        dest[index][part] = static_cast<uint8_t *>(binding.bank->data) +
                                (size_t) target[index] * binding.size;
                    }
                }
                pimpl->reader->read_records_into(shard.reader_name, miss, pimpl->io_threads, dest);
                for (size_t index = 0; index < miss.size(); ++index) {
                    pimpl->stats.bytes_read += shard.record_size;
                }
            }
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("%s: direct expert slot read failed (%s), staging on the host from now on\n",
                    __func__, e.what());
            pimpl->io_crc = true;
        }
    }

    // staged path: read every record of the layer before uploading, so the reads of one shard share one pass
    for (const auto & [path, names] : found->second) {
        if (miss.empty() || !pimpl->io_crc) {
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
        if (pimpl->evict.layer_of_slot(slot) >= 0) {
            ++pimpl->stats.evictions;
            ++pimpl->step_evicted;
        }
        pimpl->evict.install(slot, layer, miss[index]);
    }
    // translate every position of the demand, not only the unique experts: with several
    // rows the same expert appears once per row, and every row reads its own slot
    for (size_t index = 0; index < count; ++index) {
        output[index] = pimpl->uniq_slots[(size_t) pimpl->selection.slots[index]];
    }
}
