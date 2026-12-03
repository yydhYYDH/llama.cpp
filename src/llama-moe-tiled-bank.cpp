#include "llama-moe-tiled-bank.h"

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
                n_slots <= 0 || n_slots > n_expert) {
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
    pimpl->selection.assign(input, count, pimpl->n_expert, pimpl->n_slots);

    // read every record of the layer before uploading, so the reads of one shard share one pass
    const auto & uniq = pimpl->selection.experts;
    for (const auto & [path, names] : found->second) {
        pimpl->records.clear();
        pimpl->reader->read_records(names.front(), uniq, pimpl->io_threads, pimpl->records);
        for (size_t slot = 0; slot < uniq.size(); ++slot) {
            const auto & record = pimpl->records[slot];
            for (const auto & name : names) {
                const auto & binding = pimpl->tensors.at(name);
                if (binding.offset > record.size() || binding.size > record.size() - binding.offset ||
                        !pimpl->upload(binding.bank, slot, record.data() + binding.offset, binding.size)) {
                    throw std::runtime_error("failed to upload external MoE expert tensor: " + name);
                }
            }
        }
    }
    std::copy(pimpl->selection.slots.begin(), pimpl->selection.slots.end(), output);
}
