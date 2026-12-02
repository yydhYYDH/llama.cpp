#include "../src/llama-model.h"
#include "../src/llama-model-loader.h"
#include "../src/llama-moe-experts.h"

#include "ggml-cpp.h"
#include "gguf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>

namespace fs = std::filesystem;
using json = nlohmann::json;

static constexpr int width = 256;
static constexpr int hidden = 512;
static constexpr int experts = 2;

struct loader_model : llama_model_base {
    explicit loader_model(const llama_model_params & params) : llama_model_base(params) {
        arch = LLM_ARCH_QWEN3MOE;
        hparams.n_layer_all = 1;
        hparams.n_embd = width;
        hparams.n_expert = experts;
        hparams.n_expert_used_arr[0] = 1;
    }

    void load_arch_hparams(llama_model_loader &) override {}

    void load_arch_tensors(llama_model_loader &) override {
        const LLM_TN names(arch);
        layers[0].ffn_gate_inp = create_tensor(names(LLM_TENSOR_FFN_GATE_INP, "weight", 0), {width, experts}, 0);
        layers[0].ffn_gate_exps = create_tensor(names(LLM_TENSOR_FFN_GATE_EXPS, "weight", 0), {width, hidden, experts}, 0);
        layers[0].ffn_up_exps = create_tensor(names(LLM_TENSOR_FFN_UP_EXPS, "weight", 0), {width, hidden, experts}, 0);
        layers[0].ffn_down_exps = create_tensor(names(LLM_TENSOR_FFN_DOWN_EXPS, "weight", 0), {hidden, width, experts}, 0);
    }

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override {
        throw std::runtime_error("loader fixture has no graph");
    }
};

struct loader_fixture {
    fs::path dir = fs::temp_directory_path() / ("llama-moe-loader-" + std::to_string(std::random_device{}()));
    std::string pack;
    std::string model_path;

    loader_fixture(bool resident) {
        GGML_ASSERT(fs::create_directory(dir));
        pack = dir.u8string();
        model_path = (dir / "model.gguf").u8string();
        ggml_context_ptr ctx(ggml_init({2 * 1024 * 1024, nullptr, false}));
        gguf_context_ptr gguf(gguf_init_empty());
        GGML_ASSERT(ctx && gguf);
        gguf_set_val_str(gguf.get(), "general.architecture", "qwen3moe");
        gguf_set_val_u32(gguf.get(), "qwen3moe.block_count", 1);
        gguf_set_val_u32(gguf.get(), "qwen3moe.embedding_length", width);
        gguf_set_val_u32(gguf.get(), "qwen3moe.expert_count", experts);
        gguf_set_val_u32(gguf.get(), "qwen3moe.expert_used_count", 1);
        gguf_set_val_u32(gguf.get(), "qwen3moe.expert_feed_forward_length", hidden);
        auto add = [&](ggml_tensor * t, const std::string & name) {
            ggml_set_name(t, name.c_str());
            std::memset(t->data, 0, ggml_nbytes(t));
            gguf_add_tensor(gguf.get(), t);
        };
        add(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, experts), "blk.0.ffn_gate_inp.weight");
        json entries = json::array();
        size_t offset = 0;
        const auto shard = dir / "blk.0.bin";
        for (const auto & family : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}) {
            const bool down = std::strcmp(family, "ffn_down_exps") == 0;
            const int k = down ? hidden : width;
            const int n = down ? width : hidden;
            const auto name = "blk.0." + std::string(family);
            const size_t length = ggml_row_size(GGML_TYPE_Q2_K, k) * n;
            entries.push_back({
                {"layer", 0}, {"tensor_family", family}, {"tensor_name", name + ".weight"},
                {"quant_type", "Q2_K"}, {"shape", {k, n, experts}}, {"repacked_file", shard.filename().u8string()},
                {"repacked_offset", offset}, {"bytes_per_expert", length},
                {"expert_stride", 3 * length}, {"exact_byte_length", experts * length},
            });
            offset += length;
            if (resident) {
                add(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q2_K, k, n, experts), name + ".weight");
            }
            add(ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, experts), name + ".input_scale");
        }
        std::ofstream(shard, std::ios::binary).close();
        fs::resize_file(shard, experts * offset);
        std::ofstream(dir / "manifest.json") << json({
            {"schema_version", 1}, {"experts_kind", "omni_moe_gguf"}, {"layout", "layer_major_expert"},
            {"backend_layout", "hexagon-tiled-v1"},
            {"model", {{"arch", "qwen3moe"}, {"expert_count", experts}, {"expert_used_count", 1}}},
            {"entries", entries},
        });
        GGML_ASSERT(gguf_write_to_file(gguf.get(), model_path.c_str(), false));
    }

    ~loader_fixture() {
        std::error_code ignored;
        fs::remove_all(dir, ignored);
    }

    void load(bool external, bool no_alloc) const {
        auto params = llama_model_default_params();
        params.n_gpu_layers = 0;
        params.use_extra_bufts = false;
        params.load_mode = LLAMA_LOAD_MODE_NONE;
        params.no_alloc = no_alloc;
        params.moe_experts_path = external ? pack.c_str() : nullptr;
        float progress = 0;
        params.progress_callback = [](float value, void * data) {
            auto & previous = *static_cast<float *>(data);
            GGML_ASSERT(value >= previous && value <= 1.0f);
            previous = value;
            return true;
        };
        params.progress_callback_user_data = &progress;
        loader_model model(params);
        std::vector<std::string> splits;
        llama_model_loader ml(nullptr, nullptr, nullptr, model_path, splits, nullptr,
            LLAMA_LOAD_MODE_NONE, false, no_alloc, false, nullptr, nullptr);
        if (external) {
            ml.check_moe_experts(*model.moe_experts());
        }
        GGML_ASSERT(model.load_tensors(ml));
        for (const auto * tensor : {model.layers[0].ffn_gate_exps, model.layers[0].ffn_up_exps, model.layers[0].ffn_down_exps}) {
            GGML_ASSERT(tensor && tensor->ne[2] == experts);
            GGML_ASSERT(model.is_external_expert(tensor) == external);
            if (external) {
                GGML_ASSERT(tensor->data == nullptr && tensor->buffer == nullptr);
                GGML_ASSERT(model.get_tensor(tensor->name) == nullptr);
            } else {
                GGML_ASSERT(model.get_tensor(tensor->name) == tensor);
                GGML_ASSERT(tensor->buffer);
            }
            GGML_ASSERT(model.w_scales.input_scale.count(tensor));
        }
        GGML_ASSERT(no_alloc || progress == 1.0f);
        if (external) {
            size_t allocated = 0;
            for (const auto & [buft, bytes] : model.memory_breakdown()) {
                allocated += bytes;
            }
            GGML_ASSERT(allocated < ggml_nbytes(model.layers[0].ffn_gate_exps));
        }
    }
};

int main() {
    llama_backend_init();
    loader_fixture stripped(false);
    stripped.load(true, false);
    stripped.load(true, true);
    try {
        stripped.load(false, false);
        GGML_ABORT("stripped GGUF loaded without external experts");
    } catch (const std::runtime_error & error) {
        GGML_ASSERT(std::strstr(error.what(), "ffn_gate_exps"));
    }
    loader_fixture full(true);
    full.load(false, false);
    full.load(true, false);
    llama_backend_free();
}
