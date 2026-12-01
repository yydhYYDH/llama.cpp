#include "../src/llama-ext.h"

#include "ggml-cpp.h"
#include "gguf.h"

#include <nlohmann/json.hpp>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>

namespace fs = std::filesystem;
using json = nlohmann::json;

static constexpr int embedding = 256;
static constexpr int expert_width = 512;
static constexpr int expert_count = 2;

struct binding_fixture {
    fs::path dir = fs::temp_directory_path() / ("llama-moe-model-" + std::to_string(std::random_device{}()));
    json manifest = {
        {"schema_version", 1}, {"experts_kind", "omni_moe_gguf"}, {"layout", "layer_major_expert"},
        {"model", {{"arch", "qwen35moe"}, {"expert_count", expert_count}, {"expert_used_count", 1}}},
        {"entries", json::array()},
    };

    binding_fixture() {
        GGML_ASSERT(fs::create_directory(dir));
    }

    ~binding_fixture() {
        std::error_code ignored;
        fs::remove_all(dir, ignored);
    }

    void add_entry(int layer, const std::string & family, int ne0, int ne1) {
        const auto name = "blk." + std::to_string(layer) + "." + family;
        const auto filename = name + ".bin";
        const size_t stride = ggml_row_size(GGML_TYPE_Q2_K, ne0) * ne1;
        std::ofstream(dir / filename, std::ios::binary).close();
        fs::resize_file(dir / filename, expert_count * stride);
        manifest["entries"].push_back({
            {"layer", layer}, {"tensor_family", family}, {"tensor_name", name + ".weight"},
            {"quant_type", "Q2_K"}, {"shape", {ne0, ne1, expert_count}}, {"repacked_file", filename},
            {"repacked_offset", 0}, {"expert_stride", stride}, {"bytes_per_expert", stride},
            {"exact_byte_length", expert_count * stride},
        });
    }

    void split_experts(int layer = 0) {
        add_entry(layer, "ffn_gate_exps", embedding, expert_width);
        add_entry(layer, "ffn_up_exps", embedding, expert_width);
        add_entry(layer, "ffn_down_exps", expert_width, embedding);
    }

    void model(const std::string & arch, bool nextn, int top_k, bool router,
               ggml_type resident_type = GGML_TYPE_COUNT, bool fused = false) const {
        ggml_context_ptr tensors(ggml_init({1024 * 1024, nullptr, false}));
        gguf_context_ptr gguf(gguf_init_empty());
        GGML_ASSERT(tensors && gguf);
        gguf_set_val_str(gguf.get(), "general.architecture", arch.c_str());
        gguf_set_val_u32(gguf.get(), (arch + ".block_count").c_str(), nextn ? 2 : 1);
        gguf_set_val_u32(gguf.get(), (arch + ".embedding_length").c_str(), embedding);
        gguf_set_val_u32(gguf.get(), (arch + ".expert_count").c_str(), expert_count);
        gguf_set_val_u32(gguf.get(), (arch + ".expert_used_count").c_str(), top_k);
        gguf_set_val_u32(gguf.get(), (arch + ".expert_feed_forward_length").c_str(), expert_width);
        if (nextn) {
            gguf_set_val_u32(gguf.get(), (arch + ".nextn_predict_layers").c_str(), 1);
        }
        auto add = [&](ggml_tensor * t, const char * name) {
            ggml_set_name(t, name);
            std::memset(t->data, 0, ggml_nbytes(t));
            gguf_add_tensor(gguf.get(), t);
        };
        if (router) {
            add(ggml_new_tensor_2d(tensors.get(), GGML_TYPE_F32, embedding, expert_count), "blk.0.ffn_gate_inp.weight");
        }
        if (resident_type != GGML_TYPE_COUNT) {
            if (fused) {
                add(ggml_new_tensor_3d(tensors.get(), resident_type, embedding, 2 * expert_width, expert_count),
                    "blk.0.ffn_gate_up_exps.weight");
            } else {
                add(ggml_new_tensor_3d(tensors.get(), resident_type, embedding, expert_width, expert_count),
                    "blk.0.ffn_gate_exps.weight");
                add(ggml_new_tensor_3d(tensors.get(), resident_type, embedding, expert_width, expert_count),
                    "blk.0.ffn_up_exps.weight");
            }
            add(ggml_new_tensor_3d(tensors.get(), resident_type, expert_width, embedding, expert_count),
                "blk.0.ffn_down_exps.weight");
        }
        GGML_ASSERT(gguf_write_to_file(gguf.get(), (dir / "model.gguf").u8string().c_str(), false));
    }

    void check() const {
        {
            std::ofstream output(dir / "manifest.json");
            output << manifest;
            GGML_ASSERT(output.good());
        }
        llama_model_check_moe_experts((dir / "model.gguf").u8string().c_str(), dir.u8string().c_str());
    }

    void reject(const char * reason) const {
        try {
            check();
        } catch (const std::exception & error) {
            GGML_ASSERT(std::strstr(error.what(), reason));
            return;
        }
        GGML_ABORT("invalid model and expert pack pair was accepted");
    }
};

int main() {
    binding_fixture split;
    split.split_experts();
    split.model("qwen35moe", true, 1, true);
    split.check();
    split.model("qwen35moe", true, 2, true);
    split.reject("top-k");
    split.model("qwen35moe", true, 1, false);
    split.reject("ffn_gate_inp");
    split.model("qwen35moe", true, 1, true, GGML_TYPE_Q3_K);
    split.reject("type disagrees");
    split.model("qwen35moe", true, 1, true, GGML_TYPE_Q2_K);
    split.check();
    split.manifest["entries"][0]["shape"] = {expert_width, embedding, expert_count};
    split.reject("mismatched shape");
    split.manifest["entries"][0]["shape"] = {embedding, expert_width, expert_count};
    split.split_experts(1);
    split.reject("layer count");

    binding_fixture fused;
    fused.add_entry(0, "ffn_gate_up_exps", embedding, 2 * expert_width);
    fused.add_entry(0, "ffn_down_exps", expert_width, embedding);
    fused.model("qwen35moe", false, 1, true, GGML_TYPE_Q2_K, true);
    fused.check();
    fused.model("qwen35moe", false, 1, true, GGML_TYPE_Q2_K);
    fused.reject("split gate/up");
    fused.model("qwen3moe", false, 1, true);
    fused.reject("architecture");
    fused.manifest["model"]["arch"] = "qwen3moe";
    fused.reject("ffn_gate_exps");

    binding_fixture qwen3;
    qwen3.manifest["model"]["arch"] = "qwen3moe";
    qwen3.split_experts();
    qwen3.model("qwen3moe", false, 1, true);
    qwen3.check();
}
