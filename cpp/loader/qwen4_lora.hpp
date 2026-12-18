#pragma once
#include "loader/safetensors.hpp"
#include "server/json_lite.hpp"
#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <set>

namespace amperegen {
// Startup only. read() returns storage valid until the next call.
class Qwen4Lora {
    SafetensorsFile adapter_;
    std::map<std::string, std::string> pending_;
    std::vector<uint16_t> scratch_;
    int rank_ = 0, merged_ = 0;
    float multiplier_ = 0;
    size_t changed_ = 0;

    static void require(bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error("Qwen4 LoRA: " + what);
    }
    static void validate(const TensorInfo& t, DType type, int rows, int cols) {
        require(t.dtype == type && t.shape == std::vector<int64_t>{rows, cols} &&
                t.nbytes() == size_t(rows) * cols * dtype_size(type), "dtype/shape/size mismatch: " + t.name);
    }
public:
    Qwen4Lora(const SafetensorsShards& base, const std::string& dir, float scale) {
        if (dir.empty()) return;
        std::ifstream in(dir + "/adapter_config.json");
        require(in.good(), "cannot read adapter_config.json");
        auto cfg = Json::parse(std::string(std::istreambuf_iterator<char>(in), {}));
        require(cfg["peft_type"].as_string_or("") == "LORA" &&
                cfg["base_model_name_or_path"].as_string_or("") == "Qwen/Qwen4-35B-A3B" &&
                cfg["bias"].as_string_or("") == "none", "expected bias-free Qwen/Qwen4-35B-A3B PEFT LoRA");
        for (auto k : {"use_dora", "use_rslora", "fan_in_fan_out", "lora_bias", "use_qalora", "use_bdlora"})
            require(cfg[k].is_null() || !cfg[k].as_bool(true), std::string("unsupported ") + k);
        for (auto k : {"rank_pattern", "alpha_pattern"})
            require(cfg[k].is_null() || (cfg[k].is_object() && cfg[k].as_object().empty()), k);
        for (auto k : {"modules_to_save", "alora_invocation_tokens", "target_parameters", "layer_replication",
                       "trainable_token_indices", "layers_to_transform", "exclude_modules"})
            require(cfg[k].is_null(), k);
        std::set<std::string> targets;
        for (const auto& m : cfg.at("target_modules").as_array()) targets.insert(m.as_string());
        require(targets == std::set<std::string>{"q_proj", "k_proj", "v_proj", "o_proj"}, "expected Q/K/V/O");
        require(cfg["r"].is_int() && cfg["r"].as_int() > 0 && cfg["r"].as_int() <= 256, "invalid rank");
        rank_ = int(cfg["r"].as_int());
        multiplier_ = cfg["lora_alpha"].as_double() / rank_ * scale;
        require(scale > 0 && multiplier_ > 0 && std::isfinite(multiplier_), "invalid alpha or scale");
        adapter_.open(dir + "/adapter_model.safetensors");
        require(adapter_.tensors().size() == 80, "expected exactly 40 A/B pairs");
        for (int l = 3; l < 40; l += 4) {
            for (const auto& target : targets) {
                std::string key = "model.language_model.layers." + std::to_string(l) + ".self_attn." + target;
                auto stem = "base_model.model." + key + ".lora_";
                int rows = target == "q_proj" ? 8192 : target == "o_proj" ? 2048 : 512;
                int cols = target == "o_proj" ? 4096 : 2048;
                validate(base.info(key + ".weight"), DType::BF16, rows, cols);
                validate(adapter_.info(stem + "A.weight"), DType::FP32, rank_, cols);
                validate(adapter_.info(stem + "B.weight"), DType::FP32, rows, rank_);
                pending_.emplace(key + ".weight", stem);
            }
        }
    }

    // Row-major FP32 B @ A. Keep columns contiguous for automatic SIMD.
    static size_t merge(uint16_t* out, const uint8_t* base, const float* a, const float* b,
                        int rows, int cols, int rank, float multiplier) {
        size_t changed = 0;
        std::vector<float> acc(cols);
        for (int i = 0; i < rows; ++i) {
            std::fill(acc.begin(), acc.end(), 0.f);
            for (int r = 0; r < rank; ++r) {
                const float weight = b[i*rank + r];
                for (int j = 0; j < cols; ++j) acc[j] += weight * a[r*cols + j];
            }
            for (int j = 0; j < cols; ++j) {
                int k = i*cols + j;
                uint16_t orig;
                std::memcpy(&orig, base + 2*k, 2);
                float value = std::bit_cast<float>(uint32_t(orig) << 16) + multiplier * acc[j];
                uint32_t bits = std::bit_cast<uint32_t>(value);
                // BF16 round to nearest, ties to even.
                out[k] = (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
                if (!std::isfinite(value) || (out[k] & 0x7f80) == 0x7f80)
                    throw std::runtime_error("Non-finite LoRA merge result");
                changed += orig != out[k];
            }
        }
        return changed;
    }

    const uint8_t* read(const SafetensorsShards& base, const std::string& name) {
        auto src = base.data_ptr(name);
        auto it = pending_.find(name);
        if (it == pending_.end()) return src;
        auto load = [&](const std::string& key) {
            std::vector<float> t(adapter_.info(key).numel());
            std::memcpy(t.data(), adapter_.data_ptr(key), t.size() * sizeof(float));
            return t;
        };
        auto a = load(it->second + "A.weight"), b = load(it->second + "B.weight");
        const auto& t = base.info(name);
        scratch_.resize(t.numel());
        changed_ += merge(scratch_.data(), src, a.data(), b.data(), t.shape[0], t.shape[1], rank_, multiplier_);
        pending_.erase(it);
        ++merged_;
        return reinterpret_cast<const uint8_t*>(scratch_.data());
    }

    void finish(bool check_only = false) const {
        if (!rank_) return;
        require(pending_.empty() && merged_ == 40 && changed_ > 0, "incomplete or ineffective BF16 merge");
        fprintf(stderr, "[lora] %s projections=%d rank=%d multiplier=%.8g changed_bf16=%zu\n",
                check_only ? "CPU check only" : "loaded", merged_, rank_, multiplier_, changed_);
    }

    void check(const SafetensorsShards& base) {
        require(rank_ > 0, "adapter required");
        while (!pending_.empty()) {
            auto name = pending_.begin()->first;
            read(base, name);
        }
        finish(true);
    }
};
} // namespace amperegen
