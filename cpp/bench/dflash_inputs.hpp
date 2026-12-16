#pragma once
#include "bench/dflash_abba.hpp"
#include "server/tokenizer.hpp"
#include "model/qwen4_config.hpp"
#include <charconv>
#include <fstream>
#include <sstream>

namespace amperegen::abba {

struct Inputs {
    Plan plan;
    std::string model, draft, visits;
    bool plan_only = false;
    std::vector<std::vector<int32_t>> prompts;
};

// Keep the probe's CLI separate from the historical test runner flags.
inline Inputs inputs(int argc, char** argv) {
    Inputs in;
    auto integer = [](const std::string& s) {
        int n = 0;
        const auto [end, ec] = std::from_chars(s.data(), s.data()+s.size(), n);
        if (ec != std::errc{} || end != s.data()+s.size())
            throw std::invalid_argument("Invalid integer " + s);
        return n;
    };
    for (int i = 2; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--plan-only") { in.plan_only = true; continue; }
        if (++i >= argc) throw std::invalid_argument("Missing value for " + key);
        const std::string value = argv[i];
        if (key == "--model-dir") in.model = value;
        else if (key == "--draft-dir") in.draft = value;
        else if (key == "--visit-file") in.visits = value;
        else if (key == "--reps") in.plan.reps = integer(value);
        else if (key == "--warmup") in.plan.warmup = integer(value);
        else if (key == "--max-new") in.plan.tokens = integer(value);
        else if (key == "--cands") {
            in.plan.candidates.clear();
            if (value.empty() || value.back() == ',') throw std::invalid_argument("Empty candidate");
            std::istringstream names(value);
            for (std::string arm; std::getline(names, arm, ',');) in.plan.candidates.push_back(arm);
        } else if (!(key == "--base" && value == "b8") && !(key == "--proj" && value == "dflash"))
            throw std::invalid_argument("Unsupported option/value " + key + " " + value);
    }
    validate(in.plan);
    if (in.model.empty() || in.draft.empty() || in.visits.empty())
        throw std::invalid_argument("Require --model-dir MODEL --draft-dir DRAFT --visit-file TEXT");
    if (!std::ifstream(in.draft + "/config.json") || !std::ifstream(in.draft + "/model.safetensors"))
        throw std::runtime_error("Missing draft model files");

    std::ifstream f(in.visits);
    if (!f) throw std::runtime_error("Cannot open " + in.visits);
    NativeTokenizer tokenizer;
    std::string err;
    if (!tokenizer.load_from_model_dir(in.model, &err)) throw std::runtime_error(err);
    Json kwargs = Json::Object{{"enable_thinking", false}};
    for (std::string text; std::getline(f, text);) {
        if (!text.empty() && text.back() == '\r') text.pop_back();
        if (text.find_first_not_of(" \t") == std::string::npos) continue;
        Json messages = Json::Array{Json::Object{{"role", "user"}, {"content", text}}};
        auto ids = tokenizer.render_chat(messages, nullptr, &kwargs).token_ids;
        // The test runner has 512 KV blocks and a 4096-entry context-slot array.
        // Keep prompt plus worst-case final speculative step within 4096.
        if (ids.empty() || ids.size() + in.plan.tokens + 8 > 4096)
            throw std::runtime_error("Visit exceeds probe context budget or is empty");
        for (int id : ids)
            if (id < 0 || id >= Qwen4Config::VOCAB_SIZE) throw std::runtime_error("Token out of range");
        in.prompts.push_back(std::move(ids));
    }
    if (f.bad() || in.prompts.empty()) throw std::runtime_error("No readable visits");
    return in;
}

} // namespace amperegen::abba
