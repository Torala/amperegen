#pragma once
// Host-only paired decode experiment. No engine state or model types here.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <map>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace amperegen::abba {

struct Plan {
    std::vector<std::string> candidates{"b4", "b6"};
    int warmup = 1;
    int reps = 3;
    int tokens = 128;
};

inline int block(const std::string& arm) {
    if (arm == "b8" || arm == "control") return 8;
    if (arm == "b4") return 4;
    if (arm == "b6") return 6;
    throw std::invalid_argument("Expected b4, b6 or control");
}

inline void validate(const Plan& plan) {
    if (plan.warmup < 1 || plan.reps < 1 || plan.tokens < 16 || plan.tokens > 1024)
        throw std::invalid_argument("Require warmup/reps >= 1, max-new 16..1024");
    if (plan.candidates.empty()) throw std::invalid_argument("Empty candidate set");
    for (const auto& name : plan.candidates) {
        block(name);
        if (name == "b8" || std::count(plan.candidates.begin(), plan.candidates.end(), name) != 1)
            throw std::invalid_argument("Duplicate arm " + name);
    }
}

struct Sample {
    double seconds;
    int steps;
    int committed;
    int mismatches;
};

inline double quantile(const std::vector<double>& sorted, double q) {
    const double pos = (sorted.size() - 1) * q;
    const auto lo = static_cast<size_t>(pos);
    return sorted[lo] + (pos - lo) * (sorted[static_cast<size_t>(std::ceil(pos))] - sorted[lo]);
}

// Each run resets state and prefills the same visit. Compare every generated
// token to q=1, including warmups. The first token was produced by prefill.
template<class Decode>
void measure(const Plan& plan, int visit, Decode decode, std::ostream& out) {
    validate(plan);
    auto run = [&](const std::string& arm) {
        const auto s = decode(block(arm));
        if (s.mismatches || !std::isfinite(s.seconds) || s.seconds <= 0 ||
            s.steps <= 0 || s.committed < plan.tokens - 1 ||
            s.committed > plan.tokens - 2 + block(arm))
            throw std::runtime_error("Invalid decode or q=1 token mismatch at visit " +
                                     std::to_string(visit) + ", arm " + arm);
        return s;
    };
    for (int i = 0; i < plan.warmup; ++i) {
        run("b8");
        for (const auto& arm : plan.candidates) run(arm);
    }

    std::map<std::string, std::vector<double>> samples;
    out << std::fixed << std::setprecision(6);
    for (int r = 0; r < plan.reps; ++r) {
        auto record = [&](const std::string& arm, const std::string& key) {
            const auto s = run(arm);
            // Cap the numerator at requested output. A longer block must not
            // earn credit for extra tokens committed on the last step.
            double us = 1e6 * s.seconds / (plan.tokens - 1);
            samples[key].push_back(us);
            out << "DECODE visit=" << visit << " rep=" << r << " arm=" << arm
                << " us_token=" << us << " ms_step=" << 1e3 * s.seconds / s.steps
                << " tau=" << double(s.committed) / s.steps << " steps=" << s.steps << '\n';
            return us;
        };
        // Mirror the candidate order, pairing each sample with its nearest A.
        const double a1 = record("b8", "base1");
        for (const auto& name : plan.candidates) record(name, name);
        for (auto it = plan.candidates.rbegin(); it != plan.candidates.rend(); ++it)
            record(*it, *it);
        const double a2 = record("b8", "base2");
        for (const auto& name : plan.candidates) {
            const auto& times = samples.at(name);
            for (int i = 0; i < 2; ++i)
                out << "KI_PAIR v=" << visit << " L=0 P=dflash arm=" << name
                    << " b=" << (i == 0 ? a1 : a2) << " c=" << times[times.size()-2+i] << '\n';
        }
    }
    for (auto& [key, times] : samples) {
        std::sort(times.begin(), times.end());
        const bool baseline = key == "base1" || key == "base2";
        out << "KI v=" << visit << " L=0 P=dflash arm=" << (baseline ? "b8" : key)
            << " us=" << quantile(times, .5) << " lo=" << times.front() << " hi=" << times.back()
            << " p10=" << quantile(times, .1) << " p90=" << quantile(times, .9)
            << " exact=1 role=" << (baseline ? key : "cand") << '\n';
    }
    out.flush();
}

} // namespace amperegen::abba
