#include "bench/dflash_abba.hpp"
#include "scheduler/qwen4_policy.hpp"
#include <gtest/gtest.h>
#include <sstream>

using namespace amperegen::abba;

TEST(DFlashAbba, MirrorsArmsAndExcludesWarmupAndExtraCommits) {
    Plan plan{{"b4", "b6"}, 1, 1, 16};
    std::ostringstream out;
    std::vector<int> calls;
    measure(plan, 3, [&](int b) {
        calls.push_back(b);
        return Sample{calls.size() <= 3 ? 1. : .015, 6, 16, 0};
    }, out);
    EXPECT_EQ(calls, (std::vector<int>{8,4,6, 8,4,6,6,4,8}));
    const auto data = out.str();
    EXPECT_NE(data.find("KI v=3 L=0 P=dflash arm=b4 us=1000.000000"), std::string::npos);
    EXPECT_NE(data.find("KI_PAIR v=3 L=0 P=dflash arm=b6 b=1000.000000 c=1000.000000"), std::string::npos);
    EXPECT_NE(data.find("exact=1 role=base1"), std::string::npos);
    EXPECT_NE(data.find("exact=1 role=base2"), std::string::npos);
    EXPECT_EQ(std::count(data.begin(), data.end(), '\n'), 6+4+4);
}

TEST(DFlashAbba, RejectsParityFailureInWarmupOrMeasurement) {
    for (int bad_call : {1, 3, 4, 7, 9}) {
        std::ostringstream out;
        int calls = 0;
        EXPECT_THROW(measure(Plan{}, 1, [&](int) {
            return Sample{.5, 60, 128, ++calls == bad_call};
        }, out), std::runtime_error);
        EXPECT_EQ(out.str().find("exact=1"), std::string::npos);
    }
}

TEST(DFlashAbba, RejectsInvalidPlansAndTimings) {
    for (auto names : std::vector<std::vector<std::string>>{{}, {"b8"}, {"b4","b4"}, {"b9"}})
        EXPECT_THROW(validate(Plan{names}), std::invalid_argument);
    EXPECT_THROW(validate(Plan{{"b4"}, 0, 2, 16}), std::invalid_argument);
    EXPECT_THROW(validate(Plan{{"b4"}, 1, 0, 16}), std::invalid_argument);
    EXPECT_THROW(validate(Plan{{"b4"}, 1, 1, 8}), std::invalid_argument);
    std::ostringstream out;
    EXPECT_THROW(measure(Plan{}, 1, [](int) {
        return Sample{NAN, 50, 128, 0};
    }, out), std::runtime_error);
}

TEST(DFlashAbba, ControlUsesBaselineAndPairsBothDirections) {
    std::ostringstream out;
    int calls = 0;
    measure(Plan{{"control"},1,1,16}, 1, [&](int b) {
        EXPECT_EQ(b, 8);
        return Sample{(++calls)*.015, 5, 15, 0};
    }, out);
    EXPECT_NE(out.str().find("arm=control b=3000.000000 c=4000.000000"), std::string::npos);
    EXPECT_NE(out.str().find("arm=control b=6000.000000 c=5000.000000"), std::string::npos);
    EXPECT_NE(out.str().find("arm=control us=4500.000000"), std::string::npos);
}

TEST(Qwen4Policy, GreedyVerifyWidth) {
    using amperegen::q4_verify_width;
    for (int b : {2,4,6,8}) {
        for (int n=1; n<=16; ++n) {
            EXPECT_EQ(q4_verify_width(b,n,false,true), b);
            EXPECT_EQ(q4_verify_width(b,n,true,false), b);
            const int w = q4_verify_width(b,n,true,true);
            EXPECT_EQ(w, n==2 ? std::min(b,4) : (n==3 || n==4) ? 2 : b);
        }
    }
}

TEST(Qwen4Policy, DefaultCompactPolicyKeepsSingleRequestWidth) {
    for (int block : {2,4,6,8}) {
        EXPECT_EQ(amperegen::q4_verify_width(block,1,amperegen::q4_compact_verify_default,true,amperegen::q4_compact_verify_default_max_batch), block);
        EXPECT_EQ(amperegen::q4_verify_width(block,2,amperegen::q4_compact_verify_default,true,amperegen::q4_compact_verify_default_max_batch), std::min(block,4));
        EXPECT_EQ(amperegen::q4_verify_width(block,4,amperegen::q4_compact_verify_default,true,amperegen::q4_compact_verify_default_max_batch), std::min(block,2));
        EXPECT_EQ(amperegen::q4_verify_width(block,5,amperegen::q4_compact_verify_default,true,amperegen::q4_compact_verify_default_max_batch), block);
        EXPECT_EQ(amperegen::q4_verify_width(block,8,true,true,8), std::min(block,2));
    }
}

TEST(Qwen4Policy, LongPrefillAtUnalignedOffsets) {
    for (int n : {65535,65536,65537,84829,84841}) {
        for (int off : {0,257,65533}) {
            while (off<n) {
                int step=amperegen::q4_prefill_limit(std::min(4096,n-off),off);
                ASSERT_GT(step,0);
                ASSERT_LE(step, off>=65536 ? 1024 : std::min(4096,65536-off));
                off+=step;
            }
            EXPECT_EQ(off,n);
        }
    }
}
