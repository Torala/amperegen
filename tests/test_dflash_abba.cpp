#include "bench/dflash_abba.hpp"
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
