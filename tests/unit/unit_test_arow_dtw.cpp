/**
 * @file unit_test_arow_dtw.cpp
 * @brief Unit tests for DTW-AROW (steps at a missing value are diagonal, the sum scaled for the missing samples).
 *
 * Reference: Yurtman, A., Soenen, J., Meert, W. & Blockeel, H. (2023).
 *            "Estimating DTW Distance Between Time Series with Missing Data."
 *            ECML-PKDD 2023, LNCS 14173.
 *
 * @author Volkan Kumtepeli
 * @date 02 Apr 2026
 */

#include <dtwc.hpp>

#include "../support/missing_dtw_oracle.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <limits>
#include <utility>
#include <vector>

using Catch::Matchers::WithinAbs;
using namespace dtwc;

static constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

/// The path sums of the masked pairs are exact, their scaling is not: compilers may order path * (n / m) either way.
static bool same_scaled(double got, double want)
{
  if (std::isinf(want)) return got == std::numeric_limits<double>::max();
  return std::abs(got - want) <= 1e-15 * want;
}

TEST_CASE("dtwAROW_banded, band -1: hand-computed, nonzero with NaN", "[arow_dtw]")
{
  // Every step from y[0] = NaN is diagonal: the path is (0,0), (1,1), its sum 0 + |2-5| = 3.
  // Three of the four samples are observed: 3 * 4/3 = 4.
  std::vector<double> x{ 1, 2 };
  std::vector<double> y{ NaN, 5 };

  REQUIRE_THAT(dtwAROW_banded(x, y), WithinAbs(4.0, 1e-12));
}

TEST_CASE("dtwAROW_banded: a gap at an end is not stretched, whichever end it is", "[arow_dtw]")
{
  // The NaN takes one 100; the 0 meets the other two and the last 0: 200, times 6/5.
  const std::vector<double> x{ NaN, 0 }, y{ 100, 100, 100, 0 };
  const std::vector<double> x_reversed{ 0, NaN }, y_reversed{ 0, 100, 100, 100 };
  REQUIRE_THAT(dtwAROW_banded(x, y), WithinAbs(240.0, 1e-12));
  REQUIRE_THAT(dtwAROW_banded(x_reversed, y_reversed), WithinAbs(240.0, 1e-12));
}

TEST_CASE("dtwAROW_banded on float32: the float64 distance rounded, and an overflow is not 'no path'", "[arow_dtw]")
{
  namespace ts = dtwc::test_support;
  ts::for_each_masked_pair([](const std::vector<double>& x, const std::vector<double>& y) {
    const std::vector<float> xf(x.begin(), x.end()), yf(y.begin(), y.end());
    const double want = ts::missing_dtw_oracle(ts::MissingRule::AROW, x, y, true);
    const float got = dtwAROW_banded(xf, yf, -1, core::MetricType::SquaredL2);
    CAPTURE(x, y);
    if (std::isinf(want)) CHECK(got == std::numeric_limits<float>::max());
    else CHECK_THAT(got, Catch::Matchers::WithinRel(static_cast<float>(want), 1e-6f));
  });

  // (1e20)^2 exceeds the largest float; the pair has a path, so the sum is infinite, not max().
  const std::vector<float> big{ 1e20f, 1e20f }, zero{ 0.0f, 0.0f };
  CHECK(std::isinf(dtwAROW_banded(big, zero, -1, core::MetricType::SquaredL2)));
}

TEST_CASE("AROW: series of different lengths may have no path; a collection refuses the pair", "[arow_dtw]")
{
  const std::vector<double> x{ 1, NaN }, y{ NaN, 2, NaN }; // no two observed neighbours to step between
  CHECK(dtwAROW_banded(x, y) == std::numeric_limits<double>::max());

  dtwc::Problem prob;
  prob.set_data(dtwc::Data(std::vector<std::vector<double>>{ x, y }, { "x", "y" }));
  prob.set_missing_strategy(dtwc::core::MissingStrategy::AROW);
  CHECK_THROWS_WITH(prob.fill_distance_matrix(),
                    Catch::Matchers::ContainsSubstring("no warping path fits a pair of series of 2 and 3 steps"));
}

TEST_CASE("dtwAROW_banded, band -1: empty vectors return maxValue", "[arow_dtw][edge]")
{
  std::vector<double> x{ 1, 2, 3 };
  std::vector<double> empty{};
  constexpr double maxValue = std::numeric_limits<double>::max();

  REQUIRE(dtwAROW_banded(x, empty) == maxValue);
  REQUIRE(dtwAROW_banded(empty, x) == maxValue);
}

TEST_CASE("dtwAROW_banded, band -1: identical series gives zero", "[arow_dtw][edge]")
{
  std::vector<double> x{ 1, 2, 3, 4, 5 };
  REQUIRE_THAT(dtwAROW_banded(x, x), WithinAbs(0.0, 1e-15));
}

TEST_CASE("dtwAROW_banded, band -1: single-element series", "[arow_dtw][edge]")
{
  std::vector<double> x{ 5.0 };
  std::vector<double> y{ 3.0 };
  std::vector<double> y_nan{ NaN };

  REQUIRE_THAT(dtwAROW_banded(x, y), WithinAbs(2.0, 1e-12));
  REQUIRE_THAT(dtwAROW_banded(x, y_nan), WithinAbs(0.0, 1e-15));
}

TEST_CASE("MV AROW: a step with a NaN in any channel is missing", "[arow_dtw][mv]")
{
  // Two channels, three steps; x misses channel 0 at step 1. Its observed channel 1 (9 against 0)
  // does not count either: the diagonal costs 0 there and the last step |3-1| + |0-0| = 2 (squared
  // 4, Euclidean 2). Five of the six samples are observed: times 6/5.
  const std::vector<double> x{ 0, 0, NaN, 9, 3, 0 }, y{ 0, 0, 0, 0, 1, 0 };
  using dtwc::core::MetricType;
  for (const auto [metric, want] : { std::pair{ MetricType::L1, 2.4 }, { MetricType::SquaredL2, 4.8 },
                                     { MetricType::L2, 2.4 } }) {
    dtwc::Problem prob;
    prob.set_data(dtwc::Data(std::vector<std::vector<double>>{ x, y }, { "x", "y" }, 2));
    prob.set_missing_strategy(dtwc::core::MissingStrategy::AROW);
    prob.set_metric(metric);
    prob.fill_distance_matrix();
    CHECK_THAT(prob.dist_by_ind(0, 1), WithinAbs(want, 1e-12));
    CHECK_THAT(dtwAROW_banded_mv(x.data(), 3, y.data(), 3, 2, -1, metric), WithinAbs(want, 1e-12));
  }
}

TEST_CASE("Problem::set_missing_strategy(AROW) selects the AROW kernel for the fill",
          "[arow_dtw][problem][setter]")
{
  const std::vector<double> x{ 1.0, 2.0, 3.0 };
  const std::vector<double> y_nan{ 1.0, NaN, 3.0 };

  dtwc::Data data;
  data.p_vec   = { x, y_nan };
  data.p_names = { "x", "y_nan" };

  dtwc::Problem prob;
  prob.set_data(std::move(data));
  prob.set_verbose(false);
  REQUIRE_NOTHROW(prob.set_missing_strategy(dtwc::core::MissingStrategy::AROW));
  CHECK(prob.missing_strategy() == dtwc::core::MissingStrategy::AROW);
  prob.fill_distance_matrix();

  // The Problem's bound kernel and the free function are separate code paths.
  REQUIRE_THAT(prob.dist_by_ind(0, 1), WithinAbs(dtwAROW_banded(x, y_nan), 1e-12));
}

TEST_CASE("DTW-AROW kernels equal the recurrence for every NaN pattern, in both argument orders",
          "[arow_dtw][oracle]")
{
  namespace ts = dtwc::test_support;
  std::size_t pairs = 0;
  ts::for_each_masked_pair([&](const std::vector<double>& x, const std::vector<double>& y) {
    ++pairs;
    CAPTURE(x, y);
    for (const bool squared : { false, true }) {
      const auto metric = squared ? core::MetricType::SquaredL2 : core::MetricType::L1;
      const auto want = [&](int band) {
        return ts::missing_dtw_oracle(ts::MissingRule::AROW, x, y, squared, band);
      };
      // AROW admits fewer paths than ZeroCost and scales the sum up, so it is never below it.
      const double zero_cost = ts::missing_dtw_oracle(ts::MissingRule::ZeroCost, x, y, squared);
      for (const bool swapped : { false, true }) {
        const auto& a = swapped ? y : x;
        const auto& b = swapped ? x : y;
        CHECK(dtwAROW_banded(a, b, -1, metric) >= zero_cost);
        for (const int band : { -1, 0, 2, 8, 53, 100 }) // 8 and 53 bind on the two long pairs
          CHECK(same_scaled(dtwAROW_banded(a, b, band, metric), want(band)));
      }
    }
  });
  CHECK(pairs > 500);
}
