/**
 * @file unit_test_distance_sampling_weights.cpp
 * @brief Direct contract tests for the rejection paths of `dtwc::core::kmedoids_pp`.
 *
 * `kmedoids_pp` (dtwc/core/distance_sampling_weights.hpp) is the one D-sampling
 * loop behind `dtwc::init::Kmeanspp`, `dtwc::fast_pam` and barycenter k-means.
 * Those routes are covered behaviourally in unit_test_clustering_algorithms.cpp
 * and unit_test_fast_pam.cpp, but they only ever reach the seam through a
 * distance matrix, so they cannot pin the rejection paths. This file pins them.
 *
 * @author Volkan Kumtepeli
 * @date 23 Jul 2026
 */

#include <core/distance_sampling_weights.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <limits>
#include <random>
#include <string>

using Catch::Matchers::ContainsSubstring;

namespace {

// Distinctive on purpose: the throwing cases assert this exact string reaches the
// message, which is what makes a failed initialisation attributable to its route.
const std::string kCaller = "unit::d_sampling_probe";

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

} // namespace

// Entry point: dtwc::core::kmedoids_pp.
TEST_CASE("kmedoids_pp rejects non-finite distances and non-finite weight totals",
          "[core][distance_sampling][kmedoids_pp][validation]")
{
  constexpr dtwc::index_t N = 4;
  constexpr dtwc::index_t k = 2;

  SECTION("NaN distance is rejected")
  {
    std::mt19937_64 rng(42);
    const auto nan_dist = [](dtwc::index_t c, dtwc::index_t i) {
      return c == i ? 0.0 : (i == (c + 1) % N ? kNaN : 1.0);
    };
    CHECK_THROWS_AS(dtwc::core::kmedoids_pp(N, k, rng, nan_dist, kCaller), dtwc::InvalidInput);
    std::mt19937_64 rng_msg(42);
    CHECK_THROWS_WITH(dtwc::core::kmedoids_pp(N, k, rng_msg, nan_dist, kCaller),
                      ContainsSubstring("initialization distance must be finite"));
    std::mt19937_64 rng_caller(42);
    CHECK_THROWS_WITH(dtwc::core::kmedoids_pp(N, k, rng_caller, nan_dist, kCaller),
                      ContainsSubstring(kCaller));
  }

  SECTION("positive and negative infinity distances are rejected")
  {
    for (const double inf_val : { kInf, -kInf }) {
      std::mt19937_64 rng(7);
      const auto inf_dist = [inf_val](dtwc::index_t c, dtwc::index_t i) {
        return c == i ? 0.0 : (i == (c + 1) % N ? inf_val : 1.0);
      };
      CHECK_THROWS_AS(dtwc::core::kmedoids_pp(N, k, rng, inf_dist, kCaller), dtwc::InvalidInput);
      std::mt19937_64 rng_msg(7);
      CHECK_THROWS_WITH(dtwc::core::kmedoids_pp(N, k, rng_msg, inf_dist, kCaller),
                        ContainsSubstring("initialization distance must be finite"));
    }
  }

  SECTION("finite distances whose sum overflows to infinity are rejected")
  {
    std::mt19937_64 rng(99);
    const auto huge_dist = [](dtwc::index_t c, dtwc::index_t i) {
      return c == i ? 0.0 : 1e308;
    };
    CHECK_THROWS_AS(dtwc::core::kmedoids_pp(N, k, rng, huge_dist, kCaller), dtwc::InvalidInput);
    std::mt19937_64 rng_msg(99);
    CHECK_THROWS_WITH(dtwc::core::kmedoids_pp(N, k, rng_msg, huge_dist, kCaller),
                      ContainsSubstring("initialization weight total is non-finite"));
    std::mt19937_64 rng_caller(99);
    CHECK_THROWS_WITH(dtwc::core::kmedoids_pp(N, k, rng_caller, huge_dist, kCaller),
                      ContainsSubstring(kCaller));
  }
}
