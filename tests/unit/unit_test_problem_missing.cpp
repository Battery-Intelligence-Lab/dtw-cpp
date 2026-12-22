/**
 * @file unit_test_problem_missing.cpp
 * @brief Tests for Problem::missing_strategy wiring (Error / ZeroCost / Interpolate).
 *
 * @author Volkan Kumtepeli
 * @date 02 Apr 2026
 */

#include <dtwc.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstring>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

using Catch::Matchers::ContainsSubstring;

namespace {
#ifdef _OPENMP
struct OmpThreadLimitGuard {
  int previous{omp_get_max_threads()};
  ~OmpThreadLimitGuard() { omp_set_num_threads(previous); }
};
#endif
} // namespace

static bool is_nan_bits(double d)
{
  uint64_t bits;
  std::memcpy(&bits, &d, sizeof(bits));
  return (bits & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL
      && (bits & 0x000FFFFFFFFFFFFFULL) != 0;
}

TEST_CASE("Problem: MissingStrategy::Error throws on the caller thread",
          "[problem][missing][m40]")
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  dtwc::Data data;
  data.p_vec   = { {1.0, 2.0, 3.0}, {1.0, nan, 3.0} };
  data.p_names = { "a", "b" };

#ifdef _OPENMP
  OmpThreadLimitGuard thread_guard;
#endif
  for (const int threads : {1, 4}) {
    DYNAMIC_SECTION("OMP threads=" << threads) {
#ifdef _OPENMP
      omp_set_num_threads(threads);
#else
      (void)threads;
#endif
      dtwc::Problem prob;
      prob.set_data(data);
      prob.set_missing_strategy(dtwc::core::MissingStrategy::Error);
      prob.set_verbose(false);

      REQUIRE_THROWS_AS(prob.fill_distance_matrix(), dtwc::InvalidInput);
      REQUIRE_THROWS_WITH(prob.fill_distance_matrix(),
        ContainsSubstring("series 'b' (index 1)[1] is NaN"));
      CHECK_FALSE(prob.is_distance_matrix_filled());
      // Rejected before the matrix is allocated: no pair was computed.
      CHECK(prob.distance_matrix().count_computed() == 0);
    }
  }
}

// An all-NaN series under Interpolate used to surface as a raw
// "interpolate_linear: all values are NaN" thrown from the per-pair lambda and
// rethrown by run_openmp. It is now rejected by the serial pre-scan in
// fill_distance_matrix, which can name the offending series. The invariant this
// case guards is unchanged: the failed fill must not publish a full cache.
// (run_openmp's own rethrow contract is covered directly by
// unit_test_parallelisation.cpp, "run_openmp rethrows a task's failure ...".)
TEST_CASE("Problem: a rejected fill does not publish a full cache",
          "[problem][missing][m40]")
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
#ifdef _OPENMP
  OmpThreadLimitGuard thread_guard;
#endif
  for (const int threads : {1, 4}) {
    DYNAMIC_SECTION("OMP threads=" << threads) {
#ifdef _OPENMP
      omp_set_num_threads(threads);
#else
      (void)threads;
#endif
      dtwc::Data data;
      data.p_vec = {
        {0.0, 1.0, 2.0},
        {nan, nan, nan},
        {2.0, 1.0, 0.0},
        {4.0, 5.0, 6.0}
      };
      data.p_names = {"ordinary", "all-missing", "reverse", "offset"};
      dtwc::Problem prob;
      prob.set_data(std::move(data));
      prob.set_missing_strategy(dtwc::core::MissingStrategy::Interpolate);
      prob.set_verbose(false);

      REQUIRE_THROWS_WITH(prob.fill_distance_matrix(),
        ContainsSubstring("'all-missing' (index 1) has no observed value"));
      CHECK_FALSE(prob.is_distance_matrix_filled());
      // Rejected before the matrix is allocated: no pair was computed.
      CHECK(prob.distance_matrix().count_computed() == 0);
    }
  }
}

TEST_CASE("Problem: ordinary and ZeroCost distance fingerprints survive exception hardening",
          "[problem][missing][m40]")
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
#ifdef _OPENMP
  OmpThreadLimitGuard thread_guard;
#endif
  for (const int threads : {1, 4}) {
    DYNAMIC_SECTION("OMP threads=" << threads) {
#ifdef _OPENMP
      omp_set_num_threads(threads);
#else
      (void)threads;
#endif
      std::vector<std::vector<double>> ordinary{
        {0.0, 1.0, 2.0}, {0.0, 2.0, 2.0}, {2.0, 1.0, 0.0}
      };
      auto missing = ordinary;
      dtwc::Problem standard;
      standard.set_data(dtwc::Data(
        std::move(ordinary), std::vector<std::string>{"a", "b", "c"}));
      standard.set_verbose(false);
      standard.fill_distance_matrix();
      CHECK(standard.dist_by_ind(0, 1) == 1.0);
      CHECK(standard.dist_by_ind(0, 2) == 4.0);
      CHECK(standard.dist_by_ind(1, 2) == 5.0);
      CHECK(standard.is_distance_matrix_filled());

      missing[1][1] = nan;
      dtwc::Problem zero_cost;
      zero_cost.set_data(dtwc::Data(
        std::move(missing), std::vector<std::string>{"a", "b", "c"}));
      zero_cost.set_missing_strategy(dtwc::core::MissingStrategy::ZeroCost);
      zero_cost.set_verbose(false);
      zero_cost.fill_distance_matrix();
      CHECK(zero_cost.dist_by_ind(0, 1) == 0.0);
      CHECK(zero_cost.dist_by_ind(0, 2) == 4.0);
      CHECK(zero_cost.dist_by_ind(1, 2) == 4.0);
      CHECK(zero_cost.is_distance_matrix_filled());
    }
  }
}

TEST_CASE("Problem: MissingStrategy::ZeroCost computes finite distances", "[problem][missing]")
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  dtwc::Data data;
  data.p_vec   = { {1.0, 2.0, 3.0}, {1.0, nan, 3.0}, {4.0, 5.0, 6.0} };
  data.p_names = { "a", "b", "c" };

  dtwc::Problem prob;
  prob.set_data(std::move(data));
  prob.set_missing_strategy(dtwc::core::MissingStrategy::ZeroCost);
  prob.set_verbose(false);
  prob.fill_distance_matrix();

  const double d01 = prob.dist_by_ind(0, 1);
  REQUIRE(d01 >= 0.0);
  REQUIRE_FALSE(is_nan_bits(d01));

  // ZeroCost: NaN position contributes 0, so d(a,b) should be less than d(a,c)
  const double d02 = prob.dist_by_ind(0, 2);
  REQUIRE(d01 < d02);
}

TEST_CASE("Problem: MissingStrategy::Interpolate fills NaN and computes", "[problem][missing]")
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  dtwc::Data data;
  data.p_vec   = { {1.0, 2.0, 3.0}, {1.0, nan, 3.0} };
  data.p_names = { "a", "b" };

  dtwc::Problem prob;
  prob.set_data(std::move(data));
  prob.set_missing_strategy(dtwc::core::MissingStrategy::Interpolate);
  prob.set_verbose(false);
  prob.fill_distance_matrix();

  // After interpolation, b becomes {1.0, 2.0, 3.0} — identical to a
  const double d01 = prob.dist_by_ind(0, 1);
  REQUIRE(d01 < 1e-10);
}

TEST_CASE("Problem: No NaN with Error strategy works normally", "[problem][missing]")
{
  dtwc::Data data;
  data.p_vec   = { {1.0, 2.0, 3.0}, {4.0, 5.0, 6.0} };
  data.p_names = { "a", "b" };

  dtwc::Problem prob;
  prob.set_data(std::move(data));
  prob.set_missing_strategy(dtwc::core::MissingStrategy::Error);
  prob.set_verbose(false);
  prob.fill_distance_matrix();

  const double d = prob.dist_by_ind(0, 1);
  REQUIRE(d > 0.0);
}

// ZeroCost and AROW give such a series distance 0 to every other: it would be every cluster's best medoid.
TEST_CASE("Problem: a series with no observed value is refused under every missing-data strategy",
          "[problem][missing]")
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const auto missing : { dtwc::core::MissingStrategy::ZeroCost, dtwc::core::MissingStrategy::AROW,
                              dtwc::core::MissingStrategy::Interpolate }) {
    dtwc::Data data;
    data.p_vec = { { 0.0, 1.0, 2.0 }, { nan, nan, nan }, { 2.0, 1.0, 0.0 } };
    data.p_names = { "ordinary", "all-missing", "reverse" };
    dtwc::Problem prob;
    prob.set_data(std::move(data));
    prob.set_missing_strategy(missing);
    prob.set_verbose(false);
    REQUIRE_THROWS_WITH(prob.fill_distance_matrix(),
                        ContainsSubstring("'all-missing' (index 1) has no observed value")
                          && ContainsSubstring("drop the series"));
    CHECK(prob.distance_matrix().count_computed() == 0);
  }

  // Two channels, one of them dead: AROW takes every step as missing, ZeroCost still reads the other channel.
  dtwc::Data data;
  data.ndim = 2;
  data.p_vec = { { 0, 0, 1, 1 }, { nan, 1, nan, 2 }, { 9, 9, 9, 9 } };
  data.p_names = { "ordinary", "one-channel", "far" };
  dtwc::Problem prob;
  prob.set_data(std::move(data));
  prob.set_verbose(false);
  prob.set_missing_strategy(dtwc::core::MissingStrategy::AROW);
  REQUIRE_THROWS_WITH(prob.fill_distance_matrix(), ContainsSubstring("'one-channel' (index 1) has no observed value"));
  prob.set_missing_strategy(dtwc::core::MissingStrategy::ZeroCost);
  REQUIRE_NOTHROW(prob.fill_distance_matrix());
  CHECK(prob.dist_by_ind(1, 2) == 15.0); // |1 - 9| + |2 - 9|
}
