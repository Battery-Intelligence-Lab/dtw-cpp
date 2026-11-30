/**
 * @file unit_test_one_batch_pam.cpp
 * @brief Correctness, work-bound, and registered quality bands for OneBatchPAM.
 *
 * Registered bands (before execution):
 *   HARD-WORK: actual distance calls / N^2 <= (m+k)/N and the Problem's full
 *              distance matrix remains unfilled.
 *   HARD-QUALITY: on separated synthetic data, objective <= 1.05 * FasterPAM.
 *   HARD-STATE: deterministic for a fixed seed; result is written to Problem.
 *
 * @author Volkan Kumtepeli
 * @date 10 Jul 2026
 */

#include <dtwc.hpp>
#include <algorithms/one_batch_pam.hpp>
#include <core/medoid_assignment_policy.hpp>

#include "../../support/dtw_route_bound.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace dtwc;

namespace {

Problem make_problem(int n, int groups, int length = 8)
{
  std::vector<std::vector<data_t>> series;
  std::vector<std::string> names;
  series.reserve(static_cast<std::size_t>(n));
  names.reserve(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const int group = (i * groups) / n;
    const double within = static_cast<double>(i % (n / groups)) * 0.015;
    std::vector<data_t> values(static_cast<std::size_t>(length));
    for (int t = 0; t < length; ++t)
      values[static_cast<std::size_t>(t)] = group * 100.0 + within + t * (group + 1) * 0.03;
    series.push_back(std::move(values));
    names.push_back("s" + std::to_string(i));
  }
  Problem problem("one_batch_test");
  problem.set_data(Data(std::move(series), std::move(names)));
  return problem;
}

void require_valid(const core::ClusteringResult& result, int n, int k)
{
  REQUIRE(result.labels.size() == static_cast<std::size_t>(n));
  REQUIRE(result.medoid_indices.size() == static_cast<std::size_t>(k));
  REQUIRE(std::set<index_t>(result.medoid_indices.begin(), result.medoid_indices.end()).size()
          == static_cast<std::size_t>(k));
  for (index_t label : result.labels) REQUIRE(label >= 0);
  for (index_t label : result.labels) REQUIRE(label < k);
  for (index_t medoid : result.medoid_indices) REQUIRE(medoid >= 0);
  for (index_t medoid : result.medoid_indices) REQUIRE(medoid < n);
}

template <typename Function>
std::string capture_stderr(Function&& function)
{
  std::ostringstream captured;
  std::streambuf* previous = std::cerr.rdbuf(captured.rdbuf());
  try {
    function();
  } catch (...) {
    std::cerr.rdbuf(previous);
    throw;
  }
  std::cerr.rdbuf(previous);
  return captured.str();
}

// A fixed, library-independent set of random walks (integer hash, no
// <random> distribution). Steps are multiples of 0.001, which binary64 cannot
// hold, so the DTW sums are inexact and a reduction whose order followed the
// thread count would change the last bits of the cost.
template <typename T>
Data walk_data(const std::vector<std::size_t> &lengths)
{
  std::uint64_t state = 0x9E3779B97F4A7C15ull;
  const auto next = [&state] {
    state += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  };
  std::vector<std::vector<T>> series;
  std::vector<std::string> names;
  for (std::size_t i = 0; i < lengths.size(); ++i) {
    std::vector<T> walk(lengths[i]);
    double x = 0.0;
    for (T &value : walk) {
      x += (static_cast<double>(next() % 2001) - 1000.0) / 1000.0;
      value = static_cast<T>(x);
    }
    series.push_back(std::move(walk));
    names.push_back("w" + std::to_string(i));
  }
  return Data(std::move(series), std::move(names));
}

Problem make_walk_problem(int n, int length)
{
  Problem problem("one_batch_walks");
  problem.set_data(walk_data<data_t>(std::vector<std::size_t>(static_cast<std::size_t>(n),
                                                              static_cast<std::size_t>(length))));
  return problem;
}

/// Holds the OpenMP thread count at `threads` for the scope (a no-op without OpenMP).
struct ThreadCount
{
#ifdef _OPENMP
  int previous = omp_get_max_threads();
  explicit ThreadCount(int threads) { omp_set_num_threads(threads); }
  ~ThreadCount() { omp_set_num_threads(previous); }
#else
  explicit ThreadCount(int) {}
#endif
};

#ifdef _OPENMP
int workers_granted()
{
  int workers = 1;
#pragma omp parallel
  {
#pragma omp single
    workers = omp_get_num_threads();
  }
  return workers;
}
#endif

/// The scan the final assignment replaced: each point against the medoids in
/// slot order, the first strictly nearest wins, a medoid tied with another
/// serves itself, the objective is point-ordered.
template <typename Distance>
core::ClusteringResult serial_assignment(std::size_t n, const std::vector<index_t> &medoids,
                                         Distance &&distance)
{
  core::ClusteringResult result;
  result.medoid_indices = medoids;
  result.labels.assign(n, 0);
  std::vector<double> cost(n, 0.0);
  for (std::size_t point = 0; point < n; ++point) {
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t slot = 0; slot < medoids.size(); ++slot) {
      const auto medoid = static_cast<std::size_t>(medoids[slot]);
      const double d = point == medoid ? 0.0 : distance(point, medoid);
      if (d < best) { best = d; result.labels[point] = static_cast<index_t>(slot); }
    }
    cost[point] = best;
  }
  for (std::size_t slot = 0; slot < medoids.size(); ++slot) {
    const auto medoid = static_cast<std::size_t>(medoids[slot]);
    if (cost[medoid] == 0.0) result.labels[medoid] = static_cast<index_t>(slot);
  }
  result.total_cost = core::detail::ordered_medoid_objective(cost, "serial_assignment");
  return result;
}

core::ClusteringResult serial_assignment(Problem &problem, const std::vector<index_t> &medoids)
{
  const auto &dtw = problem.dtw_function();
  return serial_assignment(problem.size(), medoids, [&](std::size_t point, std::size_t medoid) {
    return dtw(problem.series(point), problem.series(medoid));
  });
}

} // namespace

TEST_CASE("OneBatchPAM stays within its fixed-batch distance budget",
          "[one_batch_pam][work]")
{
  constexpr int n = 240;
  constexpr int k = 4;
  constexpr int m = 72;
  auto problem = make_problem(n, k);

  algorithms::OneBatchPAMOptions options;
  options.n_clusters = k;
  options.batch_size = m;
  options.random_seed = 19;
  algorithms::OneBatchPAMStats stats;
  const auto result = algorithms::one_batch_pam(problem, options, &stats);

  require_valid(result, n, k);
  REQUIRE(stats.batch_size == m);
  REQUIRE(stats.distance_evaluations <= static_cast<std::uint64_t>(n) * (m + k));
  REQUIRE(stats.full_matrix_fraction <= static_cast<double>(m + k) / n);
  REQUIRE_FALSE(problem.is_distance_matrix_filled());
  REQUIRE(problem.labels() == result.labels);
  REQUIRE(problem.medoids() == result.medoid_indices);
}

TEST_CASE("OneBatchPAM computes with the Problem's variant in every worker",
          "[one_batch_pam][dtw_function][m37]")
{
  constexpr int replicas = 33; // N=66 takes the OpenMP table-build path.
  std::vector<std::vector<data_t>> series;
  std::vector<std::string> names;
  series.reserve(2 * replicas);
  names.reserve(2 * replicas);
  for (int replica = 0; replica < replicas; ++replica) {
    series.push_back({0.0, 0.0});
    names.push_back("short_" + std::to_string(replica));
    series.push_back({0.0, 1.0, 2.0});
    names.push_back("long_" + std::to_string(replica));
  }

  Problem problem{"one_batch_raw_dispatch_mutation"};
  problem.set_data(Data{std::move(series), std::move(names)});
  core::DTWVariantParams adtw;
  adtw.variant = core::DTWVariant::ADTW;
  adtw.adtw_penalty = 1.0;
  problem.set_variant(adtw);

  algorithms::OneBatchPAMOptions options;
  options.n_clusters = 1;
  options.batch_size = 2 * replicas;
  options.max_iter = 1;
  options.random_seed = 17;

  // Every medoid has 33 opposite-shape replicas at ADTW distance 4. Standard
  // DTW would report 33*3=99, so 132 pins the variant's use by all workers
  // without relying on a scheduler-specific race manifestation.
  const auto result = algorithms::one_batch_pam(problem, options);
  REQUIRE(result.total_cost == 132.0);
  REQUIRE_FALSE(problem.is_distance_matrix_filled());
}

TEST_CASE("OneBatchPAM is reproducible and within five percent of FasterPAM",
          "[one_batch_pam][quality][reproducibility]")
{
  constexpr int n = 240;
  constexpr int k = 4;
  auto p1 = make_problem(n, k);
  auto p2 = make_problem(n, k);
  auto oracle_problem = make_problem(n, k);

  algorithms::OneBatchPAMOptions options;
  options.n_clusters = k;
  options.batch_size = 96;
  options.random_seed = 7;
  const auto first = algorithms::one_batch_pam(p1, options);
  const auto second = algorithms::one_batch_pam(p2, options);
  const auto oracle = fast_pam(oracle_problem, k);

  REQUIRE(first.medoid_indices == second.medoid_indices);
  REQUIRE(first.labels == second.labels);
  REQUIRE(first.total_cost == second.total_cost);
  REQUIRE(first.total_cost <= oracle.total_cost * 1.05 + 1e-9);
}

TEST_CASE("OneBatchPAM finite-maximum debiasing uses actual Dmax below one",
          "[one_batch_pam][debiasing][regression]")
{
  SECTION("Dmax below one uses the actual finite table maximum") {
    Problem problem("one_batch_small_scale");
    problem.set_data(Data(std::vector<std::vector<data_t>>{{0.0}, {0.01}, {0.1}},
                          std::vector<std::string>{"zero", "near", "far"}));

    // Portable-v1 seed 0 has literal first order {1,0,2}, so the fixed batch
    // contains exactly the two near points. The primitive order is pinned in
    // unit_test_portable_random rather than searched through a vendor shuffle.
    constexpr std::uint64_t counterexample_seed = 0;

    algorithms::OneBatchPAMOptions options;
    options.n_clusters = 1;
    options.batch_size = 2;
    options.random_seed = counterexample_seed;

    const auto result = algorithms::one_batch_pam(problem, options);

    // The experiment-code finite-max correction normalizes the fixed table by
    // Dmax=0.1, so the far nonsampled point cannot win merely because all
    // off-diagonal distances are numerically below 1. The sampled "near" point
    // covers its own cell at 0 and is the exact optimum (0.01 + 0 + 0.09).
    REQUIRE(result.medoid_indices == std::vector<index_t>{1});
    REQUIRE(std::abs(result.total_cost - 0.10) <= 1e-12);
  }

  SECTION("an all-zero table uses a finite normalization fallback") {
    Problem problem("one_batch_zero_scale");
    problem.set_data(Data(std::vector<std::vector<data_t>>{{0.0}, {0.0}, {0.0}},
                          std::vector<std::string>{"a", "b", "c"}));

    algorithms::OneBatchPAMOptions options;
    options.n_clusters = 1;
    options.batch_size = 2;
    options.random_seed = 0;
    algorithms::OneBatchPAMStats stats;

    const auto result = algorithms::one_batch_pam(problem, options, &stats);

    require_valid(result, 3, 1);
    REQUIRE(result.total_cost == 0.0);
    REQUIRE(std::isfinite(stats.estimated_objective));
  }
}

TEST_CASE("OneBatchPAM relative tolerance scales with the estimated cost",
          "[one_batch_pam][tolerance][regression]")
{
  Problem problem("one_batch_relative_tolerance");
  problem.set_data(Data(std::vector<std::vector<data_t>>{
                          {0.0}, {0.01}, {0.02}, {1.0}},
                        std::vector<std::string>{"zero", "one", "two", "far"}));

  algorithms::OneBatchPAMOptions options;
  options.n_clusters = 2;
  options.batch_size = 4;
  options.max_iter = 1;
  options.random_seed = 9;

  // Pin the portable seeded initial state by rejecting every improving swap.
  options.relative_tolerance = 1.0;
  algorithms::OneBatchPAMStats initial_stats;
  const auto initial = algorithms::one_batch_pam(
    problem, options, &initial_stats);
  REQUIRE(initial.medoid_indices == std::vector<index_t>{3, 2});
  REQUIRE(std::abs(initial.total_cost - 0.03) <= 1e-12);
  REQUIRE(initial_stats.accepted_swaps == 0);

  // Derived by hand. The batch is all four points (m = N, so the diagonal is the exact
  // 0), the table maximum is 1, and every point is its own
  // nearest batch point, so each NNIW weight is 1. Columns 0..3 cost 0.02, 0.01, 0, 0
  // against medoids {3, 2}: the estimate is 0.03, the exact cost. Candidate 0 replacing
  // medoid 2 gains 0 (columns fall to 0, 0.01, 0.02, 0); candidate 1 replacing medoid 2
  // gains 0.01 (columns fall to 0.01, 0, 0.01, 0, estimate 0.02); candidate 2 is a medoid.
  REQUIRE(std::abs(initial_stats.estimated_objective - 0.03) <= 1e-12);

  // 0.2 * 0.03 = 0.006 < 0.01: candidate 1 is accepted; after it no candidate is left.
  options.relative_tolerance = 0.2;
  algorithms::OneBatchPAMStats stats;
  const auto result = algorithms::one_batch_pam(problem, options, &stats);
  REQUIRE(result.medoid_indices == std::vector<index_t>{3, 1});
  REQUIRE(std::abs(result.total_cost - 0.02) <= 1e-12);
  REQUIRE(stats.accepted_swaps == 1);
  REQUIRE(std::abs(stats.estimated_objective - 0.02) <= 1e-12);

  // 0.5 * 0.03 = 0.015 > 0.01: rejected, although the absolute gain exceeds 0.2 * 0.03.
  options.relative_tolerance = 0.5;
  algorithms::OneBatchPAMStats rejected_stats;
  const auto rejected = algorithms::one_batch_pam(
    problem, options, &rejected_stats);
  REQUIRE(rejected.medoid_indices == initial.medoid_indices);
  REQUIRE(std::abs(rejected.total_cost - initial.total_cost) <= 1e-12);
  REQUIRE(rejected_stats.accepted_swaps == 0);
}

TEST_CASE("OneBatchPAM with the batch equal to the data set finds the exact optimum",
          "[one_batch_pam][regression]")
{
  // m = N: a medoid in the batch pays d(c, c) = 0 on its own column. The optimum is
  // series 1 and the far series (cost 0.2); a unit self-cost on that column gave 99.9.
  Problem problem("one_batch_whole_batch");
  problem.set_data(Data(std::vector<std::vector<data_t>>{{0.0}, {0.1}, {0.2}, {100.0}},
                        std::vector<std::string>{"a", "b", "c", "far"}));
  for (const std::uint64_t seed : {1ULL, 2ULL, 3ULL, 42ULL}) {
    CAPTURE(seed);
    algorithms::OneBatchPAMOptions options;
    options.n_clusters = 2;
    options.random_seed = seed;
    const auto result = algorithms::one_batch_pam(problem, options);
    REQUIRE(std::abs(result.total_cost - 0.2) <= 1e-9);
  }
}

TEST_CASE("OneBatchPAM with a strict sample can pick a sampled outlier as medoid",
          "[one_batch_pam][regression]")
{
  // 157 zeros, 0.1, 0.2 and one outlier at 100; k = 2. The optimum is a zero plus the
  // outlier (cost 0.3). A batch point must cover its own cell at d(c, c) = 0; with a unit
  // self-cost the outlier, once in the batch (seed 1), could never become a medoid.
  std::vector<std::vector<data_t>> series(157, std::vector<data_t>{0.0});
  series.push_back({0.1});
  series.push_back({0.2});
  series.push_back({100.0});
  std::vector<std::string> names;
  for (std::size_t i = 0; i < series.size(); ++i) names.push_back("s" + std::to_string(i));
  Problem problem("one_batch_sampled_outlier");
  problem.set_data(Data(std::move(series), std::move(names)));

  algorithms::OneBatchPAMOptions options;
  options.n_clusters = 2;
  options.batch_size = 120;
  options.random_seed = 1;
  const auto result = algorithms::one_batch_pam(problem, options);
  REQUIRE(std::abs(result.total_cost - 0.3) <= 1e-9);
}

TEST_CASE("OneBatchPAM handles k=1, k=N, and invalid options",
          "[one_batch_pam][edge]")
{
  SECTION("k=1") {
    auto problem = make_problem(30, 1);
    algorithms::OneBatchPAMOptions options;
    options.n_clusters = 1;
    options.batch_size = 12;
    const auto result = algorithms::one_batch_pam(problem, options);
    require_valid(result, 30, 1);
    REQUIRE(result.converged);
  }
  SECTION("k=N") {
    auto problem = make_problem(12, 3);
    algorithms::OneBatchPAMOptions options;
    options.n_clusters = 12;
    const auto result = algorithms::one_batch_pam(problem, options);
    REQUIRE(result.total_cost == 0.0);
    REQUIRE(result.labels == result.medoid_indices);
  }
  SECTION("k=N still validates the series") {
    // A NaN series is refused for k < N; the k = N shortcut must refuse it too.
    Problem problem("one_batch_nan_k_n");
    problem.set_data(Data(std::vector<std::vector<data_t>>{
                            {0.0, 1.0}, {std::numeric_limits<data_t>::quiet_NaN(), 1.0}, {2.0, 3.0}},
                          std::vector<std::string>{"a", "b", "c"}));
    algorithms::OneBatchPAMOptions options;
    options.n_clusters = 3;
    REQUIRE_THROWS_AS(algorithms::one_batch_pam(problem, options), InvalidInput);
  }
  SECTION("invalid") {
    auto problem = make_problem(12, 3);
    algorithms::OneBatchPAMOptions options;
    options.n_clusters = 0;
    REQUIRE_THROWS_AS(algorithms::one_batch_pam(problem, options), InvalidInput);
    options.n_clusters = 2;
    options.batch_size = 0;
    REQUIRE_THROWS_AS(algorithms::one_batch_pam(problem, options), InvalidInput);
  }
}

TEST_CASE("OneBatchPAM refuses an explicit batch smaller than the cluster count",
          "[one_batch_pam][loudness][options]")
{
  SECTION("an explicit undersized batch is InvalidInput") {
    auto problem = make_problem(12, 4);
    algorithms::OneBatchPAMOptions options;
    options.n_clusters = 4;
    options.batch_size = 2;
    options.max_iter = 1;
    REQUIRE_THROWS_MATCHES(
      algorithms::one_batch_pam(problem, options), InvalidInput,
      Catch::Matchers::Message("one_batch_pam: batch_size must be at least n_clusters. "
                               "Got batch_size=2, n_clusters=4."));
    REQUIRE(problem.clusters_ind.empty()); // refused before any write-back
  }

  SECTION("automatic batch selection remains silent") {
    // N=256 selects m=180 automatically; k=181 exercises the same m >= k
    // correction without turning an internal auto-policy choice into noise.
    auto problem = make_problem(256, 181);
    algorithms::OneBatchPAMOptions options;
    options.n_clusters = 181;
    options.batch_size = -1;
    options.max_iter = 1;
    algorithms::OneBatchPAMStats stats;

    REQUIRE(capture_stderr([&] {
      algorithms::one_batch_pam(problem, options, &stats);
    }).empty());
    REQUIRE(stats.batch_size == 181);
  }

  SECTION("an explicit batch at least as large as k remains silent") {
    auto problem = make_problem(12, 4);
    algorithms::OneBatchPAMOptions options;
    options.n_clusters = 4;
    options.batch_size = 4;
    options.max_iter = 1;

    REQUIRE(capture_stderr([&] { algorithms::one_batch_pam(problem, options); }).empty());
  }
}

TEST_CASE("OneBatchPAM's final assignment is loud about a non-finite distance",
          "[one_batch_pam][nonfinite]")
{
  // `FixedBatchDistances::exact` was the only distance read in the algorithm
  // layer that skipped `require_finite_medoid_distance`, and the objective used
  // a plain std::accumulate instead of `ordered_medoid_objective`. `exact()` is
  // only reached for a medoid that is NOT in the fixed batch — the one path the
  // constructor's finiteness check cannot cover. A non-finite d there makes
  // `d < best` false for every slot, so the point keeps label 0 and the run
  // publishes a silently wrong partition with a non-finite total_cost, where
  // fast_pam and fast_clara throw.
  //
  // Poison pair: series {+DBL_MAX} and {-DBL_MAX}. Their length-1 L1 DTW is
  // 2*DBL_MAX = +inf, while every other pair stays finite (<= DBL_MAX). If
  // either extreme lands in the batch the constructor already throws; the gap is
  // the seeds where both are outside the batch but one is chosen as a medoid.
  const double huge = std::numeric_limits<double>::max();
  std::vector<std::vector<data_t>> series{
    { 0.0 }, { 1.0 }, { 2.0 }, { 3.0 }, { huge }, { -huge }
  };
  std::vector<std::string> names{ "a", "b", "c", "d", "pos", "neg" };

  constexpr std::uint64_t seeds = 64;
  std::uint64_t threw = 0;
  for (std::uint64_t seed = 0; seed < seeds; ++seed) {
    Problem problem("obpam_nonfinite");
    problem.set_data(Data(std::vector<std::vector<data_t>>(series),
                          std::vector<std::string>(names)));
    algorithms::OneBatchPAMOptions options;
    options.n_clusters = 2;
    options.batch_size = 2;
    options.random_seed = seed;
    try {
      const auto result = algorithms::one_batch_pam(problem, options);
      INFO("seed " << seed << " returned total_cost " << result.total_cost);
      REQUIRE(std::isfinite(result.total_cost));
    } catch (const InvalidInput&) {
      ++threw; // loud rejection: the required behaviour
    }
  }
  // Every seed is refused: a poison point in the batch fails the table, a poison medoid fails the distance check
  // (its distance to the other poison point is +inf), and with neither a medoid the two points' distances of about
  // DBL_MAX sum to +inf, which the objective's check refuses.
  REQUIRE(threw == seeds);
}

TEST_CASE("OneBatchPAM's final assignment is the serial scan at every thread count",
          "[one_batch_pam][parallel][determinism]")
{
  constexpr int n = 200; // above the 64-point threshold of the OpenMP path
  constexpr int k = 5;
  constexpr int m = 40;
  algorithms::OneBatchPAMOptions options;
  options.n_clusters = k;
  options.batch_size = m;
  options.random_seed = 4;

  const auto run = [&](int threads, algorithms::OneBatchPAMStats &stats) {
    const ThreadCount scope(threads);
#ifdef _OPENMP
    // The subject must run in parallel: without this the two runs could both be serial.
    if (threads > 1) REQUIRE(workers_granted() > 1);
#endif
    auto problem = make_walk_problem(n, 24);
    return algorithms::one_batch_pam(problem, options, &stats);
  };

  algorithms::OneBatchPAMStats one_stats, four_stats;
  const auto one = run(1, one_stats);
  const auto four = run(4, four_stats);

  REQUIRE(four.medoid_indices == one.medoid_indices);
  REQUIRE(four.labels == one.labels);
  REQUIRE(four.total_cost == one.total_cost);
  REQUIRE(four_stats.distance_evaluations == one_stats.distance_evaluations);

  // Both equal the serial scan over the published medoids.
  auto oracle_problem = make_walk_problem(n, 24);
  const auto oracle = serial_assignment(oracle_problem, one.medoid_indices);
  // The table entries come from the lanes, the oracle's from the per-pair kernel.
  REQUIRE(one.labels == oracle.labels);
  REQUIRE(test_support::dtw_routes_agree<data_t>(one.total_cost, oracle.total_cost, 24, 24));

  // The table costs m(N-1) calls and each medoid outside the batch (N-1) more:
  // at least one such medoid makes the exact-DTW branch the subject of this test.
  const std::uint64_t evaluations = one_stats.distance_evaluations;
  REQUIRE(evaluations % (n - 1) == 0);
  const std::uint64_t outside = evaluations / (n - 1) - m;
  REQUIRE(outside >= 1);
  REQUIRE(outside <= k);
}

TEST_CASE("OneBatchPAM's parallel final assignment reports the failure a serial scan meets first",
          "[one_batch_pam][parallel][nonfinite]")
{
  // The poison pair {+DBL_MAX} and {-DBL_MAX} has DTW +inf, every other pair is
  // finite. Rejecting every swap keeps the seeded initial medoids, so a seed
  // that draws a poison point as a medoid, with both poison points outside the
  // batch, fails in the assignment (the table check cannot see it). 70 points
  // take the OpenMP path.
  const double huge = std::numeric_limits<double>::max();
  constexpr int n = 70;
  std::vector<std::vector<data_t>> series;
  std::vector<std::string> names;
  for (int i = 0; i < n - 2; ++i) {
    series.push_back({ 0.001 * i });
    names.push_back("s" + std::to_string(i));
  }
  series.push_back({ huge });
  names.emplace_back("pos");
  series.push_back({ -huge });
  names.emplace_back("neg");

  const auto outcome = [&](int threads, std::uint64_t seed) {
    const ThreadCount scope(threads);
    Problem problem("obpam_parallel_nonfinite");
    problem.set_data(Data(std::vector<std::vector<data_t>>(series), std::vector<std::string>(names)));
    algorithms::OneBatchPAMOptions options;
    options.n_clusters = 2;
    options.batch_size = 4;
    options.relative_tolerance = 1e300;
    options.random_seed = seed;
    try {
      (void)algorithms::one_batch_pam(problem, options);
    } catch (const InvalidInput &error) {
      return std::string(error.what());
    }
    return std::string();
  };

  int failed_in_assignment = 0;
  for (std::uint64_t seed = 0; seed < 300; ++seed) {
    const std::string serial = outcome(1, seed);
    INFO("seed " << seed);
    REQUIRE(outcome(4, seed) == serial);
    if (serial.find("nearest-medoid distance at point") != std::string::npos) ++failed_in_assignment;
  }
  REQUIRE(failed_in_assignment > 0);
}

TEST_CASE("OneBatchPAM's batch table through the lanes agrees with the per-pair table within the route bound",
          "[one_batch_pam][lanes]")
{
  // The table fill takes W columns of a row at a time through the lane function
  // (W = core::dtw_lanes: 16 for float64 and 32 for float32 where the lanes are
  // 128 bytes, half that where they are 64) where they are as long as the row's series,
  // and every other column pair by pair. With the batch the whole data
  // set, every selected medoid is a table column and the final labels and cost
  // read N x k entries of the table: each must agree with the per-pair
  // function within the route bound, whichever lane its column fell in, and the
  // sum of N such distances within the bound of the longest pair. The batch
  // order is the seed's, so the seeds move the columns across the lanes and the
  // blocks.
  struct FillCase
  {
    const char *name;
    bool f32;
    std::vector<std::size_t> lengths; // one per series
    int band;
    core::MetricType metric;
  };
  constexpr std::size_t n = 70; // above the 64-row threshold of the OpenMP path
  std::vector<std::size_t> alternating, mostly_one;
  for (std::size_t i = 0; i < n; ++i) alternating.push_back(i % 2 ? 53 : 50);
  for (std::size_t i = 0; i < n; ++i) mostly_one.push_back(i % 9 == 4 ? 53 : 50);
  const std::vector<FillCase> cases{
    { "float64, equal lengths, full", false, std::vector<std::size_t>(n, 50), -1, core::MetricType::L1 },
    { "float64, equal lengths, band 6, squared L2", false, std::vector<std::size_t>(n, 50), 6,
      core::MetricType::SquaredL2 },
    { "float32, equal lengths, full", true, std::vector<std::size_t>(n, 50), -1, core::MetricType::L1 },
    { "float32, equal lengths, band 4, squared L2", true, std::vector<std::size_t>(n, 50), 4,
      core::MetricType::SquaredL2 },
    { "float64, two lengths half and half", false, alternating, 3, core::MetricType::L1 },
    { "float64, two lengths, some blocks of one length", false, mostly_one, -1, core::MetricType::L1 },
    { "float32, two lengths, some blocks of one length", true, mostly_one, 5,
      core::MetricType::SquaredL2 },
  };

  for (const auto &c : cases) {
    for (std::uint64_t seed = 1; seed <= 4; ++seed) {
      CAPTURE(c.name, seed);
      Problem problem("one_batch_lanes");
      problem.set_data(c.f32 ? walk_data<float>(c.lengths) : walk_data<data_t>(c.lengths));
      problem.set_band(c.band);
      problem.set_metric(c.metric);
      algorithms::OneBatchPAMOptions options;
      options.n_clusters = 10;
      options.batch_size = static_cast<index_t>(n);
      options.random_seed = seed;
      algorithms::OneBatchPAMStats stats;
      const auto result = algorithms::one_batch_pam(problem, options, &stats);

      const auto oracle = serial_assignment(n, result.medoid_indices,
        [&](std::size_t point, std::size_t medoid) {
          return c.f32 ? problem.dtw_function_f32()(problem.data().series_f32(point),
                                                    problem.data().series_f32(medoid))
                       : problem.dtw_function()(problem.series(point), problem.series(medoid));
        });
      CHECK(result.labels == oracle.labels);
      const auto longest = *std::max_element(c.lengths.begin(), c.lengths.end());
      const bool cost_agrees = c.f32
        ? test_support::dtw_routes_agree<float>(result.total_cost, oracle.total_cost, longest, longest)
        : test_support::dtw_routes_agree<data_t>(result.total_cost, oracle.total_cost, longest, longest);
      CHECK(cost_agrees);
      // The N x N table minus its diagonal; every medoid is in the batch.
      CHECK(stats.distance_evaluations == n * (n - 1));
    }
  }
}
