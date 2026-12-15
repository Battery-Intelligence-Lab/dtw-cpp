/**
 * @file unit_test_clustering_algorithms.cpp
 * @brief Unit tests for clustering algorithm quality and correctness.
 *
 * Tests PAM (k-medoids) convergence, label validity, medoid validity,
 * cost monotonicity, seed sensitivity, and edge cases.
 *
 * @author Volkan Kumtepeli
 * @date 28 Mar 2026
 */

#include <dtwc.hpp>
#include <mip/lagrangian_root.hpp>
#include <mip/mip.hpp> // highs_solver_available

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "../test_util.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iterator>
#include <random>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#ifndef DTWC_TEST_DATA_DIR
#define DTWC_TEST_DATA_DIR "./data"
#endif

using Catch::Matchers::WithinAbs;
using namespace dtwc;

namespace {

/**
 * @brief Helper: create a Problem loaded with the first N dummy series.
 *
 * Sets sensible defaults for iterative clustering tests
 * (max_iter=100, n_repetitions=1). The dummy data uses Pandas-style CSV
 * (skip first row and first column).
 */
Problem make_dummy_problem(int N_data, int Nc)
{
  // Use the configure-time absolute fixture path directly. A former global
  // TestDataInit mutated settings::paths::data during static initialization;
  // cross-TU initialization order could then reset it to "./data", making the
  // test CWD-dependent and causing the intermittent Windows 0xc0000409 hunt.
  dtwc::DataLoader dl{ std::filesystem::path{DTWC_TEST_DATA_DIR} / "dummy", N_data };
  dl.start_column(1).start_row(1);

  dtwc::Problem prob{ "test_clustering", dl };
  prob.set_n_clusters(Nc);
  prob.set_max_iter(100);
  prob.set_n_repetitions(1);
  return prob;
}

Problem make_capped_lloyd_problem(const std::string &name, int max_iter)
{
  Problem problem(name);
  problem.set_data(Data(
    std::vector<std::vector<data_t>>{
      {0.0}, {40.0}, {40.0}, {46.0}, {49.0},
      {51.0}, {51.0}, {51.0}, {100.0}
    },
    std::vector<std::string>{
      "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"
    }));
  problem.set_n_clusters(2);
  problem.set_max_iter(max_iter);
  problem.set_n_repetitions(1);
  problem.init_fun = [](Problem &candidate, std::uint64_t) {
    std::vector<index_t> initial_medoids{0, 8};
    candidate.set_clusters(initial_medoids);
  };
  return problem;
}

} // anonymous namespace


// ---------------------------------------------------------------------------
// Convergence: PAM should converge on sample series
// ---------------------------------------------------------------------------
TEST_CASE("PAM clustering converges for dummy data", "[Phase1][clustering]")
{
  constexpr int N_data = 5;
  constexpr int Nc = 3;

  auto prob = make_dummy_problem(N_data, Nc);

  // Should not throw; should terminate within max_iter.
  REQUIRE_NOTHROW(prob.cluster_by_kmedoids_lloyd());

  // After clustering, labels must be assigned.
  REQUIRE(prob.clusters_ind.size() == static_cast<size_t>(N_data));
  REQUIRE(prob.centroids_ind.size() == static_cast<size_t>(Nc));
}

// ---------------------------------------------------------------------------
// Labels in [0, k)
// ---------------------------------------------------------------------------
TEST_CASE("Cluster labels are in valid range [0, k)", "[Phase1][clustering]")
{
  constexpr int N_data = 5;
  constexpr int Nc = 3;

  auto prob = make_dummy_problem(N_data, Nc);
  prob.cluster_by_kmedoids_lloyd();

  for (index_t label : prob.clusters_ind) {
    REQUIRE(label >= 0);
    REQUIRE(label < Nc);
  }
}

// ---------------------------------------------------------------------------
// Medoid indices are valid data-point indices
// ---------------------------------------------------------------------------
TEST_CASE("Medoid indices are valid data-point indices", "[Phase1][clustering]")
{
  constexpr int N_data = 5;
  constexpr int Nc = 3;

  auto prob = make_dummy_problem(N_data, Nc);
  prob.cluster_by_kmedoids_lloyd();

  for (index_t medoid : prob.centroids_ind) {
    REQUIRE(medoid >= 0);
    REQUIRE(medoid < N_data);
  }

  // All medoid indices must be distinct.
  std::set<index_t> unique_medoids(prob.centroids_ind.begin(), prob.centroids_ind.end());
  REQUIRE(unique_medoids.size() == static_cast<size_t>(Nc));
}

// ---------------------------------------------------------------------------
// Edge case: k=1 (all points in one cluster)
// ---------------------------------------------------------------------------
TEST_CASE("k=1 puts all points in one cluster", "[Phase1][clustering]")
{
  constexpr int N_data = 5;
  constexpr int Nc = 1;

  auto prob = make_dummy_problem(N_data, Nc);
  prob.cluster_by_kmedoids_lloyd();

  // Every label should be 0.
  for (index_t label : prob.clusters_ind) {
    REQUIRE(label == 0);
  }

  REQUIRE(prob.centroids_ind.size() == 1);
  REQUIRE(prob.centroids_ind[0] >= 0);
  REQUIRE(prob.centroids_ind[0] < N_data);
}

// ---------------------------------------------------------------------------
// Edge case: k=N (each point is its own medoid)
// ---------------------------------------------------------------------------
TEST_CASE("k=N makes each point a medoid", "[Phase1][clustering]")
{
  constexpr int N_data = 5;
  constexpr int Nc = N_data;

  auto prob = make_dummy_problem(N_data, Nc);
  prob.cluster_by_kmedoids_lloyd();

  // Each label should be unique in [0, N).
  std::set<index_t> unique_labels(prob.clusters_ind.begin(), prob.clusters_ind.end());
  REQUIRE(unique_labels.size() == static_cast<size_t>(N_data));

  // Total cost should be zero when every point is its own medoid.
  double cost = prob.find_total_cost();
  REQUIRE_THAT(cost, WithinAbs(0.0, 1e-10));
}

// ---------------------------------------------------------------------------
// Initialisation functions do not throw for valid Nc
// ---------------------------------------------------------------------------
TEST_CASE("init::random does not throw for valid Nc", "[Phase1][clustering][init]")
{
  constexpr int N_data = 5;
  constexpr int Nc = 3;

  auto prob = make_dummy_problem(N_data, Nc);
  REQUIRE_NOTHROW(init::random(prob, settings::DEFAULT_RANDOM_SEED));

  // After init, centroids_ind should have Nc entries.
  REQUIRE(prob.centroids_ind.size() == static_cast<size_t>(Nc));
}

TEST_CASE("init::Kmeanspp does not throw for valid Nc", "[Phase1][clustering][init]")
{
  constexpr int N_data = 5;
  constexpr int Nc = 3;

  auto prob = make_dummy_problem(N_data, Nc);
  REQUIRE_NOTHROW(init::Kmeanspp(prob, settings::DEFAULT_RANDOM_SEED));

  REQUIRE(prob.centroids_ind.size() == static_cast<size_t>(Nc));
}

TEST_CASE("init::Kmeanspp selects distinct medoids when all weights are zero",
          "[Phase1][clustering][init][degenerate]")
{
  Problem prob("identical_kmeanspp");
  prob.set_data(Data(
    std::vector<std::vector<data_t>>{
      {1.0, 2.0, 3.0}, {1.0, 2.0, 3.0},
      {1.0, 2.0, 3.0}, {1.0, 2.0, 3.0}},
    std::vector<std::string>{"a", "b", "c", "d"}));
  prob.set_n_clusters(3);

  REQUIRE_NOTHROW(init::Kmeanspp(prob, settings::DEFAULT_RANDOM_SEED));
  REQUIRE(prob.centroids_ind.size() == 3);
  const std::set<index_t> unique(prob.centroids_ind.begin(),
                                 prob.centroids_ind.end());
  CHECK(unique.size() == 3);
}

// ---------------------------------------------------------------------------
// assign_clusters puts each medoid into its own cluster
// ---------------------------------------------------------------------------
TEST_CASE("After assign_clusters, each medoid belongs to its own cluster", "[Phase1][clustering]")
{
  constexpr int N_data = 5;
  constexpr int Nc = 3;

  auto prob = make_dummy_problem(N_data, Nc);
  prob.fill_distance_matrix();
  init::random(prob, settings::DEFAULT_RANDOM_SEED);
  prob.assign_clusters();

  // Each medoid should map to a distinct cluster label.
  std::set<index_t> medoid_labels;
  for (size_t c = 0; c < prob.centroids_ind.size(); ++c) {
    index_t medoid_idx = prob.centroids_ind[c];
    index_t label = prob.clusters_ind[medoid_idx];
    // The medoid at position c should be assigned to cluster c,
    // because its distance to itself is zero.
    REQUIRE(label == static_cast<index_t>(c));
    medoid_labels.insert(label);
  }
  REQUIRE(medoid_labels.size() == static_cast<size_t>(Nc));
}

TEST_CASE("Capped Lloyd returns labels assigned to its final medoids",
          "[Phase1][clustering][lloyd][capped][m29]")
{
  auto capped = make_capped_lloyd_problem("capped", 1);
  auto converged = make_capped_lloyd_problem("converged", 100);

  capped.cluster_by_kmedoids_lloyd();
  converged.cluster_by_kmedoids_lloyd();

  const std::vector<index_t> expected_medoids{1, 5};
  const std::vector<index_t> expected_labels{0, 0, 0, 1, 1, 1, 1, 1, 1};
  REQUIRE(capped.medoids() == expected_medoids);
  CHECK(capped.last_iterations() == 1);
  REQUIRE(converged.medoids() == expected_medoids);
  REQUIRE(converged.labels() == expected_labels);
  CHECK(converged.last_iterations() == 2);
  CHECK_THAT(converged.find_total_cost(), WithinAbs(96.0, 1e-12));

  std::vector<index_t> nearest_labels;
  nearest_labels.reserve(capped.size());
  double nearest_cost = 0.0;
  for (std::size_t point = 0; point < capped.size(); ++point) {
    int nearest_cluster = 0;
    double nearest_distance = capped.dist_by_ind(
      static_cast<int>(point), capped.medoids().front());
    for (std::size_t cluster = 1; cluster < capped.medoids().size(); ++cluster) {
      const double candidate_distance = capped.dist_by_ind(
        static_cast<int>(point), capped.medoids()[cluster]);
      if (candidate_distance < nearest_distance) {
        nearest_cluster = static_cast<int>(cluster);
        nearest_distance = candidate_distance;
      }
    }
    nearest_labels.push_back(nearest_cluster);
    nearest_cost += nearest_distance;
  }

  REQUIRE(nearest_labels == expected_labels);
  REQUIRE_THAT(nearest_cost, WithinAbs(96.0, 1e-12));
  CHECK(capped.labels() == nearest_labels);
  CHECK_THAT(capped.find_total_cost(), WithinAbs(nearest_cost, 1e-12));
  CHECK(capped.labels() == converged.labels());

  auto last = make_capped_lloyd_problem("last", 2); // converges on the last iteration it may run
  CHECK(last.cluster().converged);
}

// ---------------------------------------------------------------------------
// k-medoids through Problem::cluster() on series built to have a known answer
// ---------------------------------------------------------------------------
namespace {

/// Method::Kmedoids over `series`, keeping the best of `repetitions` starts.
Problem cluster_series(const std::vector<std::vector<data_t>> &series, int k, int repetitions = 1)
{
  auto vecs = series;
  std::vector<std::string> names;
  names.reserve(series.size());
  for (std::size_t i = 0; i < series.size(); ++i)
    names.push_back("s" + std::to_string(i));

  Problem prob("known_answer");
  prob.set_data(Data(std::move(vecs), std::move(names)));
  prob.set_n_clusters(k);
  prob.set_max_iter(100);
  prob.set_n_repetitions(repetitions);
  prob.set_method(Method::Kmedoids);
  prob.cluster();
  return prob;
}

/// Three groups of `per_group` length-10 series around 0, 100 and 200 (noise sd 0.5).
std::vector<std::vector<data_t>> three_separated_groups(int per_group)
{
  std::vector<std::vector<data_t>> series;
  std::mt19937 rng(42);
  std::normal_distribution<data_t> noise(0.0, 0.5);
  for (int group = 0; group < 3; ++group)
    for (int i = 0; i < per_group; ++i) {
      std::vector<data_t> s(10);
      for (auto &v : s)
        v = group * 100.0 + noise(rng);
      series.push_back(std::move(s));
    }
  return series;
}

} // anonymous namespace

TEST_CASE("k-medoids with k=1 returns the series of least total distance", "[Phase1][clustering]")
{
  const auto series = three_separated_groups(5);
  const auto prob = cluster_series(series, 1);
  const auto n = static_cast<index_t>(prob.size());

  for (const auto label : prob.labels())
    REQUIRE(label == 0);

  // Brute force over every candidate medoid: the one k=1 returns attains the minimum.
  const auto total_distance = [&](index_t candidate) {
    double sum = 0.0;
    for (index_t j = 0; j < n; ++j)
      sum += prob.dist_by_ind(candidate, j);
    return sum;
  };
  double best = total_distance(0);
  for (index_t c = 1; c < n; ++c)
    best = std::min(best, total_distance(c));
  REQUIRE(prob.medoids().size() == 1);
  REQUIRE_THAT(total_distance(prob.medoids()[0]), WithinAbs(best, 1e-9));
}

TEST_CASE("k-medoids recovers three well-separated groups", "[Phase1][clustering]")
{
  // Groups sit ~100 apart with noise ~0.5, so the minimum-cost 3-clustering is
  // the generating one: indices [0,5), [5,10), [10,15) each share a label and
  // the three labels differ. The best of five starts (seeded from the
  // Problem's random_seed) removes the dependence on one initialisation.
  constexpr int per_group = 5;
  const auto prob = cluster_series(three_separated_groups(per_group), 3, 5);
  const auto &labels = prob.labels();

  std::set<index_t> group_labels;
  for (int group = 0; group < 3; ++group) {
    const index_t first = labels[group * per_group];
    group_labels.insert(first);
    for (int i = 1; i < per_group; ++i)
      REQUIRE(labels[group * per_group + i] == first);
  }
  REQUIRE(group_labels.size() == 3);
}

TEST_CASE("k-medoids of a single series is that series at zero cost", "[Phase1][clustering]")
{
  auto prob = cluster_series({ { 5.0, 10.0, 15.0 } }, 1);
  REQUIRE(prob.labels() == std::vector<index_t>{ 0 });
  REQUIRE(prob.medoids() == std::vector<index_t>{ 0 });
  REQUIRE_THAT(prob.find_total_cost(), WithinAbs(0.0, 1e-10));
}

TEST_CASE("k-medoids groups series of different lengths by shape", "[Phase1][clustering]")
{
  // DTW compares series of different lengths; two short ramps near 1..5 and two
  // near 100..400 form the two groups.
  const auto prob = cluster_series({ { 1.0, 2.0, 3.0 },
                                     { 1.0, 2.0, 3.0, 4.0, 5.0 },
                                     { 100.0, 200.0 },
                                     { 100.0, 200.0, 300.0, 400.0 } },
                                   2, 5);
  const auto &labels = prob.labels();
  REQUIRE(labels[0] == labels[1]);
  REQUIRE(labels[2] == labels[3]);
  REQUIRE(labels[0] != labels[2]);
}

// ---------------------------------------------------------------------------
// k-medoids does not depend on the distances' unit. Series times 2^-85 have L1 distances exactly 2^-85 times theirs and
// squared-L2 ones exactly 2^-170 times, so a method whose tolerances are relative to the data returns the same
// clustering bit for bit. MIP runs from no start and LR-core from no seed as well: each would otherwise start from
// FasterPAM's clustering, optimal here at both scales. Soft-DTW, ADTW, MSM and TWE are left out: their parameters
// carry the data's unit.
// ---------------------------------------------------------------------------
TEST_CASE("Clustering is the same for series scaled by a power of two", "[clustering][scale]")
{
  constexpr int shift = 85;
  std::vector<std::vector<data_t>> series(12, std::vector<data_t>(24));
  for (int i = 0; i < 12; ++i)
    for (int t = 0; t < 24; ++t)
      series[i][t] = std::sin(0.3 * (i % 3 + 1) * t) + 0.1 * ((7 * i + 5 * t) % 13) - 0.6;
  auto scaled = series;
  for (auto &s : scaled)
    for (auto &v : s) v = std::ldexp(v, -shift);

  const auto problem = [](const std::vector<std::vector<data_t>> &data, core::DTWVariant variant,
                          core::MetricType metric, Method method) {
    std::vector<std::string> names;
    names.reserve(data.size());
    for (std::size_t i = 0; i < data.size(); ++i) names.push_back("s" + std::to_string(i));
    Problem prob("scale");
    prob.set_data(Data(std::vector<std::vector<data_t>>(data), std::move(names)));
    prob.set_variant(variant);
    prob.set_metric(metric);
    prob.set_method(method);
    prob.set_n_clusters(3);
    prob.set_sample_size(8); // CLARA on subsamples, not delegating to pam
    prob.mip_settings.warm_start = false;
    return prob;
  };
  // Method::LRCore always seeds from FasterPAM, so its solver runs here on the Problem's matrix with no seed.
  const auto unseeded_lr_core = [&](const std::vector<std::vector<data_t>> &data, core::DTWVariant variant,
                                    core::MetricType metric) {
    auto prob = problem(data, variant, metric, Method::LRCore);
    prob.fill_distance_matrix();
    std::vector<double> d;
    for (index_t i = 0; i < prob.size(); ++i)
      for (index_t j = 0; j < prob.size(); ++j) d.push_back(prob.dist_by_ind(i, j));
    return mip::lagrangian_root_exact(d.data(), prob.size(), 3);
  };
  using core::DTWVariant, core::MetricType;
  const std::pair<DTWVariant, MetricType> configs[]{ { DTWVariant::Standard, MetricType::L1 },
                                                     { DTWVariant::Standard, MetricType::SquaredL2 },
                                                     { DTWVariant::DDTW, MetricType::L1 },
                                                     { DTWVariant::DDTW, MetricType::SquaredL2 },
                                                     { DTWVariant::WDTW, MetricType::L1 } };
  std::vector<Method> methods{ Method::PAM,      Method::CLARA,   Method::Kmedoids, Method::Hierarchical,
                               Method::OneBatch, Method::TADPole, Method::LRCore };
  if (highs_solver_available()) methods.push_back(Method::MIP);
  for (const auto &[variant, metric] : configs) {
    const int exponent = metric == MetricType::SquaredL2 ? -2 * shift : -shift;
    for (const Method method : methods) {
      INFO("variant " << static_cast<int>(variant) << ", metric " << static_cast<int>(metric) << ", method "
                      << name_of(method_names, method));
      const auto unit = problem(series, variant, metric, method).cluster();
      const auto small = problem(scaled, variant, metric, method).cluster();
      CHECK(small.labels == unit.labels);
      CHECK(small.medoid_indices == unit.medoid_indices);
      CHECK(small.iterations == unit.iterations);
      CHECK(small.converged == unit.converged);
      CHECK(small.total_cost == std::ldexp(unit.total_cost, exponent));
    }
    INFO("variant " << static_cast<int>(variant) << ", metric " << static_cast<int>(metric) << ", LR-core, no seed");
    const auto unit = unseeded_lr_core(series, variant, metric);
    const auto small = unseeded_lr_core(scaled, variant, metric);
    CHECK(small.medoids == unit.medoids);
    CHECK(small.upper_bound == std::ldexp(unit.upper_bound, exponent));
  }
}

TEST_CASE("FasterPAM reaches the optimum on stored WDTW distances over 87 orders of magnitude", "[clustering][scale]")
{
  // The distances of the [large] case below, stored, so that every run of the tests checks the swap's threshold and its
  // recomputed-cost test without computing the 300 full-length pairs: row i holds columns i + 1 to 24, as a GCC 13
  // Release build computed them from the 25 sample series under WDTW. Over all 2,300 medoid sets the optimum for k = 3
  // is {0, 11, 13}, and the next best set costs 700 times more.
  static constexpr double upper[] = {
    0x1.1f5b9737409dbp-119, 0x1.9e3a2e7aed26ep-159, 0x1.47980b29ae905p-163, 0x1.da8523ba7cb42p-177,
    0x1.f3a97decc512p-119, 0x1.9e9cf929ffa12p-143, 0x1.1b1d557dc0c0ep-165, 0x1.4dcca0b51ead3p-81,
    0x1.fb027bf9ac78cp-66, 0x1.0d17de06adbcp-105, 0x1.3cad0095b2124p-176, 0x1.17c7594e658fap-53,
    0x1.179e1d48c5e14p-169, 0x1.81bf0f732f86ep-122, 0x1.b4467b8a060fp-96, 0x1.6083fc2ca16c4p-94,
    0x1.086871a57f25ep-34, 0x1.daa8dac4fca8ep-61, 0x1.29ca99703857dp-43, 0x1.86463000844cep-160,
    0x1.296833a706ee3p-122, 0x1.31f01e5338e58p-160, 0x1.f700878d37325p-140, 0x1.5f4daf8b0d162p-128,
    0x1.036cfa886a5e3p-173, 0x1.135cb4aa6abdp-169, 0x1.6b6e1dff9eb8cp-136, 0x1.4702147f66ec4p-242,
    0x1.43f8d9c42b116p-203, 0x1.233d421370cc7p-158, 0x1.1c7e0324782a6p-214, 0x1.bb2c505a412cp-198,
    0x1.f598bdd97d12ap-238, 0x1.3cee97811b198p-112, 0x1.470b095c173a6p-186, 0x1.ddc7af116a103p-260,
    0x1.f18c4d3cee4c9p-243, 0x1.19105f0acb85fp-228, 0x1.0e2e65110862ep-226, 0x1.6e9cd10de2fdep-167,
    0x1.4c9925a532142p-193, 0x1.be985e865f80ap-176, 0x1.63916b7821ceap-170, 0x1.7142e1460ed6ap-242,
    0x1.f53bf31d0f0e8p-168, 0x1.0e142c71b07acp-208, 0x1.17247907f190bp-233, 0x1.845ea410681e6p-204,
    0x1.1281f0cee771ep-175, 0x1.7e313f3939d4ep-173, 0x1.80df03501f895p-197, 0x1.cace84236c94cp-198,
    0x1.1a06c683927a6p-135, 0x1.e2422fbe9bc23p-120, 0x1.10ead45e1e856p-159, 0x1.c8dd0a500bc8ep-152,
    0x1.e33e7e2cd16bep-108, 0x1.b90076742f39ep-224, 0x1.0005332609343p-176, 0x1.55b47ab0e0bf6p-150,
    0x1.27a4c809a2178p-148, 0x1.e94232c80fd22p-89, 0x1.ba8be2a2c839bp-115, 0x1.15a4f491d8aa7p-97,
    0x1.85c46b91aaaf6p-204, 0x1.0586fc18a96a9p-176, 0x1.07425a5c254fbp-203, 0x1.d4f8a7b750593p-194,
    0x1.32a8379fa1188p-182, 0x1.ad7715790a78p-180, 0x1.decdca5482e92p-169, 0x1.8d4e293a0191fp-193,
    0x1.5d1e3a5e8b287p-201, 0x1.3fdd7078370c7p-131, 0x1.eea18b1610745p-116, 0x1.18807554948c3p-155,
    0x1.69501ea90b60ap-156, 0x1.0c197564e88a9p-103, 0x1.0bf20db7f556bp-219, 0x1.71a4bbd796ae7p-172,
    0x1.a2102bead4903p-146, 0x1.51ccc87eb95d1p-144, 0x1.fabda12e0f8eap-85, 0x1.c6d85863a9a9dp-111,
    0x1.1d5c36d18a104p-93, 0x1.bb6468e113f38p-202, 0x1.1cfdec922824dp-172, 0x1.357a3994a1b0bp-201,
    0x1.e201228201f9ep-190, 0x1.50a36feaadf1bp-178, 0x1.1fcd7e71d8e9ap-135, 0x1.12c8b09550148p-159,
    0x1.77bf109bbc591p-182, 0x1.bb1901abc4824p-98, 0x1.5765a85170adcp-82, 0x1.84aac5f13c49bp-122,
    0x1.048942beacf1p-169, 0x1.6c459558d16fap-70, 0x1.5389da7c346acp-186, 0x1.9f4e8f82f6722p-139,
    0x1.013cc428e8c6p-112, 0x1.9df14b3e92945p-111, 0x1.5f01bed6c0212p-51, 0x1.3b1ea6030e234p-77,
    0x1.8b660eeb6e815p-60, 0x1.00756dc968d4bp-176, 0x1.6d140158a4b59p-139, 0x1.8c51a7163740cp-177,
    0x1.4def822e33796p-156, 0x1.a9fe54c5bb792p-145, 0x1.1ae9b62a9bf77p-202, 0x1.154162a1c4782p-157,
    0x1.02b371e388a5p-213, 0x1.90ffe63e9c574p-198, 0x1.c5dd0c0d926d7p-238, 0x1.138bc69a6c54dp-111,
    0x1.b1cbbb19f475cp-186, 0x1.3e83a9b0758e1p-259, 0x1.6eccb62e662adp-242, 0x1.4f44df722865dp-228,
    0x1.f71b13c8ea019p-227, 0x1.99f47408f16dep-167, 0x1.6ffa98deba707p-193, 0x1.cdb97512227a2p-176,
    0x1.0e432bc8fd466p-169, 0x1.99e4407fe5b4fp-242, 0x1.a05b1bbe1d7e9p-167, 0x1.d69c532afb3acp-208,
    0x1.df2850d65a144p-233, 0x1.ab54336b94ddp-182, 0x1.79fa0f6ad67e3p-165, 0x1.24e033d622817p-149,
    0x1.4b7c4d9afff2cp-189, 0x1.c94a0026d0524p-136, 0x1.3cd437d69c44ap-137, 0x1.c9760f52972cdp-254,
    0x1.b4d33848367ebp-206, 0x1.ea61a50146219p-180, 0x1.8f31cb6ad40b9p-178, 0x1.2b6be62ece8aap-118,
    0x1.0cc238dc6a3b6p-144, 0x1.513a1f7ac36ebp-127, 0x1.1540c0c03f6dcp-193, 0x1.5044c220e69e9p-206,
    0x1.8ed8b5c80fc3cp-191, 0x1.4a0914e86adafp-220, 0x1.8c01bda33d5eap-212, 0x1.dca3e41d9d5b5p-122,
    0x1.2756e805798d4p-104, 0x1.4e46272c7e9b5p-144, 0x1.384161fea478p-158, 0x1.34042f25d31ffp-93,
    0x1.918bfe333b472p-209, 0x1.b881145806695p-161, 0x1.c3c8e7e4d991bp-135, 0x1.6d8080e839533p-133,
    0x1.eb7ac1565f19bp-74, 0x1.908e3b37ceb6cp-100, 0x1.04f7c60f1bb6dp-82, 0x1.b510d4859e4d2p-199,
    0x1.31c6e612b754dp-161, 0x1.baf0f01d6c03dp-199, 0x1.d256746b2f551p-179, 0x1.79b40ceff7598p-167,
    0x1.3583356350a9bp-276, 0x1.4fa7f0632569p-248, 0x1.7028374876ce5p-74, 0x1.571c6b80be27p-264,
    0x1.60e079b48b927p-248, 0x1.69783462a888fp-208, 0x1.78c6d615c326bp-259, 0x1.610586f9bc98fp-262,
    0x1.4442c9943f5b1p-245, 0x1.230d9993477acp-271, 0x1.6d337fdf59687p-254, 0x1.11b248a1fff89p-132,
    0x1.9f3a04e70ba6ep-206, 0x1.3a1b5e3239f5fp-129, 0x1.a3c9559a1f4a8p-171, 0x1.438195ebc80dap-195,
    0x1.440578a132f81p-233, 0x1.1d3f35bb9e91fp-58, 0x1.d2b29d3067339p-301, 0x1.116867f5cf1bdp-232,
    0x1.1814a1313d7e8p-192, 0x1.5643b07f0111dp-243, 0x1.3ef27221cfb7bp-246, 0x1.b427472431a6dp-282,
    0x1.a06143d2c841ap-301, 0x1.eb3890d73e445p-291, 0x1.5d494444ff6dbp-116, 0x1.7f495e5ab1ffap-190,
    0x1.0821de1a13236p-113, 0x1.e72dd5375c548p-155, 0x1.f55a76f318786p-180, 0x1.42d9d90088aecp-98,
    0x1.18c2c526f84aap-220, 0x1.fa435e3256c93p-260, 0x1.3d00e98f380c1p-232, 0x1.0b7c22241446ep-262,
    0x1.6e7d67fe28d35p-261, 0x1.09e2d13419d21p-201, 0x1.dd50b028c1f29p-228, 0x1.2b751cd2752b8p-210,
    0x1.8b552171af19cp-156, 0x1.b1d0b156ec082p-230, 0x1.2af3eb953cd43p-153, 0x1.13b3aea194381p-194,
    0x1.1bb92dd4f91b9p-219, 0x1.34937f6163f3p-46, 0x1.3466374ee00bp-162, 0x1.a9695b9a704f3p-115,
    0x1.e12e4e4bc8f18p-89, 0x1.84ccbeab3815ap-87, 0x1.239f9341daf22p-27, 0x1.05c20cdc13863p-53,
    0x1.487161a17fb17p-36, 0x1.ae71e23bce5e5p-153, 0x1.4804db1344026p-115, 0x1.516d8fcb899e7p-153,
    0x1.15634c81fc2a9p-132, 0x1.837681ac23e6ap-121, 0x1.27c4d0e471dccp-220, 0x1.2efcbfa3851a3p-180,
    0x1.083914a65e83cp-231, 0x1.f1a51c54d0f5dp-235, 0x1.9ae64e2fef5bep-298, 0x1.275545a8843dap-303,
    0x1.affb0397fbc0fp-307, 0x1.a2717b7abc5fep-105, 0x1.6746f2beb795fp-178, 0x1.d70ef9970449fp-102,
    0x1.6c0b2b3f8b423p-143, 0x1.0f2db6e1cc7f8p-167, 0x1.b667c740d7881p-260, 0x1.173e3b01958dbp-262,
    0x1.818767510bf21p-261, 0x1.17850549ebabep-201, 0x1.f5c9a4266863fp-228, 0x1.3acf9ca409fe6p-210,
    0x1.1b5a90275fce3p-220, 0x1.1cb4fd72c00d8p-259, 0x1.75b5c3d5129cdp-218, 0x1.97165f8291cbcp-258,
    0x1.0bba8f8a1a49fp-259, 0x1.d7d168f631648p-223, 0x1.7c8c1ee206396p-221, 0x1.1e541938358f1p-161,
    0x1.01046107244b3p-187, 0x1.427e849a1cbf3p-170, 0x1.942c20956f59dp-173, 0x1.65052b865b7c9p-240,
    0x1.26a44d4a1d22dp-170, 0x1.6b5175e54b74dp-211, 0x1.89d9ceb53ec21p-236, 0x1.7847937b7ad7cp-266,
    0x1.5d476e74b7a22p-212, 0x1.3a149167b3d17p-238, 0x1.8a184233e403cp-221, 0x1.a148321983594p-147,
    0x1.efeb4e692ec32p-221, 0x1.736d572139985p-144, 0x1.9ada96c3b6d77p-185, 0x1.a6dd584f1bacbp-210,
    0x1.45b6790cf3cf1p-215, 0x1.24ae9c6531c89p-241, 0x1.6f3f122c9124fp-224, 0x1.b601eb0314d08p-145,
    0x1.d13da72f290a2p-219, 0x1.3b473738a1836p-142, 0x1.4c03b53b5dca9p-183, 0x1.4e9dff427d7d5p-208,
    0x1.04f080c2fdb86p-284, 0x1.1900730122bd5p-316, 0x1.5af6426ded127p-85, 0x1.54eff1e733bbp-159,
    0x1.f77487a890b5dp-83, 0x1.f2114b9a4923fp-124, 0x1.0046d7b96b64fp-148, 0x1.25e28e31067c6p-293,
    0x1.2b18596636967p-111, 0x1.34ad4f3ea0394p-185, 0x1.d71a1c9c1f03fp-109, 0x1.bf0faa14d0474p-150,
    0x1.cc11a9de972d2p-175, 0x1.72ca10ed18a78p-94, 0x1.a837b96a1c2ep-168, 0x1.25e6b0d6c6f1ap-91,
    0x1.187a27a36ded2p-132, 0x1.20a33829e3953p-157, 0x1.8824d40a7a392p-173, 0x1.cbc22d51f0d6fp-202,
    0x1.2d0e4a8f9ce94p-190, 0x1.b381ce68836e6p-179, 0x1.b85fc56ddf2b4p-171, 0x1.181d7aa53ca6dp-211,
    0x1.69b5ecc789f03p-236, 0x1.db57a49ddff46p-188, 0x1.4533dc593d468p-176, 0x1.4ae2207c5bd7cp-217
  };
  constexpr std::size_t n = 25;
  REQUIRE(std::size(upper) == n * (n - 1) / 2);
  std::vector<double> matrix(n * n, 0.0);
  std::size_t next = 0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i + 1; j < n; ++j) matrix[i * n + j] = matrix[j * n + i] = upper[next++];
  std::vector<std::string> names(n);
  for (std::size_t i = 0; i < n; ++i) names[i] = "s" + std::to_string(i);
  Problem prob{ "stored_wdtw" };
  prob.set_data(Data(std::vector<std::vector<data_t>>(n, std::vector<data_t>{ 0.0 }), std::move(names))); // not read
  prob.set_distance_matrix(matrix.data(), n, true);
  REQUIRE(prob.is_distance_matrix_filled());
  const auto result = fast_pam(prob, 3);
  auto medoids = result.medoid_indices;
  std::sort(medoids.begin(), medoids.end());
  CHECK(result.converged);
  CHECK(medoids == std::vector<index_t>{ 0, 11, 13 });
}

TEST_CASE("FasterPAM reaches the optimum on the sample's WDTW distances over 87 orders of magnitude",
          "[.][clustering][scale][large]")
{
  // Hidden from the default run: 300 pairs of the full-length sample series take minutes in an unoptimised build.
  // Run it by hand with the tag [large].
  // The 25 sample series under WDTW have distances from 8e-96 to 8e-9; over all 2,300 medoid sets the optimum for
  // k = 3 is {0, 11, 13}, at 1e-5 of the cost BUILD leaves. There a swap estimate's rounding exceeds the true gains:
  // a threshold with an absolute floor stops at BUILD, and a swap kept without the recomputed cost falling cycles.
  auto prob = make_dummy_problem(25, 3);
  prob.set_variant(core::DTWVariant::WDTW);
  const auto result = fast_pam(prob, 3);
  auto medoids = result.medoid_indices;
  std::sort(medoids.begin(), medoids.end());
  CHECK(result.converged);
  CHECK(medoids == std::vector<index_t>{ 0, 11, 13 });
}
