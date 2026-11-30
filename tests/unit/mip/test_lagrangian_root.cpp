/**
 * @file test_lagrangian_root.cpp
 * @brief Correctness gate + solver comparison for the Lagrangian root bound
 *        (derivation: docs/content/math/lr-core.md).
 *
 * @details The checks (bands stated BEFORE the runs):
 *
 *   ORACLE   the brute-force IP oracle is validated on a hand-computed,
 *            NON-degenerate instance (never trust an oracle on a
 *            symmetric/uniform case only).
 *   BAND-LB  VALID BOUNDS on every instance (uniform + clustered, many seeds):
 *            lower_bound ≤ opt ≤ upper_bound. This is the fundamental
 *            correctness property of a Lagrangian bound + primal repair.
 *   BAND-P1  ROOT EXACTNESS on well-separated clustered data:
 *            ≥ 90% of instances have the root bound closed to the optimum and
 *            certified_optimal true. Falsified below 70%.
 *   BAND-CMP THREE-WAY AGREEMENT: LR upper_bound == brute-force optimum ==
 *            HiGHS compact-MIP cost (1e-6 rel) on clustered instances.
 *
 * The oracle enumerates all C(N,k) medoid subsets and is used only for N ≤ 14.
 *
 * @author Volkan Kumtepeli
 * @date 07 Jul 2026
 */

#include <dtwc.hpp>
#include <mip/lagrangian_root.hpp>
#include <mip/mip.hpp>

#include "lr_test_instances.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cinttypes> // PRId64
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using Catch::Matchers::WithinAbs;
using namespace dtwc;
using dtwc::mip::lagrangian_root;
using dtwc::mip::lagrangian_root_exact;
using dtwc::mip::LagrangianResult;

namespace {

using namespace lr_test;

/// Raw p-median cost of a medoid set on a dense D.
double cost_of(const std::vector<index_t> &medoids, const std::vector<double> &D, int N)
{
  double c = 0.0;
  for (int j = 0; j < N; ++j) {
    double best = kInf;
    for (index_t m : medoids) best = std::min(best, D[static_cast<std::size_t>(m) * N + j]);
    c += best;
  }
  return c;
}

// ---- HiGHS comparison plumbing ----

Problem make_problem_1d(const std::vector<double> &values, int k)
{
  const int N = static_cast<int>(values.size());
  std::vector<std::vector<data_t>> p_vec(static_cast<std::size_t>(N));
  std::vector<std::string> names(static_cast<std::size_t>(N));
  for (int i = 0; i < N; ++i) {
    p_vec[static_cast<std::size_t>(i)] = { values[static_cast<std::size_t>(i)] };
    names[static_cast<std::size_t>(i)] = "p" + std::to_string(i);
  }
  Problem prob("lr_compare");
  prob.set_data(Data(std::move(p_vec), std::move(names)));
  prob.set_n_clusters(k);
  prob.set_method(Method::MIP);
  prob.mip_settings.warm_start = true;
  prob.mip_settings.verbose_solver = false;
  prob.set_band(-1);
  return prob;
}

void require_highs_solver()
{
  if (!highs_solver_available())
    SKIP("HiGHS is not compiled into this build.");
}

} // namespace

// ===========================================================================
// ORACLE — validate the brute-force IP on a hand-computed non-degenerate case.
// ===========================================================================
TEST_CASE("brute-force p-median oracle is correct on a hand instance", "[lagrangian][oracle]")
{
  // Points at 0, 0.1, 10, 10.1 (1-D). k=2 ⇒ two clusters {0,0.1},{10,10.1};
  // optimum opens one medoid per cluster, cost = 0.1 + 0.1 = 0.2 (hand-checked).
  const int N = 4, k = 2;
  const std::vector<double> pos{ 0.0, 0.1, 10.0, 10.1 };
  const auto D = D_from_positions(pos);

  const auto orc = brute_force_pmedian(D, N, k);
  REQUIRE_THAT(orc.cost, WithinAbs(0.2, 1e-9));
  REQUIRE(orc.medoids.size() == 2);
}

// ===========================================================================
// BAND-LB — lower_bound ≤ opt ≤ upper_bound on EVERY instance.
// ===========================================================================
TEST_CASE("Lagrangian root brackets the optimum (valid bounds)", "[lagrangian][bounds]")
{
  const double rel = 1e-6, abs_slack = 1e-9;
  int checked = 0;

  for (unsigned seed = 1; seed <= 40; ++seed) {
    // Mix of instance sizes and regimes.
    const int N = 6 + static_cast<int>(seed % 9); // 6..14
    const int k = 2 + static_cast<int>(seed % 3); // 2..4

    for (int regime = 0; regime < 2; ++regime) {
      const std::vector<double> D =
        (regime == 0) ? uniform_D(N, seed) : D_from_positions(clustered_positions(N, k, seed));

      const auto orc = brute_force_pmedian(D, N, k);
      const LagrangianResult r = lagrangian_root(D.data(), N, k, /*initial_ub=*/-1.0);

      const double tolL = rel * std::max(1.0, std::abs(orc.cost)) + abs_slack;
      INFO("seed=" << seed << " N=" << N << " k=" << k << " regime=" << regime
                   << " LB=" << r.lower_bound << " opt=" << orc.cost << " UB=" << r.upper_bound);
      REQUIRE(r.lower_bound <= orc.cost + tolL); // weak duality: LB ≤ opt
      REQUIRE(r.upper_bound >= orc.cost - tolL); // primal feasible: opt ≤ UB
      REQUIRE(static_cast<int>(r.medoids.size()) == k);
      ++checked;
    }
  }
  REQUIRE(checked == 80);
}

TEST_CASE("Lagrangian root ignores non-positive initial_ub = 0.0 and bootstraps a valid primal bound",
          "[lagrangian][bounds]")
{
  const int N = 10, k = 3;
  const auto D = D_from_positions(clustered_positions(N, k, 2026));
  const auto orc = brute_force_pmedian(D, N, k);
  REQUIRE(orc.cost > 0.0);

  const LagrangianResult r = lagrangian_root(D.data(), N, k, /*initial_ub=*/0.0);
  const double tol = 1e-6 * std::max(1.0, std::abs(orc.cost)) + 1e-9;
  CHECK(r.lower_bound <= orc.cost + tol);
  CHECK(r.upper_bound >= orc.cost - tol);
  CHECK(static_cast<int>(r.medoids.size()) == k);

  const LagrangianResult ex = lagrangian_root_exact(D.data(), N, k, /*initial_ub=*/0.0);
  CHECK(ex.certified_optimal);
  CHECK_THAT(ex.upper_bound, WithinAbs(orc.cost, tol));
}

// ===========================================================================
// BAND-P1 — root exactness on well-separated clustered data:
//           ≥ 90% certified optimal with LB closed to the optimum.
// ===========================================================================
TEST_CASE("Lagrangian root certifies optimum on clustered data (P1)", "[lagrangian][P1]")
{
  const int trials = 40;
  int within_1em3 = 0, within_1em6 = 0, ub_opt = 0;
  double max_gap = 0.0;

  for (unsigned seed = 1; seed <= static_cast<unsigned>(trials); ++seed) {
    const int k = 3;
    const int N = 12 + static_cast<int>(seed % 3); // 12..14, multiple points/cluster
    const auto pos = clustered_positions(N, k, 1000 + seed);
    const auto D = D_from_positions(pos);

    const auto orc = brute_force_pmedian(D, N, k);
    const LagrangianResult r = lagrangian_root(D.data(), N, k, /*initial_ub=*/-1.0);

    // Relative optimality gap of the ROOT BOUND vs the true optimum.
    const double rel_gap = (orc.cost - r.lower_bound) / std::max(std::abs(orc.cost), 1e-12);
    max_gap = std::max(max_gap, rel_gap);
    if (rel_gap <= 1e-3) ++within_1em3; // BAND-P1 metric: gap ≤ 0.1%
    if (rel_gap <= 1e-6) ++within_1em6;
    if (std::abs(r.upper_bound - orc.cost) <= 1e-6 * std::max(1.0, std::abs(orc.cost)))
      ++ub_opt; // primal repair found the optimum
  }

  INFO("within_0.1%=" << within_1em3 << "/" << trials
                      << " within_1e-6=" << within_1em6 << "/" << trials
                      << " ub_optimal=" << ub_opt << "/" << trials
                      << " max_root_gap=" << max_gap);
  // Registered BAND-P1: root gap ≤ 0.1% on ≥ 90% (falsified below 70% = 28/40).
  REQUIRE(within_1em3 >= 36);
  // Primal repair should find the optimum on well-separated clusters.
  REQUIRE(ub_opt >= 36);
}

// ===========================================================================
// BAND-CMP — LR upper_bound == brute-force optimum == HiGHS compact-MIP cost.
// ===========================================================================
TEST_CASE("Lagrangian root agrees with the exact MIP solver", "[lagrangian][compare]")
{
  require_highs_solver();

  for (unsigned seed = 1; seed <= 6; ++seed) {
    const int k = 3;
    const int N = 12;
    const auto pos = clustered_positions(N, k, 5000 + seed);
    const auto D = D_from_positions(pos);

    const auto orc = brute_force_pmedian(D, N, k);
    const LagrangianResult lr = lagrangian_root(D.data(), N, k, -1.0);

    // Exact MIP on the SAME instance (1-D series ⇒ DTW distance = |Δ|).
    Problem prob = make_problem_1d(pos, k);
    REQUIRE(prob.set_solver(Solver::HiGHS));
    prob.cluster();
    const double mip_cost = cost_of(prob.centroids_ind, D, N);

    const double tol = 1e-6 * std::max(1.0, std::abs(orc.cost));
    INFO("seed=" << seed << " oracle=" << orc.cost << " LR_UB=" << lr.upper_bound
                 << " MIP=" << mip_cost << " LR_LB=" << lr.lower_bound << " n_core=" << lr.core.size());
    REQUIRE_THAT(lr.upper_bound, WithinAbs(orc.cost, tol)); // LR primal == optimum
    REQUIRE_THAT(mip_cost, WithinAbs(orc.cost, tol));       // MIP == optimum
    REQUIRE(lr.lower_bound <= orc.cost + tol);              // LR bound valid
  }
}

// ===========================================================================
// EXACT — LR-bounded branch-and-bound on y over the core certifies
// the TRUE optimum on every instance (the primary gate: matches proven
// optima 1e-6 rel), and the tree engages on the adversarial regime.
// ===========================================================================
TEST_CASE("Exact LR-core B&B certifies the optimum on clustered data", "[lagrangian][exact]")
{
  for (unsigned seed = 1; seed <= 8; ++seed) {
    const int N = 12, k = 3;
    const auto pos = clustered_positions(N, k, 6000 + seed);
    const auto D = D_from_positions(pos);
    const auto orc = brute_force_pmedian(D, N, k);

    const LagrangianResult ex = lagrangian_root_exact(D.data(), N, k, -1.0);
    const double tol = 1e-6 * std::max(1.0, std::abs(orc.cost));
    INFO("seed=" << seed << " oracle=" << orc.cost << " exact_UB=" << ex.upper_bound
                 << " exact_LB=" << ex.lower_bound << " nodes=" << ex.nodes);
    REQUIRE(ex.certified_optimal);                                     // proven optimal.
    REQUIRE_THAT(ex.upper_bound, WithinAbs(orc.cost, tol));            // == the true optimum.
    REQUIRE_THAT(ex.lower_bound, WithinAbs(ex.upper_bound, tol));      // gap closed.
    REQUIRE_THAT(cost_of(ex.medoids, D, N), WithinAbs(orc.cost, tol)); // medoids realise it.
  }
}

TEST_CASE("Exact LR-core B&B matches the oracle on the adversarial regime", "[lagrangian][exact]")
{
  int checked = 0, engaged = 0;
  std::int64_t total_nodes = 0;
  for (unsigned seed = 1; seed <= 24; ++seed) {
    const int N = 12 + static_cast<int>(seed % 3); // 12..14
    const int k = 3 + static_cast<int>(seed % 2);  // 3..4
    const auto D = uniform_D(N, 9000 + seed);      // uniform non-metric ⇒ nonzero integrality gap.
    const auto orc = brute_force_pmedian(D, N, k);

    const LagrangianResult ex = lagrangian_root_exact(D.data(), N, k, -1.0);
    const double tol = 1e-6 * std::max(1.0, std::abs(orc.cost));
    INFO("seed=" << seed << " N=" << N << " k=" << k << " oracle=" << orc.cost
                 << " exact=" << ex.upper_bound << " nodes=" << ex.nodes);
    REQUIRE(ex.certified_optimal);
    REQUIRE_THAT(ex.upper_bound, WithinAbs(orc.cost, tol)); // exact even when the root gap is open.
    REQUIRE_THAT(cost_of(ex.medoids, D, N), WithinAbs(orc.cost, tol));
    total_nodes += ex.nodes;
    if (ex.nodes > 0) ++engaged;
    ++checked;
  }
  std::printf("[lagrangian][exact] adversarial: %d instances, tree engaged on %d, total nodes=%" PRId64 "\n",
              checked,
              engaged,
              total_nodes);
  REQUIRE(checked == 24);
  REQUIRE(engaged >= 1); // the branch-and-bound must actually run on the adversarial regime.
}

// ===========================================================================
// API — Method::LRCore drives Problem::cluster() to the exact optimum.
// ===========================================================================
TEST_CASE("Method::LRCore clusters a Problem to the proven optimum", "[lagrangian][lrcore][api]")
{
  for (unsigned seed = 1; seed <= 6; ++seed) {
    const int k = 3, N = 12;
    const auto pos = clustered_positions(N, k, 4200 + seed);
    const auto D = D_from_positions(pos);
    const auto orc = brute_force_pmedian(D, N, k);

    Problem prob = make_problem_1d(pos, k);
    prob.set_method(Method::LRCore);
    prob.cluster();

    REQUIRE(static_cast<int>(prob.centroids_ind.size()) == k);
    REQUIRE(static_cast<int>(prob.clusters_ind.size()) == N);
    // centroids_ind holds medoid point indices; its cost must be the optimum.
    const double tol = 1e-6 * std::max(1.0, std::abs(orc.cost));
    INFO("seed=" << seed << " oracle=" << orc.cost << " lrcore=" << cost_of(prob.centroids_ind, D, N));
    REQUIRE_THAT(cost_of(prob.centroids_ind, D, N), WithinAbs(orc.cost, tol));
    // The invariants of an exact p-median clustering: distinct medoids, each in its own cluster.
    auto sorted = prob.centroids_ind;
    std::sort(sorted.begin(), sorted.end());
    REQUIRE(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
    for (int c = 0; c < k; ++c)
      REQUIRE(prob.clusters_ind[static_cast<std::size_t>(prob.centroids_ind[static_cast<std::size_t>(c)])] == c);
    // clusters_ind[j] indexes into centroids_ind ⇒ each label is a valid cluster.
    for (int j = 0; j < N; ++j) {
      REQUIRE(prob.clusters_ind[static_cast<std::size_t>(j)] >= 0);
      REQUIRE(prob.clusters_ind[static_cast<std::size_t>(j)] < k);
    }
  }
}
