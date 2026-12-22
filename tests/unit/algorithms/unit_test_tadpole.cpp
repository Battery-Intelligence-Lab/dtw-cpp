/**
 * @file unit_test_tadpole.cpp
 * @brief TADPole density-peaks clustering — admissibility, oracle, pruning bench.
 *
 * @details TADPole (Begum et al. KDD 2015 / arXiv:1612.00637) is density-peaks
 *   clustering (Rodriguez & Laio, Science 2014) with admissible LB/UB DTW pruning.
 *   Its Theorem 1 guarantees the clustering labels are EXACTLY those of brute-force
 *   density-peaks (all DTW computed). We test that guarantee three ways:
 *     (1) an INDEPENDENT brute-force density-peaks oracle re-implemented here from
 *         the documented conventions (a second implementation);
 *     (2) prune ON vs prune OFF from the SAME call — the pruning flag toggles only
 *         whether a DTW is skipped, so any label/medoid/cost difference falsifies
 *         admissibility;
 *     (3) the Euclidean UB and LB_Keogh really bound DTW (case B/C correctness).
 *
 * Registered bands (stated BEFORE the runs):
 *   BAND-ADMISSIBLE [HARD] — tadpole(prune=true) and tadpole(prune=false) return
 *       DIGIT-IDENTICAL labels + medoids (integers) and total_cost within
 *       1e-9·max(1,cost), for every tested (data, dc, k, band). A difference
 *       FALSIFIES the pruning's admissibility.
 *   BAND-ORACLE     [HARD] — tadpole(prune=true) labels + medoids EQUAL the
 *       independent brute-force density-peaks oracle's, same conditions.
 *   BAND-BOUNDS     [HARD] — for equal-length pairs, LB_Keogh(band) ≤ DTW(band) ≤
 *       Σ_t|x_t−y_t| (diagonal Euclidean UB). Violating the UB would let case B
 *       count a non-neighbour; violating the LB would let case C drop a neighbour.
 *   BAND-PRUNE      [ADVISORY→HARD floor, [.] bench] — on equal-length clustered
 *       data (N=200, len=64, band=10%, dc≈2nd percentile) the fraction of the
 *       N(N−1)/2 brute-force DTWs avoided is ≥ 0.50 (paper reports 80–88%). The
 *       ≥0.50 floor is a HARD assertion; the exact % is advisory (machine/data).
 *
 * @author Volkan Kumtepeli
 * @date 08 Jul 2026
 */

#include <dtwc.hpp>
#include <algorithms/tadpole.hpp>
#include <core/lower_bound_impl.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <new>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <vector>

using Catch::Matchers::Message;
using Catch::Matchers::MessageMatches;
using Catch::Matchers::StartsWith;
using Catch::Matchers::WithinAbs;
using namespace dtwc;

namespace {

constexpr double kInf = std::numeric_limits<double>::max();

/// Equal-length (UCR-style) data with `k_true` well-separated sinusoidal clusters,
/// interleaved by index (clusters are NOT index-contiguous, a harder layout).
/// Deterministic given `seed`.
Problem make_clusters(int N, int k_true, int len, int band, unsigned seed = 1)
{
  std::mt19937 rng(seed);
  std::normal_distribution<double> jit(0.0, 0.4);
  std::vector<std::vector<data_t>> vecs;
  std::vector<std::string> names;
  vecs.reserve(N);
  names.reserve(N);
  for (int i = 0; i < N; ++i) {
    const int g = i % k_true;                 // interleaved cluster id
    const double base = g * 100.0;            // clusters 100 apart ⇒ well separated
    const double freq = 0.20 + 0.05 * g;
    const double phase = 0.3 * g;
    std::vector<data_t> ts(static_cast<std::size_t>(len));
    for (int t = 0; t < len; ++t)
      ts[t] = base + 10.0 * std::sin(freq * t + phase) + jit(rng);
    vecs.emplace_back(std::move(ts));
    names.push_back("s" + std::to_string(i));
  }
  Problem prob("tadpole_test");
  prob.set_data(Data(std::move(vecs), std::move(names)));
  prob.set_band(band);
  return prob;
}

/// Independent brute-force density-peaks (NO pruning, NO shared code with
/// tadpole.cpp), using the SAME documented conventions so labels are comparable.
core::ClusteringResult oracle_dp(Problem& prob, int k, double dc)
{
  const int N = static_cast<int>(prob.size());
  prob.fill_distance_matrix();
  auto D = [&](index_t i, index_t j) { return prob.dist_by_ind(i, j); };

  std::vector<index_t> rho(N, 0);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j)
      if (i != j && D(i, j) < dc) ++rho[i];

  auto higher = [&](int a, int b) { return rho[a] > rho[b] || (rho[a] == rho[b] && a < b); };

  std::vector<double> delta(N, kInf);
  std::vector<index_t> parent(N, -1);
  for (int i = 0; i < N; ++i) {
    double best = kInf;
    int bp = -1;
    for (int q = 0; q < N; ++q) {
      if (q == i || !higher(q, i)) continue;
      const double d = D(i, q);
      if (d < best) { best = d; bp = q; }
    }
    delta[i] = best;
    parent[i] = bp;
  }
  int densest = -1;
  for (int i = 0; i < N; ++i)
    if (parent[i] < 0) { densest = i; break; }
  if (densest >= 0) {
    double mx = 0.0;
    for (int i = 0; i < N; ++i)
      if (i != densest && delta[i] < kInf) mx = std::max(mx, delta[i]);
    delta[densest] = mx;
  }

  std::vector<double> g(N);
  for (int i = 0; i < N; ++i) g[i] = static_cast<double>(rho[i]) * delta[i];
  std::vector<index_t> bg(N);
  std::iota(bg.begin(), bg.end(), 0);
  std::sort(bg.begin(), bg.end(), [&](index_t a, index_t b) { return g[a] != g[b] ? g[a] > g[b] : higher(a, b); });

  std::vector<index_t> label(N, -1), col(k);
  std::vector<char> isc(N, 0);
  for (int c = 0; c < k; ++c) { isc[bg[c]] = 1; label[bg[c]] = c; col[c] = bg[c]; }

  std::vector<index_t> order(N);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](index_t a, index_t b) { return rho[a] != rho[b] ? rho[a] > rho[b] : a < b; });
  for (int r = 0; r < N; ++r) {
    const index_t p = order[r];
    if (isc[p]) continue;
    const index_t par = parent[p];
    label[p] = (par >= 0 && label[par] >= 0) ? label[par] : 0;
  }

  core::ClusteringResult res;
  res.labels = label;
  res.medoid_indices = col;
  double cost = 0.0;
  for (int i = 0; i < N; ++i)
    if (i != col[label[i]]) cost += D(i, col[label[i]]);
  res.total_cost = cost;
  return res;
}

int pct_band(int len, double frac) { return std::max(1, static_cast<int>(frac * len)); }

} // namespace


TEST_CASE("TADPole: pruning is admissible (prune on == prune off)", "[tadpole][admissible]")
{
  // BAND-ADMISSIBLE [HARD]: identical labels/medoids, cost within 1e-9·max(1,cost).
  struct Cfg { int N, k_true, len, band, k; double dc; };
  const std::vector<Cfg> cfgs = {
    { 40, 3, 32, 4, 3, -1.0 },   // auto dc
    { 60, 4, 40, 6, 4, -1.0 },
    { 50, 2, 24, 3, 2, -1.0 },
    { 45, 3, 30, 4, 5, -1.0 },   // k > k_true
    { 40, 3, 32, 4, 1, -1.0 },   // k = 1
  };

  for (const auto& c : cfgs) {
    Problem prob = make_clusters(c.N, c.k_true, c.len, c.band);
    const double dc = (c.dc > 0.0) ? c.dc : algorithms::tadpole_auto_dc(prob, 3.0);
    INFO("N=" << c.N << " k=" << c.k << " band=" << c.band << " dc=" << dc);

    // Fresh problems so the internal DTW cache does not leak between runs.
    Problem pa = make_clusters(c.N, c.k_true, c.len, c.band);
    Problem pb = make_clusters(c.N, c.k_true, c.len, c.band);

    algorithms::TADPoleStats sp{}, sb{};
    auto pruned = algorithms::tadpole(pa, c.k, dc, /*prune=*/true, &sp);
    auto brute  = algorithms::tadpole(pb, c.k, dc, /*prune=*/false, &sb);

    REQUIRE(pruned.labels == brute.labels);
    REQUIRE(pruned.medoid_indices == brute.medoid_indices);
    REQUIRE_THAT(pruned.total_cost,
                 WithinAbs(brute.total_cost, 1e-9 * std::max(1.0, brute.total_cost)));

    // Brute path computes every pair; pruned path skips some (equal-length data).
    REQUIRE(sb.pruned_fraction() == 0.0);
    REQUIRE(sp.pruned_fraction() > 0.0);
    REQUIRE(sp.total_pairs == static_cast<std::size_t>(c.N) * (c.N - 1) / 2);
  }
}

TEST_CASE("TADPole: matches independent brute-force density-peaks oracle", "[tadpole][oracle]")
{
  // BAND-ORACLE [HARD]: labels + medoids equal a second, independent implementation.
  struct Cfg { int N, k_true, len, band, k; };
  const std::vector<Cfg> cfgs = {
    { 36, 3, 28, 4, 3 },
    { 48, 4, 32, 5, 4 },
    { 30, 2, 20, 2, 2 },
    { 40, 3, 24, 3, 6 },
  };
  for (const auto& c : cfgs) {
    Problem pref = make_clusters(c.N, c.k_true, c.len, c.band);
    const double dc = algorithms::tadpole_auto_dc(pref, 3.0);
    INFO("N=" << c.N << " k=" << c.k << " dc=" << dc);

    Problem po = make_clusters(c.N, c.k_true, c.len, c.band);
    Problem pt = make_clusters(c.N, c.k_true, c.len, c.band);
    auto oracle = oracle_dp(po, c.k, dc);
    auto got = algorithms::tadpole(pt, c.k, dc, /*prune=*/true);

    REQUIRE(got.labels == oracle.labels);
    REQUIRE(got.medoid_indices == oracle.medoid_indices);
    REQUIRE_THAT(got.total_cost, WithinAbs(oracle.total_cost, 1e-9 * std::max(1.0, oracle.total_cost)));
  }
}

TEST_CASE("TADPole: LB_Keogh <= DTW <= Euclidean UB on equal-length pairs", "[tadpole][bounds]")
{
  // BAND-BOUNDS [HARD]: the case-B upper bound and case-C lower bound are valid.
  const int len = 40, band = pct_band(len, 0.1);
  Problem prob = make_clusters(50, 3, len, band);
  prob.fill_distance_matrix();
  std::vector<core::Envelope> envs(prob.size());
  for (std::size_t i = 0; i < prob.size(); ++i)
    envs[i] = core::compute_envelope(prob.series(i), band);

  std::size_t checks = 0;
  for (int i = 0; i < static_cast<int>(prob.size()); ++i)
    for (int j = i + 1; j < static_cast<int>(prob.size()); ++j) {
      auto x = prob.series(i);
      auto y = prob.series(j);
      const double dtw = prob.dist_by_ind(i, j);
      double ub = 0.0;
      for (std::size_t t = 0; t < x.size(); ++t) ub += std::abs(x[t] - y[t]);
      const double lb = core::lb_keogh_symmetric(x, envs[i], y, envs[j]);
      REQUIRE(lb <= dtw + 1e-9);
      REQUIRE(dtw <= ub + 1e-9);
      ++checks;
    }
  REQUIRE(checks > 0);
}

TEST_CASE("TADPole: recovers well-separated cluster structure", "[tadpole][quality]")
{
  // Two clusters 100 apart, interleaved by index: a correct clusterer must put all
  // even indices in one label and all odd in the other (not self-consistent noise).
  const int N = 40, len = 32, band = pct_band(len, 0.1);
  Problem prob = make_clusters(N, 2, len, band);
  const double dc = algorithms::tadpole_auto_dc(prob, 5.0);

  Problem pt = make_clusters(N, 2, len, band);
  auto res = algorithms::tadpole(pt, 2, dc, /*prune=*/true);

  // All members of ground-truth group g (indices i with i%2==g) share one label.
  const index_t lab_even = res.labels[0];
  const index_t lab_odd = res.labels[1];
  REQUIRE(lab_even != lab_odd);
  for (int i = 0; i < N; ++i)
    REQUIRE(res.labels[i] == (i % 2 == 0 ? lab_even : lab_odd));
}

TEST_CASE("TADPole: edge cases (k=1, k=N, N=1, identical series)", "[tadpole][edge]")
{
  SECTION("k = 1 puts everything in one cluster") {
    Problem prob = make_clusters(30, 3, 24, 3);
    auto res = algorithms::tadpole(prob, 1, algorithms::tadpole_auto_dc(prob, 3.0), true);
    REQUIRE(res.medoid_indices.size() == 1);
    for (index_t l : res.labels) REQUIRE(l == 0);
  }
  SECTION("k = N gives each point its own cluster") {
    const int N = 12;
    Problem prob = make_clusters(N, 3, 20, 3);
    auto res = algorithms::tadpole(prob, N, 1.0, true);
    std::vector<index_t> ls = res.labels;
    std::sort(ls.begin(), ls.end());
    ls.erase(std::unique(ls.begin(), ls.end()), ls.end());
    REQUIRE(static_cast<int>(ls.size()) == N);
  }
  SECTION("a gamma tie goes to the denser point") {
    // Banded DTW is not transitive at distance 0: d(0,1) = d(1,2) = 0 but d(0,2) = 1, so with
    // dc = 0.5 rho = {1, 2, 1} and every gamma is 0. The densest series 1 must still be the centre.
    std::vector<std::vector<data_t>> v{ { 0, 0, 0, 1 }, { 0, 0, 1, 1 }, { 0, 1, 1, 1 } };
    std::vector<std::string> nm{ "a", "b", "c" };
    Problem prob("gamma_tie");
    prob.set_data(Data(std::move(v), std::move(nm)));
    prob.set_band(1);
    const auto res = algorithms::tadpole(prob, 1, 0.5, true);
    REQUIRE(res.medoid_indices == std::vector<index_t>{ 1 });
    REQUIRE(res.total_cost == 0.0);
  }
  SECTION("tadpole_auto_dc refuses a percentile outside (0, 100), whatever N") {
    Problem one("one_series");
    one.set_data(Data(std::vector<std::vector<data_t>>{ { 1.0, 2.0 } }, std::vector<std::string>{ "only" }));
    REQUIRE_THROWS_AS(algorithms::tadpole_auto_dc(one, -5.0), InvalidInput);
    Problem several = make_clusters(10, 2, 8, 2);
    REQUIRE_THROWS_AS(algorithms::tadpole_auto_dc(several, std::numeric_limits<double>::quiet_NaN()), InvalidInput);
  }
  SECTION("N = 1") {
    std::vector<std::vector<data_t>> v{ { 1.0, 2.0, 3.0 } };
    std::vector<std::string> nm{ "only" };
    Problem prob("one");
    prob.set_data(Data(std::move(v), std::move(nm)));
    auto res = algorithms::tadpole(prob, 1, 1.0, true);
    REQUIRE(res.labels.size() == 1);
    REQUIRE(res.labels[0] == 0);
  }
  SECTION("identical series: prune == brute, no crash") {
    const int N = 20, len = 16, band = 2;
    std::vector<std::vector<data_t>> v;
    std::vector<std::string> nm;
    for (int i = 0; i < N; ++i) {
      std::vector<data_t> s(len);
      for (int t = 0; t < len; ++t) s[t] = std::sin(0.3 * t);
      v.push_back(std::move(s));
      nm.push_back("id" + std::to_string(i));
    }
    Problem pa("idA"), pb("idB");
    pa.set_data(Data(std::vector<std::vector<data_t>>(v), std::vector<std::string>(nm)));
    pb.set_data(Data(std::move(v), std::move(nm)));
    pa.set_band(band);
    pb.set_band(band);
    auto ra = algorithms::tadpole(pa, 3, 0.5, /*prune=*/true);
    auto rb = algorithms::tadpole(pb, 3, 0.5, /*prune=*/false);
    REQUIRE(ra.labels == rb.labels);
    REQUIRE(ra.medoid_indices == rb.medoid_indices);
  }
}

TEST_CASE("TADPole: unequal-length series fall back to exact (still admissible)", "[tadpole][varlen]")
{
  // Variable-length series: LB/UB pruning is disabled per pair; result must still
  // equal the oracle (correctness holds, only pruning degrades).
  const int N = 30;
  std::vector<std::vector<data_t>> v;
  std::vector<std::string> nm;
  std::mt19937 rng(7); // NOLINT(cert-msc51-cpp) fixed seed: deterministic fixture, not security
  std::normal_distribution<double> jit(0.0, 0.4);
  for (int i = 0; i < N; ++i) {
    const int g = i % 3;
    const int len = 20 + (i % 4);                 // variable length
    std::vector<data_t> s(static_cast<std::size_t>(len));
    for (int t = 0; t < len; ++t) s[t] = g * 50.0 + std::sin(0.25 * t) + jit(rng);
    v.push_back(std::move(s));
    nm.push_back("v" + std::to_string(i));
  }
  Problem po("vo"), pt("vt");
  po.set_data(Data(std::vector<std::vector<data_t>>(v), std::vector<std::string>(nm)));
  pt.set_data(Data(std::move(v), std::move(nm)));
  po.set_band(3);
  pt.set_band(3);
  const double dc = algorithms::tadpole_auto_dc(po, 5.0);
  auto oracle = oracle_dp(po, 3, dc);
  auto got = algorithms::tadpole(pt, 3, dc, /*prune=*/true);
  REQUIRE(got.labels == oracle.labels);
  REQUIRE(got.medoid_indices == oracle.medoid_indices);
}

TEST_CASE("TADPole: >=50% of brute-force DTW calls pruned", "[.][tadpole][bench]")
{
  // BAND-PRUNE: hard floor 0.50 on the fraction of N(N-1)/2 DTWs avoided.
  const int N = 200, len = 64;
  const int band = pct_band(len, 0.1);
  Problem prob = make_clusters(N, 5, len, band);
  const double dc = algorithms::tadpole_auto_dc(prob, 2.0);

  Problem pt = make_clusters(N, 5, len, band);
  algorithms::TADPoleStats st{};
  auto res = algorithms::tadpole(pt, 5, dc, /*prune=*/true, &st);

  const double frac = st.pruned_fraction();
  std::printf("[tadpole][bench] N=%d len=%d band=%d dc=%.4g | dtw_calls=%zu / %zu pairs | "
              "pruned=%.1f%% (LB=%zu UB=%zu)\n",
              N, len, band, dc, st.dtw_calls, st.total_pairs, 100.0 * frac,
              st.pruned_by_lb, st.pruned_by_ub);
  REQUIRE(res.labels.size() == static_cast<std::size_t>(N));
  REQUIRE(frac >= 0.50);
}

TEST_CASE("TADPole: Float32 data disables LB/UB pruning (A1)", "[tadpole][float32]")
{
  // Regression: `bounds_valid` gated on variant/ndim/missing_strategy only, so
  // under Precision::Float32 LB/UB came from float64 storage while exact() routes
  // through Problem::dist_by_ind, which does branch on is_f32(): different data on
  // the two sides of the bound, so the prune stops being admissible.
  // barycenter.cpp:150 already handled this.
  // Contract: on Float32 input, prune=true must equal prune=false exactly, AND it
  // must do so by not pruning at all — the ledger has to show zero LB/UB decisions
  // and pruning_enabled == false, so the fallback is observable rather than silent.
  // The f64 control below keeps this from passing vacuously (i.e. if bounds_valid
  // returned false for every input).
  const int N = 24, len = 16;
  std::vector<std::vector<float>> v;
  std::vector<std::string> nm;
  for (int i = 0; i < N; ++i) {
    const int g = i % 3;
    std::vector<float> s(static_cast<std::size_t>(len));
    for (int t = 0; t < len; ++t)
      s[static_cast<std::size_t>(t)] =
        static_cast<float>(g * 20.0 + std::sin(0.3 * t + 0.11 * i));
    v.push_back(std::move(s));
    nm.push_back("f" + std::to_string(i));
  }
  Problem pa("f32A"), pb("f32B");
  pa.set_data(Data(std::vector<std::vector<float>>(v), std::vector<std::string>(nm)));
  pb.set_data(Data(std::move(v), std::move(nm)));
  REQUIRE(pa.data().is_f32());
  pa.set_band(3);
  pb.set_band(3);

  const double dc = algorithms::tadpole_auto_dc(pa, 5.0);
  algorithms::TADPoleStats sp{}, sb{};
  auto pruned = algorithms::tadpole(pa, 3, dc, /*prune=*/true, &sp);
  auto brute = algorithms::tadpole(pb, 3, dc, /*prune=*/false, &sb);
  REQUIRE(pruned.labels == brute.labels);
  REQUIRE(pruned.medoid_indices == brute.medoid_indices);

  // The requested prune was refused, and refused loudly.
  REQUIRE_FALSE(sp.pruning_enabled);
  REQUIRE(sp.pruned_by_lb == 0);
  REQUIRE(sp.pruned_by_ub == 0);
  REQUIRE(sp.dtw_calls == sb.dtw_calls); // identical work to the brute oracle
  REQUIRE(sp.pruned_fraction() == 0.0);

  // f64 control on the SAME numbers: with the only difference being storage
  // precision, pruning must actually engage. Without this the assertions above
  // would still hold if bounds_valid rejected every input.
  std::vector<std::vector<data_t>> d;
  std::vector<std::string> dn;
  for (int i = 0; i < N; ++i) {
    std::vector<data_t> s(static_cast<std::size_t>(len));
    for (int t = 0; t < len; ++t)
      s[static_cast<std::size_t>(t)] =
        static_cast<data_t>(static_cast<float>((i % 3) * 20.0 + std::sin(0.3 * t + 0.11 * i)));
    d.push_back(std::move(s));
    dn.push_back("d" + std::to_string(i));
  }
  Problem pd("f64ctl");
  pd.set_data(Data(std::move(d), std::move(dn)));
  REQUIRE_FALSE(pd.data().is_f32());
  pd.set_band(3);

  algorithms::TADPoleStats sd{};
  algorithms::tadpole(pd, 3, algorithms::tadpole_auto_dc(pd, 5.0), /*prune=*/true, &sd);
  REQUIRE(sd.pruning_enabled);
  REQUIRE(sd.pruned_by_lb + sd.pruned_by_ub > 0);
  REQUIRE(sd.dtw_calls < sd.total_pairs);
}

TEST_CASE("TADPole: pruned and unpruned runs agree on a supplied distance matrix", "[tadpole][matrix]")
{
  // A matrix written through writable_distance_matrix(), as --dist-matrix and set_distance_matrix supply one, need not
  // be the DTW of the stored series (here it is a tenth of it), so bounds computed from the series say nothing about
  // it: the pruned run must take its neighbours from the matrix, as the unpruned run does.
  const auto supplied = [] {
    const std::vector<std::vector<data_t>> values{ { 0.0 }, { 1.0 }, { 10.0 }, { 10.5 }, { 20.0 } };
    const std::vector<std::string> names{ "A", "B", "C", "D", "E" };
    Problem own("own"), prob("supplied");
    own.set_data(Data(std::vector<std::vector<data_t>>(values), std::vector<std::string>(names)));
    own.fill_distance_matrix();
    prob.set_data(Data(std::vector<std::vector<data_t>>(values), std::vector<std::string>(names)));
    auto &matrix = prob.writable_distance_matrix();
    matrix.resize(values.size());
    for (std::size_t i = 0; i < values.size(); ++i)
      for (std::size_t j = i; j < values.size(); ++j) matrix.set(i, j, own.distance_matrix().get(i, j) / 10.0);
    prob.fill_distance_matrix(); // commits the writes
    return prob;
  };
  Problem pa = supplied(), pb = supplied();
  REQUIRE(pa.is_distance_matrix_filled());
  const auto pruned = algorithms::tadpole(pa, 2, 1.0, /*prune=*/true);
  const auto brute = algorithms::tadpole(pb, 2, 1.0, /*prune=*/false);
  CHECK(pruned.labels == brute.labels);
  CHECK(pruned.medoid_indices == brute.medoid_indices);
}

TEST_CASE("TADPole: a failure in either parallel stage reaches the caller as it was thrown", "[tadpole][failure]")
{
  // An exception may not leave an OpenMP region (the process would end), so each stage keeps a thread's failure and
  // rethrows the lowest index's after its join, its type and text unchanged. The seam is the Problem's own bound DTW
  // function, which both stages call: dtw_function() returns a reference to the Problem's member (no const object),
  // replaced here by one that throws for a pair of series of two clusters and computes every other pair. Without
  // pruning, Stage 1 computes every pair and throws there. With pruning, Stage 1 skips every such pair (LB >= dc,
  // checked below) and Stage 2 computes one: a cluster's densest point that is not the densest of all has its
  // higher-density points in other clusters only, and the first of them no bound skips.
  const int N = 30, k = 3, len = 32, band = 3;
  Problem prob = make_clusters(N, k, len, band); // series i in cluster i % k, the clusters 100 apart
  const double dc = algorithms::tadpole_auto_dc(prob, 2.0);
  std::vector<core::Envelope> envs(N);
  for (int i = 0; i < N; ++i) envs[i] = core::compute_envelope(prob.series(i), band);
  double least_lb = kInf; // of the pairs of two clusters
  for (int i = 0; i < N; ++i)
    for (int j = i + 1; j < N; ++j)
      if (i % k != j % k)
        least_lb = std::min(least_lb, core::lb_keogh_symmetric(prob.series(i), envs[i], prob.series(j), envs[j]));
  REQUIRE(least_lb >= dc);

  auto &bound = const_cast<Problem::dtw_fn_t &>(prob.dtw_function());
  const Problem::dtw_fn_t computed = bound;
  std::vector<const data_t *> first(N);
  for (int i = 0; i < N; ++i) first[i] = prob.series(i).data();
  const auto index_of = [&](std::span<const data_t> s) {
    return static_cast<int>(std::find(first.begin(), first.end(), s.data()) - first.begin());
  };
  const auto refusing = [&](auto refuse) { // refuse(i, j) throws
    return Problem::dtw_fn_t([&, refuse](std::span<const data_t> x, std::span<const data_t> y) -> data_t {
      const int i = index_of(x), j = index_of(y);
      if (i % k != j % k) refuse(i, j);
      return computed(x, y);
    });
  };
  const auto no_memory = refusing([](int, int) { throw std::bad_alloc(); });
  const auto invalid = refusing([](int i, int j) {
    throw InvalidInput("refused: series " + std::to_string(i) + " and " + std::to_string(j));
  });

  SECTION("Stage 1, every pair computed")
  {
    bound = no_memory;
    REQUIRE_THROWS_AS(algorithms::tadpole(prob, k, dc, /*prune=*/false), std::bad_alloc);
    bound = invalid; // the lowest index's: series 0 and 1 are of two clusters
    REQUIRE_THROWS_MATCHES(algorithms::tadpole(prob, k, dc, /*prune=*/false), InvalidInput,
                           Message("refused: series 0 and 1"));
  }
  SECTION("Stage 2, Stage 1 pruned")
  {
    bound = no_memory;
    REQUIRE_THROWS_AS(algorithms::tadpole(prob, k, dc, /*prune=*/true), std::bad_alloc);
    bound = invalid;
    REQUIRE_THROWS_MATCHES(algorithms::tadpole(prob, k, dc, /*prune=*/true), InvalidInput,
                           MessageMatches(StartsWith("refused: series ")));
  }

  // The process lives on, and with its own function again the Problem clusters as a fresh one does.
  bound = computed;
  Problem fresh = make_clusters(N, k, len, band);
  const auto expected = algorithms::tadpole(fresh, k, dc, /*prune=*/true);
  const auto got = algorithms::tadpole(prob, k, dc, /*prune=*/true);
  REQUIRE(got.labels == expected.labels);
  REQUIRE(got.medoid_indices == expected.medoid_indices);
}

// 2 % of the 15 sampled distances of six series is the smallest, which no pair is strictly closer than: every density
// was 0 and the centres series 0 and 1, both of the first group.
TEST_CASE("TADPole: the automatic dc gives small data neighbours", "[tadpole][dc]")
{
  std::vector<std::vector<data_t>> v;
  for (const double level : { 0.0, 0.1, 0.3, 10.0, 10.15, 10.35 }) v.emplace_back(4, level);
  Problem prob("small");
  prob.set_data(Data(std::move(v), std::vector<std::string>{ "a", "b", "c", "d", "e", "f" }));
  const auto res = algorithms::tadpole(prob, 2, -1.0);
  CHECK(res.labels == std::vector<index_t>{ res.labels[0], res.labels[0], res.labels[0],
                                            res.labels[3], res.labels[3], res.labels[3] });
  CHECK(res.labels[0] != res.labels[3]);

  // Ten distances, six of them the smallest (2): the index for five series, 4, falls on it, so the next larger is taken.
  Problem tied("tied");
  tied.set_data(Data(std::vector<std::vector<data_t>>{ { 0, 0 }, { 1, 1 }, { 2, 0 }, { 1, -1 }, { 10, 0 } },
                     std::vector<std::string>{ "a", "b", "c", "d", "far" }, 2));
  CHECK(algorithms::tadpole_auto_dc(tied) == 8.0);
}

TEST_CASE("TADPole: a given dc that leaves every series without a neighbour is refused", "[tadpole][dc]")
{
  // One time step of two features: every pair is at L1 distance 2, so no series has a neighbour closer than 2.
  Problem prob("equidistant");
  prob.set_data(Data(std::vector<std::vector<data_t>>{ { 0, 0 }, { 1, 1 }, { 2, 0 } },
                     std::vector<std::string>{ "a", "b", "c" }, 2));
  REQUIRE_THROWS_MATCHES(algorithms::tadpole(prob, 2, 2.0), InvalidInput,
                         MessageMatches(StartsWith("tadpole: no series has a neighbour closer than dc = 2,")));
  CHECK_NOTHROW(algorithms::tadpole(prob, 1, 2.0)); // no centre to choose
  CHECK_NOTHROW(algorithms::tadpole(prob, 3, 2.0));
  CHECK_NOTHROW(algorithms::tadpole(prob, 2, -1.0)); // the automatic dc never refuses
  prob.set_method(Method::TADPole);
  prob.set_n_clusters(2);
  CHECK_NOTHROW(prob.cluster()); // which is what a Problem passes on by default
  for (const double dc : { 0.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity() }) {
    CAPTURE(dc);
    CHECK_THROWS_AS(algorithms::tadpole(prob, 2, dc), InvalidInput);
    CHECK_THROWS_AS(prob.set_tadpole_dc(dc), InvalidInput);
  }
}

// A pair at exactly dc is not a neighbour. Its diagonal upper bound can round below the DTW distance, so the pruned
// route counted it when it took the bound at face value.
TEST_CASE("TADPole: at a dc equal to a pair's distance, pruned and unpruned runs agree", "[tadpole][admissible][dc]")
{
  constexpr std::size_t n = 20, len = 24;
  const auto make = [] {
    std::vector<std::vector<data_t>> v(n, std::vector<data_t>(len));
    std::vector<std::string> names(n);
    for (std::size_t i = 0; i < n; ++i) {
      names[i] = "s" + std::to_string(i);
      for (std::size_t t = 0; t < len; ++t)
        v[i][t] = std::sin(0.7 * double(t)) + 0.1 * double(i % 5) + 0.001 * std::sin(12.9898 * double(i) + 78.233 * double(t));
    }
    Problem prob("tie");
    prob.set_data(Data(std::move(v), std::move(names)));
    return prob;
  };
  Problem exact = make();
  exact.fill_distance_matrix();
  double smallest = std::numeric_limits<double>::max();
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i + 1; j < n; ++j) smallest = std::min(smallest, exact.dist_by_ind(i, j));
  Problem pa = make(), pb = make();
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i + 1; j < n; ++j) {
      const double dc = exact.dist_by_ind(i, j);
      if (dc <= smallest) continue; // no neighbour at all: refused
      CAPTURE(i, j, dc);
      const auto pruned = algorithms::tadpole(pa, 3, dc, /*prune=*/true);
      const auto brute = algorithms::tadpole(pb, 3, dc, /*prune=*/false);
      CHECK(pruned.labels == brute.labels);
      CHECK(pruned.medoid_indices == brute.medoid_indices);
    }
}
