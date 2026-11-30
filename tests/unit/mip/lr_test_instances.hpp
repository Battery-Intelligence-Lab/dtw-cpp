/**
 * @file lr_test_instances.hpp
 * @brief Brute-force p-median oracle and instance generators shared by the LR-core tests.
 *
 * @author Volkan Kumtepeli
 * @date 30 Nov 2026
 */

#pragma once

#include <dtwc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace lr_test {

using dtwc::index_t;

inline constexpr double kInf = std::numeric_limits<double>::infinity();

struct OracleResult
{
  double cost = kInf;
  std::vector<index_t> medoids;
};

/// Exact p-median optimum by enumerating every C(N,k) medoid subset (N ≤ 14).
inline OracleResult brute_force_pmedian(const std::vector<double> &D, int N, int k)
{
  std::vector<index_t> comb(static_cast<std::size_t>(k));
  std::iota(comb.begin(), comb.end(), 0);

  auto eval = [&](const std::vector<index_t> &S) {
    double c = 0.0;
    for (int j = 0; j < N; ++j) {
      double best = kInf;
      for (index_t s : S) best = std::min(best, D[static_cast<std::size_t>(s) * N + j]);
      c += best;
    }
    return c;
  };

  OracleResult r;
  while (true) {
    const double c = eval(comb);
    if (c < r.cost) {
      r.cost = c;
      r.medoids = comb;
    }
    int i = k - 1;
    while (i >= 0 && comb[static_cast<std::size_t>(i)] == N - k + i) --i;
    if (i < 0) break;
    ++comb[static_cast<std::size_t>(i)];
    for (int j = i + 1; j < k; ++j)
      comb[static_cast<std::size_t>(j)] = comb[static_cast<std::size_t>(j - 1)] + 1;
  }
  return r;
}

/// 1-D positions for a well-separated clustered instance (n_blocks clusters,
/// centres 100 apart, small unique jitter → non-degenerate, no exact ties).
inline std::vector<double> clustered_positions(int N, int n_blocks, unsigned seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> jitter(-1.0, 1.0);
  std::vector<double> pos(static_cast<std::size_t>(N));
  for (int i = 0; i < N; ++i) {
    const int block = i % n_blocks;
    pos[static_cast<std::size_t>(i)] = 100.0 * block + jitter(rng) + 1e-3 * i; // unique
  }
  return pos;
}

inline std::vector<double> D_from_positions(const std::vector<double> &pos)
{
  const int N = static_cast<int>(pos.size());
  std::vector<double> D(static_cast<std::size_t>(N) * N, 0.0);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j)
      D[static_cast<std::size_t>(i) * N + j] = std::abs(pos[static_cast<std::size_t>(i)]
                                                        - pos[static_cast<std::size_t>(j)]);
  return D;
}

/// Adversarial regime: symmetric non-metric D, values in (0,1), zero diagonal,
/// unique off-diagonal entries (no ties → non-degenerate).
inline std::vector<double> uniform_D(int N, unsigned seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(0.05, 1.0);
  std::vector<double> D(static_cast<std::size_t>(N) * N, 0.0);
  for (int i = 0; i < N; ++i)
    for (int j = i + 1; j < N; ++j) {
      const double v = u(rng);
      D[static_cast<std::size_t>(i) * N + j] = v;
      D[static_cast<std::size_t>(j) * N + i] = v;
    }
  return D;
}

} // namespace lr_test
