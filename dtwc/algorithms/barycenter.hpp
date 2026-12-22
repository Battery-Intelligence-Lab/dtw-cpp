/**
 * @file barycenter.hpp
 * @brief DTW barycenters and barycentric k-means clustering.
 *
 * @author Volkan Kumtepeli
 * @date 10 Jul 2026
 */

#pragma once

#include "../core/clustering_result.hpp"
#include "../base/settings.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace dtwc {
class Problem;

namespace algorithms {

/// Optimization algorithm used to compute a DTW barycenter.
enum class BarycenterMethod {
  SSG,      ///< Stochastic subgradient averaging (default; Schultz & Jain 2018, https://doi.org/10.1016/j.patcog.2017.08.012).
  DBA,      ///< Classic majorize-minimize DTW Barycenter Averaging (Petitjean et al. 2011, https://doi.org/10.1016/j.patcog.2010.09.013).
  SoftDTW   ///< Gradient descent on squared-cost soft-DTW (Cuturi & Blondel 2017, PMLR 70:894-903).
};

/// Parameters controlling single-barycenter optimization in dtw_barycenter().
struct BarycenterOptions {
  BarycenterMethod method = BarycenterMethod::SSG; ///< Barycenter averaging algorithm.
  int max_iter = 50;                               ///< Maximum optimization iterations.
  /// Initial SSG/soft-DTW step; SSG caps it at the selected path's inverse
  /// Lipschitz constant.
  double learning_rate = 0.2;
  /// SSG: the step of update t is learning_rate / (1 + decay * t), one update per series;
  /// Soft-DTW: an iteration starts from the step last accepted (1.25 times it, up to learning_rate, where no halving
  /// was needed) divided by (1 + decay), so a run of unhalved steps shrinks only for decay > 0.25.
  double learning_rate_decay = 0.01;
  double gamma = 1.0;                              ///< Soft-DTW smoothing parameter (> 0).
  double tolerance = 1e-6;                         ///< Relative convergence tolerance.
  std::uint64_t random_seed = settings::DEFAULT_RANDOM_SEED; ///< RNG seed for SSG sampling order.
};

/// Parameters controlling barycentric k-means clustering in barycenter_kmeans().
struct BarycenterClusteringOptions {
  index_t n_clusters = 3; ///< Number of clusters (k).
  int max_iter = 50;      ///< Lloyd iterations (Lloyd 1982; assign, then update each centre).
  /// -1 keeps each initial centre's length. A length far below the series' can leave a
  /// cluster empty; the run then ends at max_iter with converged = false.
  int target_length = -1;
  /// Each centre update, as dtw_barycenter() takes it, but at 30 iterations (a
  /// BarycenterOptions assigned whole brings its own 50). Its tolerance also
  /// stops the Lloyd loop, and its random_seed also seeds the k-means++ draw
  /// (Arthur & Vassilvitskii 2007).
  BarycenterOptions barycenter{ .max_iter = 30 };
};

/** Barycentric clustering has sequence-valued centres, not medoid indices. */
struct BarycenterClusteringResult {
  std::vector<index_t> labels;
  std::vector<std::vector<data_t>> barycenters;
  double total_cost = 0.0; ///< Hard squared-DTW inertia for comparability.
  int iterations = 0;
  bool converged = false;
};

namespace detail {

/** Internal soft-DTW primitive shared by the optimizer and numerical tests. */
struct SoftDtwValueGradient {
  double value = 0.0;
  std::vector<data_t> gradient;
};

[[nodiscard]] SoftDtwValueGradient soft_dtw_squared_value_gradient(
  std::span<const data_t> x, std::span<const data_t> y, double gamma);

} // namespace detail

/**
 * Compute one barycenter from the selected series in a Problem.
 *
 * The implemented objectives use Standard, unbanded DTW with squared local
 * costs. A Problem configured with another DTW variant or a finite band is
 * rejected rather than silently ignored.
 */
std::vector<data_t> dtw_barycenter(const Problem& prob,
                                   const std::vector<index_t>& series_indices,
                                   std::size_t target_length,
                                   const BarycenterOptions& options = {});

/**
 * Lloyd-style clustering whose centres are DTW barycenters.
 *
 * The Problem configuration restrictions are the same as for
 * dtw_barycenter().
 */
BarycenterClusteringResult barycenter_kmeans(
  const Problem& prob, const BarycenterClusteringOptions& options = {});

} // namespace algorithms
} // namespace dtwc
