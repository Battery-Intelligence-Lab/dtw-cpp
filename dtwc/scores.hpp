/**
 * @file scores.hpp
 * @brief Internal and external clustering validity scores.
 *
 * @date 06 Nov 2022
 * @author Volkan Kumtepeli
 * @author Becky Perriment
 */

#pragma once

#include "base/settings.hpp" // index_t

#include <string_view>
#include <vector>

namespace dtwc {
class Problem;
namespace scores {
  /// Compute per-point silhouette scores in [-1, 1] for a clustered @p prob (Rousseeuw 1987, https://doi.org/10.1016/0377-0427(87)90125-7).
  /// @throws InvalidInput if not clustered; UndefinedScore if fewer than 2 non-empty clusters exist.
  std::vector<double> silhouette(Problem &prob);
  /// Compute the Davies-Bouldin index (Davies & Bouldin 1979, https://doi.org/10.1109/TPAMI.1979.4766909; lower is better).
  /// @throws InvalidInput if not clustered; UndefinedScore if fewer than 2 non-empty clusters exist.
  double davies_bouldin(Problem &prob);

  /// Compute the Dunn index (Dunn 1974, https://doi.org/10.1080/01969727408546059; higher is better).
  /// +inf when the intra-cluster diameter is zero and the clusters are separated; 0 when the min inter-cluster distance is zero too (0/0).
  /// @throws InvalidInput if not clustered; UndefinedScore if fewer than 2 non-empty clusters exist.
  double dunn(Problem &prob);
  /// Compute total within-cluster inertia / total deviation TD (Kaufman & Rousseeuw 1990).
  /// @throws InvalidInput if @p prob has not been clustered.
  double inertia(Problem &prob);
  /// Compute the medoid-adapted Calinski-Harabasz index (Calinski & Harabasz 1974, https://doi.org/10.1080/03610927408827101; higher is better).
  /// +inf when the within-cluster scatter is zero and the clusters are distinct; 0 when every cluster coincides (0/0).
  /// @throws InvalidInput if not clustered or N <= k; UndefinedScore if fewer than 2 non-empty clusters exist.
  double calinski_harabasz(Problem &prob);

  /// The score `name` names, ASCII case aside: silhouette (the mean over the
  /// series), davies_bouldin, dunn, calinski_harabasz or inertia.
  /// @throws InvalidInput for any other name.
  double score(Problem &prob, std::string_view name);

  /// Compute the Adjusted Rand Index (Hubert & Arabie 1985, https://doi.org/10.1007/BF01908075; 1.0 = exact match).
  /// @throws InvalidInput if @p labels_true and @p labels_pred have different sizes.
  double adjusted_rand(const std::vector<index_t> &labels_true,
                       const std::vector<index_t> &labels_pred);
  /// Compute arithmetic-mean Normalized Mutual Information in [0, 1] (Vinh, Epps, & Bailey 2010, JMLR 11:2837-2854).
  /// @throws InvalidInput if @p labels_true and @p labels_pred have different sizes.
  double normalized_mutual_info(const std::vector<index_t> &labels_true,
                                const std::vector<index_t> &labels_pred);

} // namespace scores

} // namespace dtwc
