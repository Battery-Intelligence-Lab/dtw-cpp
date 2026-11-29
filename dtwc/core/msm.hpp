/**
 * @file msm.hpp
 * @brief Move-Split-Merge (MSM) elastic distance — standalone O(n·m) DP kernel.
 *
 * @details MSM (Stefan, Athitsos, & Das, IEEE TKDE 25(6):1425-1438, 2013;
 *          https://doi.org/10.1109/TKDE.2012.88) is an elastic distance
 *          that, unlike DTW, is a true metric and whose edit operations have a
 *          cost invariant to the absolute values being matched. In the
 *          KAIS clustering evaluation (Holder, Middlehurst, & Bagnall, KAIS 66:765-809,
 *          2024; https://doi.org/10.1007/s10115-023-01952-0) MSM was
 *          the single best-performing distance for k-medoids clustering, where
 *          DTW is barely better than Euclidean — hence a quality lever, not a
 *          speed one.
 *
 *          Recurrence (matches aeon 1.5.0 `msm_distance`, univariate,
 *          independent, window=None, default c=1.0):
 *
 *            C(new, a, b) = c                             if a≤new≤b or a≥new≥b
 *                         = c + min(|new−a|, |new−b|)     otherwise
 *
 *            M[0][0] = |x₀−y₀|
 *            M[i][0] = M[i−1][0] + C(xᵢ, xᵢ₋₁, y₀)
 *            M[0][j] = M[0][j−1] + C(yⱼ, x₀, yⱼ₋₁)
 *            M[i][j] = min( M[i−1][j−1] + |xᵢ−yⱼ|,
 *                           M[i−1][j]   + C(xᵢ, xᵢ₋₁, yⱼ),
 *                           M[i][j−1]   + C(yⱼ, xᵢ, yⱼ₋₁) )
 *
 *          MSM is symmetric (a metric), so we orient n_short ≤ n_long and keep
 *          a rolling buffer of the shorter axis — O(min(n,m)) scratch, which
 *          matters for the long-series target (a full O(n·m) matrix would be
 *          hundreds of MB per thread at n≈8k).
 *
 *          Scope: univariate, unbanded (`band == -1`); `Problem` ignores
 *          positive `band` settings when `DTWVariant::MSM` is selected.
 *
 * @author Volkan Kumtepeli
 * @date 08 Jul 2026
 */

#pragma once

#include "../base/settings.hpp"
#include "dtw_kernel.hpp" // orient
#include "series.hpp"     // SeriesPair

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace dtwc::core {

/// MSM split/merge cost: inserting `nv` between neighbours `a` and `b`.
template <typename T>
inline T msm_cost(T nv, T a, T b, T c) noexcept
{
  return c + std::max(std::max(std::min(a, b) - nv, nv - std::max(a, b)), T(0));
}

namespace detail {

  /// msm_distance's two rolling rows, one pair a T: reached here so that core::release_thread_scratch() can empty them
  /// (detail::dispatch_scratch, core/dtw_dispatch.cpp); two thread_locals returned as references, as detail::lanes_bufs (dtw_kernel.hpp) says why.
  template <typename T>
  std::pair<std::vector<T> &, std::vector<T> &> msm_rows()
  {
    thread_local std::vector<T> prev_buf, curr_buf;
    return { prev_buf, curr_buf };
  }

} // namespace detail

/// MSM distance (pointer + length). Univariate, unbanded, exact; c > 0, unchecked.
template <typename T = dtwc::settings::default_data_t>
T msm_distance(const T *x, std::size_t nx, const T *y, std::size_t ny, T c = T(1))
{
  constexpr T maxValue = std::numeric_limits<T>::max();
  if (nx == 0 || ny == 0) return maxValue;
  if (x == y && nx == ny) return T(0);

  // The rolling buffer spans the shorter series (MSM is symmetric).
  const T *a = x, *b = y;
  std::size_t na = nx, nb = ny;
  orient(b, nb, a, na); // a = long (rows), b = short (cols); a tie keeps a = x

  auto [prev_buf, curr_buf] = detail::msm_rows<T>();
  if (prev_buf.size() < nb) prev_buf.resize(nb);
  if (curr_buf.size() < nb) curr_buf.resize(nb);
  T *prev = prev_buf.data();
  T *curr = curr_buf.data();

  // Row i = 0.
  curr[0] = std::abs(a[0] - b[0]);
  for (std::size_t j = 1; j < nb; ++j)
    curr[j] = curr[j - 1] + msm_cost<T>(b[j], a[0], b[j - 1], c);

  // Rows i = 1 .. na-1.
  for (std::size_t i = 1; i < na; ++i) {
    std::swap(prev, curr);
    T left = prev[0] + msm_cost<T>(a[i], a[i - 1], b[0], c); // M[i][j-1], carried
    curr[0] = left;
    for (std::size_t j = 1; j < nb; ++j) {
      const T move = prev[j - 1] + std::abs(a[i] - b[j]);
      const T del_a = prev[j] + msm_cost<T>(a[i], a[i - 1], b[j], c);
      const T del_b = left + msm_cost<T>(b[j], a[i], b[j - 1], c);
      left = std::min(std::min(move, del_a), del_b); // std::min({...}) is a call on the MSVC STL
      curr[j] = left;
    }
  }
  return curr[nb - 1];
}

/// MSM distance of two series (SeriesPair: a std::vector, std::span, std::array or C array of float or double).
template <typename X, typename Y>
  requires SeriesPair<X, Y>
series_value_t<X> msm_distance(const X &x, const Y &y, series_value_t<X> c = 1)
{
  using T = series_value_t<X>;
  const std::span<const T> xs{ x }, ys{ y };
  return msm_distance<T>(xs.data(), xs.size(), ys.data(), ys.size(), c);
}

} // namespace dtwc::core
