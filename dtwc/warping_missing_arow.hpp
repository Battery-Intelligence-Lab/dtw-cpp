/**
 * @file warping_missing_arow.hpp
 * @brief DTW-AROW: DTW between time series with missing values (NaN).
 *
 * @details DTW-AROW (Additional Restrictions On Warping) of Yurtman, Soenen, Meert & Blockeel (2023),
 * "Estimating Dynamic Time Warping Distance Between Time Series with Missing Data", ECML PKDD 2023,
 * LNCS 14173, 221-237, https://doi.org/10.1007/978-3-031-43424-2_14, Eqs. (2) and (5) to (7):
 *
 *   C(0,0) = c(0,0)
 *   C(i,j) = c(i,j) + min( C(i-1,j-1),
 *                          C(i-1,j)  if none of x[i-1], x[i], y[j] is missing,
 *                          C(i,j-1)  if none of x[i], y[j-1], y[j] is missing )
 *
 * with c(i,j) = 0 where x[i] or y[j] is missing: a step that starts or ends at a missing sample is
 * diagonal, so a gap is matched with as many samples of the other series. The path sum is scaled by
 * (nx + ny) / (observed samples of x and y), for the cost the missing samples could not add.
 *
 * As everywhere in this library the result is the path sum: the paper takes the square root of the
 * scaled sum of squares. A multivariate sample is missing if any of its channels is NaN, as in the
 * authors' code (https://github.com/aras-y/DTW_with_missing_values).
 *
 * Series of equal length always have a path, the diagonal. Series of different lengths may have
 * none, when their gaps leave no room for the other steps.
 *
 * Unchecked per-pair layer (see warping.hpp): ±inf is not rejected here;
 * dtwc::distance::arow is the checked entry point.
 *
 * @author Volkan Kumtepeli
 * @date 02 Apr 2026
 */

#pragma once

#include "base/missing_utils.hpp" // has_missing
#include "base/settings.hpp"
#include "core/dtw_cost.hpp"      // SpanL1Cost, SpanMVL1Cost, ...: NaN where a sample is missing
#include "core/dtw_kernel.hpp"    // dtw_band_bounds, orient, linear_short_buf
#include "core/dtw_options.hpp"   // core::MetricType
#include "core/series.hpp"        // core::SeriesPair

#include <algorithm>   // std::min
#include <cmath>       // std::isnan
#include <cstddef>     // size_t
#include <limits>
#include <span>
#include <vector>

namespace dtwc {

namespace detail {

  /// The recurrence above over `cost`, which is NaN where either sample is missing. x is the shorter
  /// series (core::orient); the rolling column runs along it. max() where no path exists.
  template <typename T, typename Cost>
  T arow_distance(const T *x, std::size_t nx, const T *y, std::size_t ny, std::size_t ndim, int band, Cost cost)
  {
    constexpr T unreachable = std::numeric_limits<T>::infinity();
    if (nx == 0 || ny == 0 || (band >= 0 && ny - nx > static_cast<std::size_t>(band)))
      return std::numeric_limits<T>::max();

    const auto missing_sample = [ndim](const T *series, std::size_t step) {
      return has_missing(std::span<const T>(series + step * ndim, ndim));
    };
    std::size_t observed = 0;
    for (std::size_t i = 0; i < nx; ++i) observed += !missing_sample(x, i);

    std::vector<T> &column = core::detail::linear_short_buf<T>(); // C(., j-1), overwritten by C(., j)
    column.assign(nx, unreachable);
    bool before_missing = false; // y[j-1]
    for (std::size_t j = 0; j < ny; ++j) {
      const auto [low, high] = core::dtw_band_bounds(band, j, nx);
      T diagonal = low > 0 ? column[low - 1] : j == 0 ? T(0) : unreachable; // C(i-1, j-1); 0 starts the path
      T below = unreachable;                                                // C(i-1, j)
      bool below_missing = true;                                            // x[i-1] or y[j]
      for (std::size_t i = low; i < high; ++i) {
        const T before = column[i]; // C(i, j-1)
        const T c = cost(i, j);
        const bool missing = std::isnan(c);
        T best = diagonal;
        if (!missing) {
          if (!before_missing) best = std::min(best, before);
          if (!below_missing) best = std::min(best, below);
          best += c;
        }
        diagonal = before;
        column[i] = below = best;
        below_missing = missing;
      }
      before_missing = missing_sample(y, j);
      observed += !before_missing;
    }

    const T path = column[nx - 1];
    // Equal lengths always have the diagonal: an infinite sum has overflowed there, and stays infinite as in the other kernels.
    if (path == unreachable) return nx == ny ? path : std::numeric_limits<T>::max();
    if (observed == nx + ny) return path; // standard DTW, to the last bit: a factor of 1 may round under our FP flags
    return observed == 0 ? T(0) : path * (static_cast<T>(nx + ny) / static_cast<T>(observed));
  }

} // namespace detail

// =========================================================================
//  Public API — DTW-AROW
// =========================================================================

/// Multivariate DTW-AROW on interleaved series of nx and ny steps of ndim >= 1 channels: a step with a
/// NaN in any channel is missing. ndim = 1 is dtwAROW_banded, whose comment gives the result.
template <typename T>
T dtwAROW_banded_mv(const T *x, std::size_t nx, const T *y, std::size_t ny, std::size_t ndim,
                    int band = settings::DEFAULT_BAND, core::MetricType metric = core::MetricType::L1)
{
  core::orient(x, nx, y, ny);
  if (ndim == 1 && metric == core::MetricType::SquaredL2)
    return detail::arow_distance(x, nx, y, ny, ndim, band, core::SpanSquaredL2Cost<T>{ x, y });
  if (ndim == 1) // a univariate L2 cost is L1
    return detail::arow_distance(x, nx, y, ny, ndim, band, core::SpanL1Cost<T>{ x, y });
  if (metric == core::MetricType::SquaredL2)
    return detail::arow_distance(x, nx, y, ny, ndim, band, core::SpanMVSquaredL2Cost<T>{ x, y, ndim });
  if (metric == core::MetricType::L2)
    return detail::arow_distance(x, nx, y, ny, ndim, band, core::SpanMVL2Cost<T>{ x, y, ndim });
  return detail::arow_distance(x, nx, y, ny, ndim, band, core::SpanMVL1Cost<T>{ x, y, ndim });
}

/**
 * @brief Computes the DTW-AROW distance (the file comment gives the recurrence).
 *
 * @tparam X First series type: contiguous range of float or double (core::SeriesPair),
 *           which may contain NaN for missing values.
 * @tparam Y Second series type: contiguous range of the same element type as @p X (core::SeriesPair).
 * @param x First series.
 * @param y Second series.
 * @param band Sakoe-Chiba half-width |i-j| <= band in samples (-1, the default: unconstrained).
 * @param metric Pointwise distance metric (default: L1).
 * @return The distance, 0 where a path exists but neither series has an observed value;
 *         `numeric_limits<T>::max()` where no path exists: an empty series, a band narrower than the
 *         length difference, or gaps that leave series of different lengths none.
 */
template <typename X, typename Y>
  requires core::SeriesPair<X, Y>
core::series_value_t<X> dtwAROW_banded(const X &x, const Y &y, int band = settings::DEFAULT_BAND,
                                       core::MetricType metric = core::MetricType::L1)
{
  using T = core::series_value_t<X>;
  const std::span<const T> xs{ x }, ys{ y };
  return dtwAROW_banded_mv<T>(xs.data(), xs.size(), ys.data(), ys.size(), 1, band, metric);
}

} // namespace dtwc
