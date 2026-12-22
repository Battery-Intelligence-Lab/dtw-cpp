/**
 * @file warping.hpp
 * @brief Time warping functions.
 *
 * @details This file contains functions for dynamic time warping (Sakoe & Chiba 1978,
 * IEEE TASSP 26(1):43-49, https://doi.org/10.1109/TASSP.1978.1163055), which compares
 * two temporal sequences that may vary in time or speed. The banded
 * functions take a Sakoe-Chiba band (`|i - j| <= band`), and a negative one (the default)
 * is the full, unconstrained DTW. A univariate series is any contiguous range of float or double
 * (core::SeriesPair): a std::vector, a std::span, a std::array or a C array.
 *
 * Each public function accepts an optional core::MetricType parameter (default L1),
 * which picks the Cost functor (core/dtw_cost.hpp) once, outside the kernel;
 * core::run_dtw is the per-pair entry every wrapper shares (empty input, a
 * series against itself, the orientation, the band).
 *
 * Unchecked input. These wrappers, those in warping_*.hpp, soft_dtw() and
 * core::msm_distance / twe_distance are the per-pair layer: the matrix fill
 * calls them once per pair, so they check neither their input nor their
 * parameters. They require finite values (the missing-data wrappers in
 * warping_missing*.hpp also take NaN, as a missing value) and parameters in
 * their domains; anything else comes back as NaN, as the unreachable max() or
 * as an ordinary-looking number, so a caller must check first — once per call
 * or once per fill, never per pair. The checked boundary is dtwc::distance::*
 * (distance.hpp) and soft_dtw_gradient(): each checks its configuration with
 * core::validate and runs detail::require_finite() below once per call.
 * The Python and MATLAB single-pair distance functions call that boundary.
 *
 * @author Volkan Kumtepeli
 * @author Becky Perriment
 * @date 08 Dec 2022
 */

#pragma once

#include "base/error.hpp"              // for InvalidInput
#include "base/missing_utils.hpp"      // for all_missing
#include "base/settings.hpp"           // for DEFAULT_BAND
#include "core/dtw_options.hpp"    // for core::MetricType
#include "core/dtw_kernel.hpp"     // unified DTW kernels, orient, run_dtw
#include "core/dtw_cost.hpp"       // Span*Cost functors
#include "core/series.hpp"         // core::SeriesPair, core::series_value_t

#include <cstdint>   // for uint32_t, uint64_t
#include <cstdlib>   // for abs, size_t
#include <algorithm> // for min, max
#include <cmath>     // for isfinite, isnan, abs
#include <limits>    // for numeric_limits
#include <stdexcept> // for logic_error
#include <type_traits> // for conditional_t
#include <vector>    // for vector
#include <span>      // for span
#include <string>    // for string, to_string
#include <string_view>

namespace dtwc {

namespace detail {

/// The checked boundary's input test (see the file comment): throws
/// InvalidInput at the first value of `series` that no distance is defined for,
/// naming the series, the position and the fix. NaN passes only when
/// `nan_is_missing` (the missing-data distances); ±inf never does. O(n): run
/// once per public call, never per cell, nor per pair of a fill.
template <typename data_t>
void require_finite(std::span<const data_t> series, std::string_view name,
                    std::string_view where, bool nan_is_missing = false)
{
  for (std::size_t i = 0; i < series.size(); ++i) {
    const data_t value = series[i];
    if (std::isfinite(value) || (nan_is_missing && std::isnan(value))) continue;

    std::string message(where);
    message += ": ";
    message += name;
    message += "[" + std::to_string(i) + "] is ";
    if (std::isnan(value)) {
      message += "NaN. NaN is a missing value only to the missing-data distances "
                 "(missing, arow, or a ZeroCost, AROW or Interpolate missing "
                 "strategy): use one of those, or remove it.";
    } else {
      message += value > 0 ? "+inf" : "-inf";
      message += ". Distances are defined on finite values only: replace or "
                 "remove it (NaN marks a missing value for the missing-data "
                 "distances).";
    }
    throw InvalidInput(message);
  }
}

/// require_finite()'s test with no branch per value: true when every value of `series` is one a distance takes
/// (finite; NaN too when `nan_is_missing`). !(|v| <= max) holds for NaN and ±inf, |v| > max for ±inf only. No early
/// exit and no call (std::isfinite may be one in the MSVC STL), so the loop vectorises; require_finite() then names the
/// value. The accumulator is as wide as a value: GCC 13 vectorises neither a bool one nor, without shuffles, a narrower.
template <typename data_t>
bool all_usable(std::span<const data_t> series, bool nan_is_missing)
{
  using Bits = std::conditional_t<sizeof(data_t) == 8, std::uint64_t, std::uint32_t>;
  constexpr data_t max = std::numeric_limits<data_t>::max();
  Bits refused = 0;
  if (nan_is_missing)
    for (const data_t value : series) refused |= static_cast<Bits>(std::abs(value) > max);
  else
    for (const data_t value : series) refused |= static_cast<Bits>(!(std::abs(value) <= max));
  return refused == 0;
}

/// require_finite() on a series all_usable() refused: its InvalidInput, or std::logic_error should the two disagree.
template <typename data_t>
[[noreturn]] void refuse_unusable(std::span<const data_t> series, std::string_view name, std::string_view where,
                                  bool nan_is_missing)
{
  require_finite(series, name, where, nan_is_missing);
  throw std::logic_error(std::string(where) + ": all_usable() refused " + std::string(name)
                         + ", which require_finite() takes.");
}

enum class SeriesVerdict : unsigned char
{
  Usable,
  EntirelyNaN,
  Refused
};

template <typename data_t>
inline SeriesVerdict series_verdict(std::span<const data_t> values, core::MissingStrategy missing, std::size_t ndim)
{
  const bool nan_is_missing = (missing != core::MissingStrategy::Error);
  if (!all_usable(values, nan_is_missing)) return SeriesVerdict::Refused;
  // No strategy has a distance to a series with no observed value: ZeroCost's and AROW's is 0 to every other. A NaN in
  // one channel makes the whole time step missing to AROW, so one dead channel is enough there.
  const bool unobserved = missing == core::MissingStrategy::AROW ? every_step_missing(values, ndim) : all_missing(values);
  if (nan_is_missing && unobserved) return SeriesVerdict::EntirelyNaN;
  return SeriesVerdict::Usable;
}

template <typename DataLike>
inline SeriesVerdict series_verdict(const DataLike &data, std::size_t i, core::MissingStrategy missing)
{
  return data.is_f32() ? series_verdict(data.series_f32(i), missing, data.ndim)
                       : series_verdict(data.series(i), missing, data.ndim);
}

template <typename DataLike>
[[noreturn]] inline void refuse_series_unusable(const DataLike &data, std::size_t i, std::string_view name,
                                                std::string_view where, bool nan_is_missing)
{
  if (data.is_f32()) refuse_unusable(data.series_f32(i), name, where, nan_is_missing);
  refuse_unusable(data.series(i), name, where, nan_is_missing);
}

/// Both series of a pair, x first. Neither may be empty: an empty series has no
/// warping path, which the kernels return as max(), a finite number.
template <typename data_t>
void require_finite(std::span<const data_t> x, std::span<const data_t> y,
                    std::string_view where, bool nan_is_missing = false)
{
  if (x.empty() || y.empty())
    throw InvalidInput(std::string(where) + ": " + (x.empty() ? "x" : "y")
                       + " is empty; every series needs at least one value.");
  require_finite(x, "x", where, nan_is_missing);
  require_finite(y, "y", where, nan_is_missing);
}

} // namespace detail

// =========================================================================
//  Public API — univariate
// =========================================================================

/**
 * @brief Computes the banded DTW distance of two series.
 *
 * @details Uses the canonical fixed Sakoe-Chiba window `|i-j| <= band`.
 *          A non-negative band narrower than `|nx-ny|` contains no endpoint-
 *          preserving path. A negative band, the default, requests
 *          unconstrained DTW.
 *
 * @tparam X First series type: contiguous range of float or double (core::SeriesPair),
 *           e.g. std::vector, std::span, std::array, or C array. Their element type
 *           is the type of the distance. A pointer and length pass as
 *           `std::span<const T>(pointer, length)`.
 * @tparam Y Second series type: contiguous range of the same element type as @p X (core::SeriesPair).
 * @param x First series.
 * @param y Second series.
 * @param band Fixed diagonal half-width in samples; negative means
 *             unconstrained.
 * @param early_abandon Threshold for early abandon; negative disables.
 * @param metric Pointwise distance metric (default: L1).
 * @return The dynamic time warping distance, or
 *         `numeric_limits<T>::max()` for empty input, an infeasible
 *         window, or early abandonment. These cases share the finite sentinel.
 */
template <typename X, typename Y>
  requires core::SeriesPair<X, Y>
core::series_value_t<X> dtwBanded(const X &x, const Y &y, int band = settings::DEFAULT_BAND,
                                  core::series_value_t<X> early_abandon = -1,
                                  core::MetricType metric = core::MetricType::L1)
{
  using value_t = core::series_value_t<X>;
  const std::span<const value_t> xs{ x }, ys{ y };
  // A univariate L2 cost is L1: sqrt((a-b)^2) == |a-b|.
  if (metric == core::MetricType::SquaredL2)
    return core::run_dtw<core::SpanSquaredL2Cost>(xs.data(), xs.size(), ys.data(), ys.size(), band,
                                                  core::StandardCell{}, early_abandon);
  return core::run_dtw<core::SpanL1Cost>(xs.data(), xs.size(), ys.data(), ys.size(), band, core::StandardCell{},
                                         early_abandon);
}

// =========================================================================
//  Public API — multivariate (interleaved layout: [t0_f0, t0_f1, ..., t1_f0, ...])
// =========================================================================

/**
 * @brief Banded dependent multivariate DTW (DTW_D; Shokoohi-Yekta et al., DMKD 2017,
 *        https://doi.org/10.1007/s10618-016-0455-0).
 *
 * @details For ndim==1 delegates to the scalar dtwBanded. For ndim>1 the cost
 *          of a cell sums over the channels (SpanMV*Cost, pointer-stride
 *          indexing); L2 is the Euclidean norm over them.
 *          The fixed window is `|i-j| <= band`; a non-negative band narrower
 *          than `|nx_steps-ny_steps|` admits no endpoint-preserving path.
 *          Input layout is interleaved: x[t * ndim + d] is feature d at timestep t.
 *
 * @tparam data_t Data type of the elements.
 * @param x       Pointer to first series (interleaved).
 * @param nx_steps Number of timesteps in x.
 * @param y       Pointer to second series (interleaved).
 * @param ny_steps Number of timesteps in y.
 * @param ndim    Number of features per timestep.
 * @param band    Fixed Sakoe-Chiba diagonal half-width in timesteps; negative
 *                means unconstrained.
 * @param early_abandon Threshold for early abandon; negative disables.
 * @param metric  Pointwise distance metric (default: L1).
 * @return The dynamic time warping distance, or
 *         `numeric_limits<data_t>::max()` for empty input, an infeasible
 *         window, or early abandonment. These cases share the finite sentinel.
 */
template <typename data_t = dtwc::settings::default_data_t>
data_t dtwBanded_mv(const data_t* x, size_t nx_steps, const data_t* y, size_t ny_steps,
                    size_t ndim, int band = settings::DEFAULT_BAND,
                    data_t early_abandon = -1,
                    core::MetricType metric = core::MetricType::L1)
{
  if (ndim == 1)
    return dtwBanded(std::span<const data_t>(x, nx_steps), std::span<const data_t>(y, ny_steps), band,
                     early_abandon, metric);
  if (metric == core::MetricType::SquaredL2)
    return core::run_dtw<core::SpanMVSquaredL2Cost>(x, nx_steps, y, ny_steps, band, core::StandardCell{},
                                                    early_abandon, ndim);
  if (metric == core::MetricType::L2)
    return core::run_dtw<core::SpanMVL2Cost>(x, nx_steps, y, ny_steps, band, core::StandardCell{},
                                             early_abandon, ndim);
  return core::run_dtw<core::SpanMVL1Cost>(x, nx_steps, y, ny_steps, band, core::StandardCell{},
                                           early_abandon, ndim);
}

namespace detail {

/// dtw_independent_mv's two channel buffers, one pair a T: reached here so that core::release_thread_scratch() can
/// empty them (detail::dispatch_scratch, core/dtw_dispatch.cpp); two thread_locals returned as references, as core::detail::lanes_bufs says why.
template <typename T>
std::pair<std::vector<T> &, std::vector<T> &> channel_bufs()
{
  thread_local std::vector<T> cx, cy;
  return { cx, cy };
}

} // namespace detail

/**
 * @brief Independent multivariate DTW (DTW_I; Shokoohi-Yekta et al., DMKD 31(1):1-31, 2017,
 *        https://doi.org/10.1007/s10618-016-0455-0).
 *
 * @details Runs an independent univariate DTW on each channel and sums the
 *          per-channel distances: DTW_I = Σ_c DTW(x[:,c], y[:,c]). This differs
 *          from the dependent DTW_D (dtwBanded_mv), which forces a
 *          single warping path shared by all channels. Neither mode dominates for
 *          clustering accuracy (Shokoohi-Yekta 2017) — both are provided. With an
 *          additive local cost and the same band, DTW_I ≤ DTW_D always (each
 *          channel is free to pick its own optimal path).
 *
 *          Input layout is interleaved: x[t * ndim + d] is feature d at timestep t
 *          (same as dtwBanded_mv). Each channel runs dtwBanded (the linear-space
 *          kernel when band < 0). A non-negative band narrower than
 *          `|nx_steps-ny_steps|` returns the single finite no-path sentinel
 *          before channel summation. L1 / SquaredL2 metrics only (per-channel
 *          scalar).
 *
 * @tparam data_t Data type of the elements.
 * @param x       Pointer to first series (interleaved, nx_steps * ndim elements).
 * @param nx_steps Number of timesteps in x.
 * @param y       Pointer to second series (interleaved, ny_steps * ndim elements).
 * @param ny_steps Number of timesteps in y.
 * @param ndim    Number of features per timestep.
 * @param band    Fixed Sakoe-Chiba diagonal half-width in timesteps; negative
 *                means unconstrained.
 * @param metric  Pointwise distance metric (default: L1).
 * @return The summed independent multivariate DTW distance, or
 *         `numeric_limits<data_t>::max()` for empty input or an infeasible
 *         window.
 */
template <typename data_t = dtwc::settings::default_data_t>
data_t dtw_independent_mv(const data_t* x, size_t nx_steps, const data_t* y, size_t ny_steps,
                          size_t ndim, int band = settings::DEFAULT_BAND,
                          core::MetricType metric = core::MetricType::L1)
{
  if (ndim == 1)
    return dtwBanded(std::span<const data_t>(x, nx_steps), std::span<const data_t>(y, ny_steps), band,
                     data_t(-1), metric);
  if (nx_steps == 0 || ny_steps == 0) return std::numeric_limits<data_t>::max();
  if (x == y && nx_steps == ny_steps) return data_t(0);
  if (band >= 0) {
    const auto min_steps = std::min(nx_steps, ny_steps);
    const auto max_steps = std::max(nx_steps, ny_steps);
    if (max_steps - min_steps > static_cast<size_t>(band))
      return std::numeric_limits<data_t>::max();
  }

  // De-interleave one channel at a time into contiguous scratch, then run the
  // univariate kernel. thread_local buffers keep the parallel matrix fill
  // heap-allocation-free after the first pair per thread.
  auto [cx, cy] = detail::channel_bufs<data_t>();
  cx.resize(nx_steps);
  cy.resize(ny_steps);

  data_t total = data_t(0);
  for (size_t c = 0; c < ndim; ++c) {
    for (size_t t = 0; t < nx_steps; ++t) cx[t] = x[t * ndim + c];
    for (size_t t = 0; t < ny_steps; ++t) cy[t] = y[t * ndim + c];
    total += dtwBanded(cx, cy, band, data_t(-1), metric);
  }
  return total;
}

} // namespace dtwc

