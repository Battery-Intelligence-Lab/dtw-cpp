/**
 * @file z_normalize.hpp
 * @brief Z-normalization utility for time series.
 *
 * @details Provides in-place and copying z-normalization (zero mean, unit
 * standard deviation). Series with near-zero standard deviation are set to
 * all zeros to avoid numerical instability.
 *
 * Algorithm: three passes for numerical stability, all in double on d = x - x0
 * with x0 the first sample (a shift changes neither the spread nor the result).
 *   Pass 1: compute mean = sum(d) / n
 *   Pass 2: compute stddev = sqrt(sum((d-mean)²) / n)
 *   Pass 3: normalize in place: (d - mean) * inv_stddev
 *
 * Three passes avoid the catastrophic cancellation of König-Huygens
 * (var = E[x²] - mean²) when mean >> stddev. The shift makes d == 0 on a
 * constant series, so its mean, deviations and stddev are exactly 0 whatever
 * the length or value; without it the rounding error of sum(x) would leave a
 * stddev above the floor and every sample would become the same ±1.
 *
 * @author Volkan Kumtepeli
 * @date 28 Mar 2026
 */

#pragma once

#include "../base/error.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

namespace dtwc::core {

/// Z-normalize a series in place: subtract mean, divide by standard deviation.
/// If the standard deviation is below 1e-10, all values are set to zero.
/// @throws InvalidInput when the standard deviation is not finite: the series
///         holds NaN or ±inf, or values too large for its spread to be computed.
template <typename T>
void z_normalize(T *series, size_t n)
{
  if (n == 0) return;
  if (n == 1) {
    if (!std::isfinite(series[0])) throw InvalidInput("z_normalize: the series holds NaN or an infinite value.");
    series[0] = static_cast<T>(0);
    return;
  }

  // Computed in double whatever T is: for float, a float sum of the shifted samples loses the digits the mean needs
  // when x0 sits far from the bulk, and x - x0 can overflow. x0 stays a local copy: pass 3 overwrites series[0].
  const double x0 = series[0];

  // Pass 1: sum(x - x0) → mean of the shifted series
  double sum = 0;
#if defined(_OPENMP) && !defined(_MSC_VER)
  #pragma omp simd reduction(+:sum)
#else
  // MSVC and sequential builds skip OpenMP simd reductions; the loop auto-vectorizes.
#endif
  for (size_t i = 0; i < n; ++i)
    sum += static_cast<double>(series[i]) - x0;
  const double mean = sum / static_cast<double>(n);

  // Pass 2: sum((x - mean)²) → stddev.
  // Computing deviations from the known mean is numerically stable even when
  // mean >> stddev (the case König-Huygens handles poorly).
  double sq_sum = 0;
#if defined(_OPENMP) && !defined(_MSC_VER)
  #pragma omp simd reduction(+:sq_sum)
#endif
  for (size_t i = 0; i < n; ++i) {
    const double dev = (static_cast<double>(series[i]) - x0) - mean;
    sq_sum += dev * dev;
  }
  const double stddev = std::sqrt(sq_sum / static_cast<double>(n));
  if (!std::isfinite(stddev))
    throw InvalidInput("z_normalize: the standard deviation is not finite; the series holds NaN or an infinite "
                       "value, or values too large for their spread to be computed.");

  // Pass 3: normalize in place.
  if (stddev > 1e-10) {
    const double inv_stddev = 1.0 / stddev;
#if defined(_OPENMP)
    #pragma omp simd
#endif
    for (size_t i = 0; i < n; ++i)
      series[i] = static_cast<T>(((static_cast<double>(series[i]) - x0) - mean) * inv_stddev);
  } else {
#if defined(_OPENMP)
    #pragma omp simd
#endif
    for (size_t i = 0; i < n; ++i)
      series[i] = 0;
  }
}

/// Return a z-normalized copy of the input series.
template <typename T>
std::vector<T> z_normalized(const T *series, size_t n)
{
  std::vector<T> result(series, series + n);
  z_normalize(result.data(), result.size());
  return result;
}

} // namespace dtwc::core
