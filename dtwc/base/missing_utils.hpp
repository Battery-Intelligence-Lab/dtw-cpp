/**
 * @file missing_utils.hpp
 * @brief Utilities for handling missing data (NaN) in time series.
 *
 * @details NaN handling design:
 *   - Build flags use explicit fast-math sub-flags (-fno-math-errno, -fassociative-math,
 *     etc.) but NOT -ffinite-math-only, so std::isnan() is correct and available.
 *   - is_missing() is a thin semantic wrapper over std::isnan() — prefer this name
 *     in domain code for clarity ("missing value" not "not-a-number").
 *
 * @author Volkan Kumtepeli
 * @date 02 Apr 2026
 */

#pragma once

#include "error.hpp"

#include <cmath>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#include <span>

namespace dtwc {

namespace detail {

/// MissingStrategy::Interpolate's per-thread buffers, one pair per T (shared by dtw_dispatch.cpp and dtw_lanes.cpp;
/// emptied by core::detail::dispatch_scratch in core/dtw_dispatch.cpp).
template <typename T>
std::pair<std::vector<T> &, std::vector<T> &> interpolate_bufs()
{
  thread_local std::vector<T> x_buffer, y_buffer;
  return { x_buffer, y_buffer };
}

} // namespace detail

/// NaN check — semantic alias for std::isnan for use in missing-data code paths.
/// Build flags omit -ffinite-math-only so std::isnan() is reliable at all opt levels.
template <typename T>
inline bool is_missing(T val) noexcept
{
  static_assert(std::is_floating_point_v<T>, "is_missing only supports floating-point types");
  return std::isnan(val);
}

/// Returns true if any element in the range is NaN.
template <typename T>
bool has_missing(std::span<const T> v) noexcept
{
  for (const auto &x : v)
    if (is_missing(x)) return true;
  return false;
}

/// Convenience overload: vector -> span (implicit conversion is non-deduced).
template <typename T>
bool has_missing(const std::vector<T> &v) noexcept
{
  return has_missing(std::span<const T>{v});
}

/// Returns true if the range is non-empty and every element is NaN.
/// Such a series carries no observed value, so interpolate_linear_into() cannot
/// reconstruct it; callers reject it before dispatch rather than let the
/// throw happen inside a per-pair (parallel) lambda.
template <typename T>
bool all_missing(std::span<const T> v) noexcept
{
  if (v.empty()) return false;
  for (const auto &x : v)
    if (!is_missing(x)) return false;
  return true;
}

/// Returns true if every time step of an interleaved series of `ndim` channels holds a NaN: each is a missing sample
/// to DTW-AROW. all_missing() for ndim = 1.
template <typename T>
bool every_step_missing(std::span<const T> v, std::size_t ndim) noexcept
{
  for (std::size_t step = 0; step + ndim <= v.size(); step += ndim)
    if (!has_missing(v.subspan(step, ndim))) return false;
  return !v.empty();
}

/// The refusal of a series without an observed sample, under any missing-data strategy; `series` names it.
inline std::string unobserved_series_message(std::string_view where, std::string_view series)
{
  return std::string(where) + ": " + std::string(series)
         + " has no observed value (every value is NaN; for arow, every time step holds one), so it has no distance to any other; drop the series.";
}

/// `v` with its NaN gaps filled by linear interpolation: `v` itself when it has
/// no NaN (no copy), else `buffer`, resized and filled. Interpolation depends on
/// the series alone, so a fill keeps one buffer per thread and series, and a
/// reused buffer stops allocating once it has grown.
/// Interior NaN: linearly interpolated between nearest observed neighbors.
/// Leading NaN: filled with first observed value (NOCB).
/// Trailing NaN: filled with last observed value (LOCF).
/// Throws InvalidInput if ALL values are NaN.
template <typename T>
std::span<const T> interpolate_linear_into(std::type_identity_t<std::span<const T>> v, std::vector<T> &buffer)
{
  size_t first_valid = v.size();
  size_t last_valid = 0;
  bool gap = false;
  for (size_t i = 0; i < v.size(); ++i) {
    if (is_missing(v[i])) {
      gap = true;
    } else {
      if (first_valid == v.size()) first_valid = i;
      last_valid = i;
    }
  }
  if (!gap) return v;
  if (first_valid == v.size())
    throw InvalidInput("interpolate_linear_into: all values are NaN");

  buffer.resize(v.size());

  // NOCB: fill leading NaN with first observed value
  for (size_t i = 0; i < first_valid; ++i)
    buffer[i] = v[first_valid];

  // Interior: linear interpolation
  size_t prev_valid = first_valid;
  buffer[first_valid] = v[first_valid];
  for (size_t i = first_valid + 1; i <= last_valid; ++i) {
    if (!is_missing(v[i])) {
      buffer[i] = v[i];
      if (i - prev_valid > 1) {
        T start = v[prev_valid];
        T end = v[i];
        T gap_len = static_cast<T>(i - prev_valid);
        for (size_t j = prev_valid + 1; j < i; ++j) {
          T frac = static_cast<T>(j - prev_valid) / gap_len;
          buffer[j] = start + frac * (end - start);
        }
      }
      prev_valid = i;
    }
  }

  // LOCF: fill trailing NaN with last observed value
  for (size_t i = last_valid + 1; i < v.size(); ++i)
    buffer[i] = v[last_valid];

  return buffer;
}

} // namespace dtwc
