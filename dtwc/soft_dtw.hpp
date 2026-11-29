/**
 * @file soft_dtw.hpp
 * @brief Soft-DTW: a differentiable variant of Dynamic Time Warping.
 *
 * Soft-DTW replaces the hard min in the DTW recurrence with a differentiable
 * softmin operator, making the distance differentiable w.r.t. input series.
 * As gamma -> 0, Soft-DTW converges to standard DTW.
 *
 * Note: Soft-DTW can be NEGATIVE for identical series when gamma > 0.
 *
 * Input checks (warping.hpp explains the layering): soft_dtw() is the
 * unchecked per-pair value, reached checked through distance::soft_dtw.
 * soft_dtw_gradient() has no such twin and no per-pair
 * caller, so it checks its own input and rejects NaN and ±inf.
 *
 * References:
 *   - Cuturi, M. & Blondel, M. (2017). "Soft-DTW: a Differentiable Loss
 *     Function for Time-Series", ICML 2017, PMLR 70, 894-903.
 *     https://proceedings.mlr.press/v70/cuturi17a.html
 *   - Blondel, M., Mensch, A., & Vert, J.-P. (2021). "Differentiable
 *     Divergences Between Time Series", AISTATS 2021, PMLR 130, 3853-3861
 *     (used by soft-DTW clustering via dtwc::core::soft_dtw_divergence).
 *     https://proceedings.mlr.press/v130/blondel21a.html
 *
 * @author Volkan Kumtepeli
 * @date 28 Mar 2026
 */

#pragma once

#include "base/error.hpp"
#include "base/settings.hpp"

#include <vector>
#include <span>
#include <cmath>
#include <cstddef>
#include <algorithm>
#include <type_traits>
#include <utility>

#include "core/dtw_kernel.hpp"   // dtw_kernel_linear, SoftCell
#include "core/dtw_cost.hpp"     // SpanL1Cost
#include "core/dtw_options.hpp"  // core::validate
#include "core/series.hpp"       // core::SeriesPair
#include "warping.hpp"           // detail::require_finite

namespace dtwc {

namespace detail {

/**
 * Internal soft minimum for callers that already validated gamma once at
 * their public boundary. Keeping this primitive non-throwing avoids repeating
 * the finite-positive domain check in every dynamic-programming cell.
 */
template <typename T>
T softmin_gamma_unchecked(
  T a, T b, T c, const core::detail::SoftGammaScale<T> &scale) noexcept
{
  const T minimum = std::min(a, std::min(b, c));

  // Retain the original reciprocal-multiply operation order for ordinary
  // gamma values. At the valid denormal boundary the reciprocal overflows;
  // normalise the denominator before scaling so -freciprocal-math cannot turn
  // the fallback back into 0 * Inf. frexp(gamma)=fraction*2^exponent.
  // At least one of {a, b, c} equals `minimum`, where exp(-0) == 1 is IEEE-754 exact.
  const T sum = scale.boltzmann(a, minimum) + scale.boltzmann(b, minimum) + scale.boltzmann(c, minimum);
  return sum == T(1) ? minimum : minimum - scale.gamma * std::log(sum);
}

/// soft_dtw_gradient's forward/backward matrices, one pair per T: reached here so that
/// core::release_thread_scratch() can empty them (core::detail::dispatch_scratch).
template <typename T>
std::pair<std::vector<T> &, std::vector<T> &> soft_dtw_grad_bufs()
{
  thread_local std::vector<T> c_buf, e_buf;
  return { c_buf, e_buf };
}

} // namespace detail

/**
 * @brief Compute Soft-DTW distance between two time series.
 *
 * Uses L1 (absolute difference) as the pointwise cost. Runs dtw_kernel_linear
 * (one rolling column, O(min(n, m)) memory) with `core::SpanL1Cost<T>` +
 * `core::SoftCell<T>{gamma}`. Out-of-bounds predecessors (`maxValue` sentinel)
 * are excluded from the LSE inside `SoftCell::combine`, so first-row/column
 * cells reduce to `predecessor + cost`, the hard accumulation
 * soft_dtw_gradient() uses there.
 *
 * @tparam X First series type: contiguous range of float or double (core::SeriesPair),
 *           e.g. std::vector, std::span, std::array, or C array.
 * @tparam Y Second series type: contiguous range of the same element type as @p X (core::SeriesPair).
 * @param x First time series.
 * @param y Second time series.
 * @param gamma Smoothing parameter, > 0 (unchecked). As gamma -> 0, result
 *              converges to standard DTW distance.
 * @return The Soft-DTW distance.
 */
template <typename X, typename Y>
  requires core::SeriesPair<X, Y>
core::series_value_t<X> soft_dtw(const X &x, const Y &y, core::series_value_t<X> gamma = 1)
{
  using T = core::series_value_t<X>;
  // No shortcut for a series against itself: its Soft-DTW is not 0. An empty
  // series has no path: dtw_kernel_linear returns max().
  const std::span<const T> x_span{ x }, y_span{ y };
  const T *xs = x_span.data(), *ys = y_span.data();
  std::size_t nx = x_span.size(), ny = y_span.size();
  core::orient(xs, nx, ys, ny);
  return core::dtw_kernel_linear<T>(nx, ny, core::SpanL1Cost<T>{ xs, ys }, core::SoftCell<T>{ gamma });
}

/**
 * @brief Compute the gradient of Soft-DTW w.r.t. the first time series.
 *
 * Uses the backward pass from Cuturi & Blondel (2017) to compute the alignment
 * matrix E, then derives the gradient from E and the pointwise cost derivatives.
 *
 * The backward recurrence for E:
 *   E(m-1, n-1) = 1
 *   For each (i,j), E(i,j) accumulates contributions from cells (i',j') where
 *   (i,j) is a predecessor, weighted by the softmin Jacobian.
 *
 * @tparam T Floating point type (default: `settings::default_data_t`, currently `double`).
 * @param x First time series (gradient is w.r.t. this).
 * @param y Second time series.
 * @param gamma Smoothing parameter (must be > 0).
 * @return Gradient vector of size x.size().
 */
template <typename T = dtwc::settings::default_data_t>
std::vector<T> soft_dtw_gradient(std::span<const T> x, std::span<const T> y, T gamma = T(1))
{
  core::validate({ .variant = { .variant = core::DTWVariant::SoftDTW, .sdtw_gamma = gamma } },
                 std::is_same_v<T, float>);

  const std::size_t mx = x.size();
  const std::size_t my = y.size();

  // Refuses an empty x or y too, which x[0] and y[0] below would read past.
  detail::require_finite<T>(x, y, "soft_dtw_gradient");

  // The cost matrix C (forward pass) and the alignment matrix E (backward
  // pass), column-major: the backward pass reads C at every predecessor and the
  // gradient sums each row of E, so both are kept whole. Grown to the exact
  // size (reserve: resize alone may overshoot), never shrunk: a warmed thread
  // allocates nothing.
  auto [c_buf, e_buf] = detail::soft_dtw_grad_bufs<T>();
  for (auto *buffer : { &c_buf, &e_buf })
    if (buffer->size() < mx * my) {
      buffer->reserve(mx * my);
      buffer->resize(mx * my);
    }
  const auto C = [c = c_buf.data(), mx](std::size_t i, std::size_t j) -> T & { return c[i + j * mx]; };
  const auto E = [e = e_buf.data(), mx](std::size_t i, std::size_t j) -> T & { return e[i + j * mx]; };

  // Forward pass: compute cost matrix C
  auto dist = [](T a, T b) -> T { return std::abs(a - b); };
  const core::detail::SoftGammaScale<T> gamma_scale{gamma};

  C(0, 0) = dist(x[0], y[0]);

  for (std::size_t i = 1; i < mx; ++i)
    C(i, 0) = C(i - 1, 0) + dist(x[i], y[0]);

  for (std::size_t j = 1; j < my; ++j)
    C(0, j) = C(0, j - 1) + dist(x[0], y[j]);

  for (std::size_t j = 1; j < my; ++j) {
    for (std::size_t i = 1; i < mx; ++i) {
      C(i, j) = dist(x[i], y[j]) +
                detail::softmin_gamma_unchecked(
                  C(i - 1, j), C(i, j - 1), C(i - 1, j - 1), gamma_scale);
    }
  }

  // Backward pass: the alignment matrix E(i,j) = dC(mx-1,my-1)/dC(i,j). In reverse
  // order a cell's E is complete (its successors are done) and is pushed to its
  // predecessors, weighted by the softmin's Jacobian: the softmax of their stored
  // values, w_q = exp(-(q - m)/gamma) / sum, m their minimum. The weights lie in
  // [0, 1] and sum to 1, and no local cost is subtracted from a cumulative one. A
  // first-row or first-column cell has one predecessor, weight 1.
  std::fill_n(e_buf.begin(), mx * my, T{0});
  E(mx - 1, my - 1) = T(1);
  for (std::size_t j = my - 1; j >= 1; --j) {
    for (std::size_t i = mx - 1; i >= 1; --i) {
      const T e = E(i, j);
      const T up = C(i - 1, j), left = C(i, j - 1), diag = C(i - 1, j - 1);
      const T m = std::min(up, std::min(left, diag)); // its weight is exp(-0) == 1
      const T w_up = gamma_scale.boltzmann(up, m);
      const T w_left = gamma_scale.boltzmann(left, m);
      const T w_diag = gamma_scale.boltzmann(diag, m);
      const T share = e / (w_up + w_left + w_diag);
      E(i - 1, j) += share * w_up;
      E(i, j - 1) += share * w_left;
      E(i - 1, j - 1) += share * w_diag;
    }
    E(0, j - 1) += E(0, j);
  }
  for (std::size_t i = mx - 1; i >= 1; --i)
    E(i - 1, 0) += E(i, 0);

  // Gradient w.r.t. x[i]:
  // d/dx[i] soft_dtw = sum_j E(i,j) * d/dx[i] |x[i] - y[j]|
  //                   = sum_j E(i,j) * sign(x[i] - y[j])
  // Column-major outer-j / inner-i keeps E(i,j), x[i], and grad[i] at unit stride.
  std::vector<T> grad(mx, T(0));
  const T *xp = x.data();
  T *gp = grad.data();
  const T *ep = e_buf.data();
  for (std::size_t j = 0; j < my; ++j) {
    const T yj = y[j];
    const T *ej = ep + j * mx;
    for (std::size_t i = 0; i < mx; ++i) {
      const T diff = xp[i] - yj;
      const T sign_val = (diff > T(0)) ? T(1) : ((diff < T(0)) ? T(-1) : T(0));
      gp[i] += ej[i] * sign_val;
    }
  }

  return grad;
}

// Vector convenience overload (vector -> span implicit conversion is non-deduced).
template <typename T = dtwc::settings::default_data_t>
std::vector<T> soft_dtw_gradient(const std::vector<T> &x, const std::vector<T> &y, T gamma = T(1))
{
  return soft_dtw_gradient<T>(std::span<const T>{x}, std::span<const T>{y}, gamma);
}

} // namespace dtwc

