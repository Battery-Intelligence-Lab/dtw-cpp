/**
 * @file dtw_dispatch.cpp
 * @brief validate(DistanceConfig) and resolve_dtw_fn<T> (see dtw_dispatch.hpp).
 *
 * @author Volkan Kumtepeli
 * @date 12 Apr 2026
 */

#include "dtw_dispatch.hpp"

#include "../Data.hpp"
#include "../base/missing_utils.hpp"      // interpolate_linear_into
#include "../soft_dtw.hpp"           // soft_dtw
#include "../warping.hpp"            // dtwBanded, dtwBanded_mv
#include "../warping_adtw.hpp"       // adtwBanded, adtwBanded_mv
#include "../warping_ddtw.hpp"       // ddtwBanded, derivative_transform_mv_inplace
#include "../warping_missing.hpp"    // dtwMissing_banded, dtwMissing_banded_mv
#include "../warping_missing_arow.hpp" // dtwAROW_banded
#include "../warping_wdtw.hpp"       // wdtwBanded, wdtwBanded_mv, wdtw_weights
#include "dtw_cost.hpp"              // SpanMVAROW*Cost
#include "dtw_kernel.hpp"            // run_dtw, AROWCell
#include "dtw_options.hpp"           // DistanceConfig, variant_names
#include "msm.hpp"                   // msm_distance
#include "public_distance.hpp"       // normalize_public_distance
#include "thread_scratch.hpp"        // dispatch_scratch, held_bytes
#include "twe.hpp"                   // twe_distance
#include "../base/error.hpp"              // InvalidInput

#include <stdexcept>

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace dtwc::core {

namespace {

// Every function below captures what it reads by value: the resolved function
// outlives and outmoves the configuration it was built from. validate() has
// accepted the configuration, so none of them checks it again.

// ----------------------------------------------------------------------------
// Missing-strategy lambdas. Missing strategies override the variant axis
// (validate() enforces variant == Standard when missing != Error).
// ----------------------------------------------------------------------------

template <typename T>
auto make_zero_cost(const DistanceConfig &c)
  -> std::function<double(std::span<const T>, std::span<const T>)>
{
  const int band = c.band;
  const MetricType metric = c.metric;
  if (c.ndim > 1) {
    return [band, metric, ndim = c.ndim](std::span<const T> x, std::span<const T> y) -> double {
      return normalize_public_distance(dtwMissing_banded_mv<T>(
        x.data(), x.size() / ndim, y.data(), y.size() / ndim, ndim, band, T(-1), metric));
    };
  }
  return [band, metric](std::span<const T> x, std::span<const T> y) -> double {
    return normalize_public_distance(dtwMissing_banded(x, y, band, T(-1), metric));
  };
}

// Univariate: validate() refuses it on ndim > 1. A series without NaN is used as
// it is; a gappy one is filled into this thread's buffer for its side.
template <typename T>
auto make_interpolate(const DistanceConfig &c)
  -> std::function<double(std::span<const T>, std::span<const T>)>
{
  return [band = c.band, metric = c.metric](std::span<const T> x, std::span<const T> y) -> double {
    auto [x_buffer, y_buffer] = dtwc::detail::interpolate_bufs<T>();
    return normalize_public_distance(dtwBanded(interpolate_linear_into(x, x_buffer),
                                               interpolate_linear_into(y, y_buffer), band, T(-1), metric));
  };
}

template <typename T>
auto make_arow(const DistanceConfig &c)
  -> std::function<double(std::span<const T>, std::span<const T>)>
{
  // AROW (Yurtman 2023) via the unified kernel: a NaN-propagating cost and
  // AROWCell, which carries the diagonal predecessor when the cost is NaN.
  const int band = c.band;
  const MetricType metric = c.metric;
  if (c.ndim > 1) {
    // Per-channel skip for the cost; AROW only when a pair has no comparable
    // channel, so one channel is scalar AROW. L1 or squared L2: validate()
    // refuses L2, which has no multivariate AROW cost.
    return [band, metric, ndim = c.ndim](std::span<const T> x, std::span<const T> y) -> double {
      const auto x_steps = x.size() / ndim;
      const auto y_steps = y.size() / ndim;
      if (metric == MetricType::SquaredL2)
        return normalize_public_distance(run_dtw<SpanMVAROWSquaredL2Cost>(
          x.data(), x_steps, y.data(), y_steps, band, AROWCell{}, T(-1), ndim));
      return normalize_public_distance(run_dtw<SpanMVAROWL1Cost>(
        x.data(), x_steps, y.data(), y_steps, band, AROWCell{}, T(-1), ndim));
    };
  }
  return [band, metric](std::span<const T> x, std::span<const T> y) -> double {
    return normalize_public_distance(dtwAROW_banded(x, y, band, metric));
  };
}

// ----------------------------------------------------------------------------
// Variant lambdas (for MissingStrategy::Error or unsupported strategies).
// ----------------------------------------------------------------------------

// Standard, DDTW and the missing-data strategies take the metric; validate()
// refuses another one for WDTW, ADTW, Soft-DTW, MSM and TWE, whose kernels
// compute L1.
template <typename T>
auto make_standard(const DistanceConfig &c)
  -> std::function<double(std::span<const T>, std::span<const T>)>
{
  const int band = c.band;
  const MetricType metric = c.metric;
  if (c.ndim > 1) {
    return [band, metric, ndim = c.ndim](std::span<const T> x, std::span<const T> y) -> double {
      return normalize_public_distance(dtwBanded_mv<T>(
        x.data(), x.size() / ndim, y.data(), y.size() / ndim, ndim, band,
        T(-1), metric));
    };
  }
  return [band, metric](std::span<const T> x, std::span<const T> y) -> double {
    return normalize_public_distance(dtwBanded(x, y, band, T(-1), metric));
  };
}

template <typename T>
auto make_ddtw(const DistanceConfig &c)
  -> std::function<double(std::span<const T>, std::span<const T>)>
{
  const int band = c.band;
  const MetricType metric = c.metric;
  if (c.ndim > 1) {
    return [band, metric, ndim = c.ndim](std::span<const T> x, std::span<const T> y) -> double {
      auto [dx, dy] = dtwc::detail::derivative_bufs<T>();
      derivative_transform_mv_inplace(x, ndim, dx);
      derivative_transform_mv_inplace(y, ndim, dy);
      return normalize_public_distance(dtwBanded_mv<T>(
        dx.data(), dx.size() / ndim, dy.data(), dy.size() / ndim, ndim, band, T(-1), metric));
    };
  }
  return [band, metric](std::span<const T> x, std::span<const T> y) -> double {
    return normalize_public_distance(ddtwBanded(x, y, band, metric));
  };
}

// WDTW: the weights of every max_dev the series' lengths can give, built here,
// serially, in the kernel's precision and held by the function, so parallel
// callers only read them. max_dev = max(len_x, len_y) - 1 univariate (the
// canonical wdtwBanded(x, y, band, g) convention, Jeong et al. 2011: weights are
// indexed by |i-j| in [0, m-1]), max(steps_x, steps_y) - 1 multivariate. A
// length the series do not have (a DBA centroid) takes the thread's cached table.
template <typename T>
auto make_wdtw(const DistanceConfig &c, const Data &data, const Data *other)
  -> std::function<double(std::span<const T>, std::span<const T>)>
{
  const int band = c.band;
  const auto g = static_cast<T>(c.variant.wdtw_g);
  const std::size_t ndim = c.ndim;
  std::unordered_map<std::size_t, std::vector<T>> weights;
  auto add_lengths = [&](const Data &d) {
    const auto n = static_cast<std::size_t>(d.size());
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t steps = d.series_flat_size(i) / ndim;
      if (steps == 0) continue;
      const auto [it, fresh] = weights.try_emplace(steps - 1); // one table per length
      if (fresh) it->second = wdtw_weights<T>(static_cast<int>(steps - 1), g);
    }
  };
  add_lengths(data);
  if (other != nullptr && other != &data) add_lengths(*other);
  if (weights.size() == 1) {
    auto it = weights.begin();
    const std::size_t single_dev = it->first;
    std::vector<T> single_w = std::move(it->second);
    return [band, g, ndim, single_dev, single_w = std::move(single_w)](
             std::span<const T> x, std::span<const T> y) -> double {
      const auto x_steps = x.size() / ndim;
      const auto y_steps = y.size() / ndim;
      if (x_steps == 0 || y_steps == 0) return std::numeric_limits<double>::max();
      const auto max_dev = std::max(x_steps, y_steps) - std::size_t{ 1 };
      const std::vector<T> &w = (max_dev == single_dev)
                                  ? single_w
                                  : dtwc::detail::cached_wdtw_weights<T>(static_cast<int>(max_dev), g);
      return normalize_public_distance(wdtwBanded_mv<T>(x.data(), x_steps, y.data(), y_steps, ndim, w, band));
    };
  }
  return [band, g, ndim, weights = std::move(weights)](std::span<const T> x, std::span<const T> y) -> double {
    const auto x_steps = x.size() / ndim;
    const auto y_steps = y.size() / ndim;
    if (x_steps == 0 || y_steps == 0) return std::numeric_limits<double>::max();
    const auto max_dev = std::max(x_steps, y_steps) - std::size_t{1};
    const auto it = weights.find(max_dev);
    const std::vector<T> &w = it != weights.end() ? it->second
                                                  : dtwc::detail::cached_wdtw_weights<T>(static_cast<int>(max_dev), g);
    return normalize_public_distance(wdtwBanded_mv<T>(x.data(), x_steps, y.data(), y_steps, ndim, w, band));
  };
}

template <typename T>
auto make_adtw(const DistanceConfig &c)
  -> std::function<double(std::span<const T>, std::span<const T>)>
{
  const int band = c.band;
  const auto penalty = static_cast<T>(c.variant.adtw_penalty);
  if (c.ndim > 1) {
    return [band, penalty, ndim = c.ndim](std::span<const T> x, std::span<const T> y) -> double {
      return normalize_public_distance(adtwBanded_mv<T>(
        x.data(), x.size() / ndim, y.data(), y.size() / ndim, ndim, band, penalty));
    };
  }
  return [band, penalty](std::span<const T> x, std::span<const T> y) -> double {
    return normalize_public_distance(adtwBanded(x, y, band, penalty));
  };
}

template <typename T>
auto make_soft_dtw(const DistanceConfig &c)
  -> std::function<double(std::span<const T>, std::span<const T>)>
{
  // Soft-DTW (Cuturi & Blondel 2017): soft_dtw(), the linear-space kernel
  // with SoftCell (log-sum-exp with max-subtract stabilisation).
  //
  // Univariate (validate() refuses ndim > 1), like soft_dtw_gradient() and
  // distance::soft_dtw. The band is intentionally ignored: soft-DTW is a full
  // O(n·m) recurrence here.
  return [gamma = static_cast<T>(c.variant.sdtw_gamma)](std::span<const T> x,
                                                         std::span<const T> y) -> double {
    return normalize_public_distance(soft_dtw(x, y, gamma));
  };
}

// MSM / TWE. Univariate (validate() refuses ndim > 1) and unbanded: the band is
// intentionally ignored, these are full O(n·m) elastic metrics here.
template <typename T>
auto make_msm(const DistanceConfig &c)
  -> std::function<double(std::span<const T>, std::span<const T>)>
{
  const T cost = static_cast<T>(c.variant.msm_c);
  return [cost](std::span<const T> x, std::span<const T> y) -> double {
    return normalize_public_distance(msm_distance(x, y, cost));
  };
}

template <typename T>
auto make_twe(const DistanceConfig &c)
  -> std::function<double(std::span<const T>, std::span<const T>)>
{
  const T nu  = static_cast<T>(c.variant.twe_nu);
  const T lam = static_cast<T>(c.variant.twe_lambda);
  return [nu, lam](std::span<const T> x, std::span<const T> y) -> double {
    return normalize_public_distance(twe_distance(x, y, nu, lam));
  };
}

// Independent multivariate DTW (DTW_I; Shokoohi-Yekta et al., DMKD 2017).
// Runs an independent univariate DTW per channel and sums (dtw_independent_mv).
// Standard DTW with MissingStrategy::Error only (validate() refuses the rest);
// resolve_dtw_fn takes this path only when ndim > 1.
template <typename T>
auto make_independent(const DistanceConfig &c)
  -> std::function<double(std::span<const T>, std::span<const T>)>
{
  return [band = c.band, metric = c.metric, ndim = c.ndim](std::span<const T> x,
                                                           std::span<const T> y) -> double {
    return normalize_public_distance(dtw_independent_mv<T>(
      x.data(), x.size() / ndim, y.data(), y.size() / ndim, ndim, band, metric));
  };
}

} // unnamed namespace

// ----------------------------------------------------------------------------
// validate
// ----------------------------------------------------------------------------

void validate(const DistanceConfig &c, bool f32)
{
  const auto &p = c.variant;
  // An enum value outside its set (an integer cast) is refused here, once: the
  // kernels take the enums unchecked and would read it as one of the values.
  const auto outside = [](const char *type, auto value) {
    return InvalidInput(std::to_string(static_cast<int>(value)) + " is not a " + type + " value.");
  };
  switch (c.metric) {
  case MetricType::L1: case MetricType::L2: case MetricType::SquaredL2: break;
  default: throw outside("MetricType", c.metric);
  }
  switch (p.variant) {
  case DTWVariant::Standard: case DTWVariant::DDTW: case DTWVariant::WDTW: case DTWVariant::ADTW:
  case DTWVariant::SoftDTW: case DTWVariant::MSM: case DTWVariant::TWE: break;
  default: throw outside("DTWVariant", p.variant);
  }
  switch (c.missing) {
  case MissingStrategy::Error: case MissingStrategy::ZeroCost: case MissingStrategy::AROW:
  case MissingStrategy::Interpolate: break;
  default: throw outside("MissingStrategy", c.missing);
  }
  switch (p.mv_mode) {
  case MVMode::Dependent: case MVMode::Independent: break;
  default: throw outside("MVMode", p.mv_mode);
  }
  if (c.ndim == 0)
    throw InvalidInput("ndim must be at least 1; got 0.");
  if (c.band < -1)
    throw InvalidInput("band must be -1 (full DTW) or at least 0; got " + std::to_string(c.band) + ".");

  // Each parameter, the variant that reads it, and whether 0 is in its domain:
  // WDTW's g = 0 (constant half weights) and ADTW's penalty = 0 (Standard DTW)
  // are valid limits.
  const struct
  {
    DTWVariant variant;
    const char *name;
    double value;
    bool zero_allowed;
  } parameters[]{
    { DTWVariant::WDTW, "WDTW g", p.wdtw_g, true },
    { DTWVariant::ADTW, "ADTW penalty", p.adtw_penalty, true },
    { DTWVariant::SoftDTW, "Soft-DTW gamma", p.sdtw_gamma, false },
    { DTWVariant::MSM, "MSM c", p.msm_c, false },
    { DTWVariant::TWE, "TWE nu", p.twe_nu, false },
    { DTWVariant::TWE, "TWE lambda", p.twe_lambda, false },
  };
  // Every parameter, the inactive ones too: a later change of variant must not
  // activate a value outside its domain.
  for (const auto &q : parameters)
    if (!std::isfinite(q.value) || q.value < 0 || (q.value == 0 && !q.zero_allowed))
      throw InvalidInput(std::string(q.name)
                         + (q.zero_allowed ? " must be finite and non-negative." : " must be finite and positive."));

  if (p.variant != DTWVariant::Standard && c.missing != MissingStrategy::Error)
    throw InvalidInput(std::string("Non-Standard DTW variants require the missing strategy 'error', not '")
                       + std::string(name_of(missing_strategy_names, c.missing)) + "'.");

  // A float32 kernel reads the active parameters as floats: one that became 0
  // or inf there would change the recurrence (1/gamma = inf turns Soft-DTW into
  // NaN, the matrix's "not computed"). The range test comes first: casting a
  // value beyond float's range is undefined.
  if (f32)
    for (const auto &q : parameters)
      if (q.variant == p.variant
          && (q.value > static_cast<double>(std::numeric_limits<float>::max())
              || (q.value != 0 && static_cast<float>(q.value) == 0)))
        throw InvalidInput(std::string(q.name)
                           + " cannot be represented in float32 without becoming zero or non-finite.");

  if (c.ndim > 1) {
    if (p.mv_mode == MVMode::Independent) {
      if (p.variant != DTWVariant::Standard)
        throw InvalidInput("Independent multivariate mode is implemented for the Standard DTW variant only in "
                           "this release");
      if (c.missing != MissingStrategy::Error)
        throw InvalidInput("Independent multivariate mode does not support a missing-data strategy in this "
                           "release (set missing_strategy = Error)");
    }
    // No multivariate kernel; interpolation would fill a gap from the
    // neighbouring channel of the interleaved series.
    const char *feature = p.variant == DTWVariant::MSM       ? "MSM distance"
                        : p.variant == DTWVariant::TWE       ? "TWE distance"
                        : p.variant == DTWVariant::SoftDTW   ? "Soft-DTW"
                        : c.missing == MissingStrategy::Interpolate ? "MissingStrategy::Interpolate"
                        : c.missing == MissingStrategy::AROW && c.metric == MetricType::L2
                          ? "metric L2 with MissingStrategy::AROW"
                          : nullptr;
    if (feature) throw InvalidInput(std::string(feature) + " is univariate in this release (ndim must be 1)");
  }

  // WDTW, ADTW, Soft-DTW, MSM and TWE compute an L1 cost: another metric is
  // refused, never answered with the L1 distance.
  if (c.metric != MetricType::L1 && p.variant != DTWVariant::Standard && p.variant != DTWVariant::DDTW)
    throw InvalidInput(std::string("metric ") + std::string(name_of(metric_names, c.metric))
                       + " is implemented for Standard DTW and DDTW only, but variant = "
                       + std::string(name_of(variant_names, p.variant))
                       + " was requested. Use metric l1 for this configuration.");
}

// ----------------------------------------------------------------------------
// resolve_dtw_fn<T>
// ----------------------------------------------------------------------------

template <typename T>
std::function<double(std::span<const T>, std::span<const T>)>
resolve_dtw_fn(const DistanceConfig &c, const Data &data, const Data *other)
{
  // Independent multivariate mode intercepts before every other axis: it is a
  // per-channel decomposition, not a cell-cost or missing-data choice.
  if (c.variant.mv_mode == MVMode::Independent && c.ndim > 1)
    return make_independent<T>(c);

  switch (c.missing) {
  case MissingStrategy::ZeroCost:    return make_zero_cost<T>(c);
  case MissingStrategy::Interpolate: return make_interpolate<T>(c);
  case MissingStrategy::AROW:        return make_arow<T>(c);
  case MissingStrategy::Error:       break; // fall through to variant switch
  }

  switch (c.variant.variant) {
  case DTWVariant::DDTW:    return make_ddtw<T>(c);
  case DTWVariant::WDTW:    return make_wdtw<T>(c, data, other);
  case DTWVariant::ADTW:    return make_adtw<T>(c);
  case DTWVariant::SoftDTW: return make_soft_dtw<T>(c);
  case DTWVariant::MSM:     return make_msm<T>(c);
  case DTWVariant::TWE:     return make_twe<T>(c);
  case DTWVariant::Standard: return make_standard<T>(c);
  }
  throw std::logic_error("resolve_dtw_fn: unreachable DTWVariant");
}

std::size_t detail::dispatch_scratch(bool release) noexcept
{
  // For both Ts the kernels take: the per-pair kernels' columns (dtw_kernel.hpp), MSM's and TWE's rows, the
  // independent channels (warping.hpp), DDTW's derivatives (warping_ddtw.hpp; make_ddtw's multivariate too), WDTW's
  // weights with their key, and make_interpolate's copies.
  auto &wdtw32 = dtwc::detail::wdtw_cache<float>();
  auto &wdtw64 = dtwc::detail::wdtw_cache<data_t>();
  std::size_t bytes = held_bytes(release, detail::linear_short_buf<float>(), detail::linear_short_buf<data_t>(),
                                 detail::banded_col_buf<float>(), detail::banded_col_buf<data_t>(),
                                 detail::twe_step_buf<float>(), detail::twe_step_buf<data_t>(),
                                 wdtw32.w, wdtw64.w);
  if (release) {
    wdtw32 = {};
    wdtw64 = {};
  }
  const auto pairs = [release](auto both) noexcept { return held_bytes(release, both.first, both.second); };
  bytes += pairs(detail::msm_rows<float>()) + pairs(detail::msm_rows<data_t>());
  bytes += pairs(detail::twe_rows<float>()) + pairs(detail::twe_rows<data_t>());
  bytes += pairs(dtwc::detail::channel_bufs<float>()) + pairs(dtwc::detail::channel_bufs<data_t>());
  bytes += pairs(dtwc::detail::derivative_bufs<float>()) + pairs(dtwc::detail::derivative_bufs<data_t>());
  bytes += pairs(dtwc::detail::soft_dtw_grad_bufs<float>()) + pairs(dtwc::detail::soft_dtw_grad_bufs<data_t>());
  return bytes + pairs(dtwc::detail::interpolate_bufs<float>()) + pairs(dtwc::detail::interpolate_bufs<data_t>());
}

// Explicit instantiations.
template std::function<double(std::span<const data_t>, std::span<const data_t>)>
resolve_dtw_fn<data_t>(const DistanceConfig &, const Data &, const Data *);
template std::function<double(std::span<const float>, std::span<const float>)>
resolve_dtw_fn<float>(const DistanceConfig &, const Data &, const Data *);

} // namespace dtwc::core
