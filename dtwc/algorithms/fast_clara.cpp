/**
 * @file fast_clara.cpp
 * @brief Implementation of FastCLARA: scalable k-medoids via subsampling + FastPAM.
 *
 * @details For each of n_samples subsamples:
 *   1. Draw sample_size random indices from [0, N).
 *   2. Create a sub-Problem containing only the sampled series.
 *   3. Run FastPAM on the sub-Problem to find medoids.
 *   4. Map sub-Problem medoid indices back to original dataset indices.
 *   5. Assign ALL N points to the nearest medoid (computing only N*k distances,
 *      on the GPU when the device is CUDA's).
 *   6. Track the result with the lowest total cost across all subsamples.
 *
 * References:
 *   - Kaufman, L. & Rousseeuw, P. J. (1990). "Finding Groups in Data: An Introduction to Cluster Analysis." Wiley.
 *   - Schubert, E. & Rousseeuw, P. J. (2021). "Fast and eager k-medoids clustering: O(k) runtime improvement of the
 *     PAM, CLARA, and CLARANS algorithms." Information Systems, 101, 101804.
 *     https://doi.org/10.1016/j.is.2021.101804
 *
 * @author Volkan Kumtepeli
 * @author Becky Perriment
 * @date 29 Mar 2026
 */

#include "fast_clara.hpp"
#include "detail/fast_clara_assign.hpp"
#include "detail/fast_clara_plan.hpp"
#include "fast_pam.hpp"
#include "../Problem.hpp"
#include "../core/medoid_assignment_policy.hpp"
#include "../base/error.hpp"
#include "../base/parallelisation.hpp"
#include "../core/thread_scratch.hpp" // clara_assign_scratch, held_bytes

#ifdef DTWC_HAS_CUDA
#include "../cuda/cuda_dtw.cuh"
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <iomanip>
#include <iostream>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace dtwc::algorithms {

namespace detail {

  void validate_clara_controls(
    const CLARAOptions &options, std::string_view caller)
  {
    const std::string prefix(caller);
    if (options.n_samples <= 0)
      throw InvalidInput(prefix + ": n_samples must be positive.");
    if (options.sample_size == 0 || options.sample_size < -1)
      throw InvalidInput(
        prefix + ": sample_size must be -1 or a positive integer.");
    if (options.max_iter <= 0)
      throw InvalidInput(prefix + ": max_iter must be positive.");
    const double share = options.gpu_share;
    if (share != -1.0 && (std::isnan(share) || share < 0.0 || share > 1.0))
      throw InvalidInput(prefix + ": gpu_share must be -1 (measured) or in [0, 1].");
  }

  ClaraPlan resolve_clara_plan(
    index_t n_points, const CLARAOptions &options,
    std::string_view caller)
  {
    validate_clara_controls(options, caller);
    const std::string prefix(caller);
    if (n_points <= 0)
      throw InvalidInput(prefix + ": Problem has no data points.");
    if (options.n_clusters <= 0 || options.n_clusters > n_points) {
      throw InvalidInput(
        prefix + ": n_clusters must be in [1, N]. Got n_clusters="
        + std::to_string(options.n_clusters) + ", N="
        + std::to_string(n_points) + ".");
    }

    index_t requested = options.sample_size;
    if (requested == -1)
      requested = std::min<index_t>(n_points, 10 * options.n_clusters + 100);
    requested = std::max(requested, options.n_clusters);
    requested = std::min(requested, n_points);
    return { n_points, requested };
  }

  void validate_clara_request(const Problem &prob, const CLARAOptions &opts)
  {
    // Caller-controlled fields, before any other work. Dataset-size validation
    // follows against the series.
    validate_clara_controls(opts, "fast_clara");
    if (opts.gpu_share != -1.0 && prob.device().first != Device::CPU_GPU)
      throw InvalidInput(
        dtwc::detail::share_ignored_message("fast_clara", "the assignment pass", prob.device().first));
  }

  void validate_streaming_clara_plan(
    const ClaraPlan &plan, std::string_view caller)
  {
    if (plan.sample_size == plan.n_points) {
      const std::string prefix(caller);
      throw InvalidInput(
        prefix +
        ": sample_size resolves to N, but the Parquet dataset exceeds "
        "ram_limit_bytes; use sample_size < N or raise the RAM limit for the "
        "single full-data PAM fallback.");
    }
  }

  std::size_t clara_pass_bytes(const ClaraPlan &plan, std::size_t n_samples, bool hybrid)
  {
    const auto n = static_cast<std::size_t>(plan.n_points);
    const std::size_t nearest = std::min(clara_block_points, n) + (hybrid ? n : 0);
    return n_samples * (n * sizeof(index_t) + nearest * sizeof(double));
  }

  Data clara_sample(const Data &source, const std::vector<index_t> &positions, bool owned)
  {
    const auto view = [&](const auto &series_of) {
      using T = typename std::remove_cvref_t<decltype(series_of(std::size_t{ 0 }))>::value_type;
      std::vector<std::span<const T>> series;
      std::vector<std::string_view> names;
      series.reserve(positions.size());
      names.reserve(positions.size());
      for (const index_t i : positions) {
        series.push_back(series_of(static_cast<std::size_t>(i)));
        names.push_back(source.name(static_cast<std::size_t>(i))); // O(1), no string copy
      }
      return Data(std::move(series), std::move(names), source.ndim, source.owner());
    };
    Data sample = source.is_f32() ? view([&](std::size_t i) { return source.series_f32(i); })
                                  : view([&](std::size_t i) { return source.series(i); });
    if (owned) return dtwc::detail::owned_copy(sample, source.precision);
    return sample;
  }

#ifdef DTWC_HAS_CUDA
  /// assign_on_gpu on `count` points, point(i) the series of point first + i; `team` false: its blocks padded and assigned
  /// on the calling thread alone (cpu+gpu's driving thread, whose team runs the CPU's share).
  template <typename LabelT>
  static void assign_on_gpu_typed(
    const Problem &prob, std::size_t count, const std::function<std::span<const double>(std::size_t)> &point,
    index_t first, const std::vector<std::span<const double>> &medoids, std::span<const index_t> medoid_indices,
    std::vector<std::vector<LabelT>> &labels, std::vector<core::detail::OrderedMedoidObjective> &costs,
    std::size_t staging_bytes, bool team)
  {
    const auto distance = prob.distance();
    cuda::CUDADistMatOptions opts;
    opts.device_id = prob.device().second;
    opts.precision = prob.gpu_precision();
    opts.band = distance.band;
    opts.use_squared_l2 = distance.metric == core::MetricType::SquaredL2;
    opts.verbose = prob.verbose();
    opts.host_staging_bytes = staging_bytes;
    const std::size_t samples = labels.size();
    const std::size_t k = samples == 0 ? 0 : medoid_indices.size() / samples;
    // Each padded row is one thread's (disjoint writes); a block's rows go to the team only where they are many.
    const auto parallel = [team](std::size_t rows, const std::function<void(std::size_t)> &task) {
      run_openmp(task, rows, team && rows > 64);
    };
    (void)cuda::compute_medoid_argmin_cuda(
      count, point, medoids, medoid_indices, first, samples, k, opts, parallel,
      [&](std::size_t block_first, std::size_t block_count,
          std::span<const index_t> gpu_labels, std::span<const double> gpu_dists) {
        const std::size_t pt_base = static_cast<std::size_t>(first) + block_first;
        for (std::size_t s = 0; s < samples; ++s) {
          const index_t *const src = gpu_labels.data() + s * block_count;
          LabelT *const dst = labels[s].data() + pt_base;
          for (std::size_t i = 0; i < block_count; ++i) dst[i] = static_cast<LabelT>(src[i]);
          costs[s].add(gpu_dists.subspan(s * block_count, block_count));
        }
      });
  }

  void assign_on_gpu(
    const Problem &prob, const Data &points, index_t first, const std::vector<std::span<const double>> &medoids,
    std::span<const index_t> medoid_indices, std::vector<std::vector<index_t>> &labels,
    std::vector<core::detail::OrderedMedoidObjective> &costs, std::size_t staging_bytes)
  {
    assign_on_gpu_typed(
      prob, static_cast<std::size_t>(points.size()), [&points](std::size_t i) { return points.series(i); }, first,
      medoids, medoid_indices, labels, costs, staging_bytes, true);
  }

  /// cpu+gpu's share of the points for the GPU where no calibration block is measured (the two blocks would cover the
  /// input): the design's predicted rates at 4.19 M series of 128 steps, band 2, 25 medoid slots, FP64, on an RTX 4000
  /// Ada beside 24 threads (inferred): the CPU's lanes 55 Gcell/s, the GPU 26 Gcell/s where one thread pads its blocks
  /// from a mapped file.
  constexpr double recorded_gpu_share = 26.0 / (55.0 + 26.0);

  /// The CPU's calibration block under cpu+gpu: the last points of the pass, few, since the GPU idles while the team
  /// times them, and enough that the team's rate on them is its rate on a whole block (the smallest of 4,096, 8,192 and
  /// 16,384 within about a tenth of that rate on 65,536 points, measured on 1.1 M series of 200 to 256 steps, inferred:
  /// the machine was loaded).
  constexpr std::size_t calibration_cpu_points = 4096;

  /**
   * FastCLARA's pass on cpu+gpu, as assign_on_gpu and the CPU pass give it (each sample's labels, and its nearest
   * distances into costs[s] in point order): the GPU takes points 0 .. n_gpu - 1, the CPU's team the rest.
   */
  template <typename Pair, typename LabelT>
  core::HybridSplit assign_hybrid(
    const Problem &prob, const Data &data, const std::vector<std::span<const double>> &medoid_series,
    std::span<const index_t> medoids, std::vector<std::vector<LabelT>> &labels,
    std::vector<core::detail::OrderedMedoidObjective> &costs, const CLARAOptions &opts, const Pair &pair)
  {
    const auto n = static_cast<std::size_t>(data.size());
    const std::size_t samples = costs.size();
    const auto on_cpu = [&](index_t first, std::size_t count, std::span<double> best, bool team) {
      assign_points_cpu<data_t>(
        first, count, best, medoids, labels, prob.distance(), pair,
        [&data](index_t p) { return data.series(static_cast<std::size_t>(p)); },
        [&medoid_series](index_t j) { return medoid_series[static_cast<std::size_t>(j)]; }, team);
    };
    // The GPU's points first .. last - 1, their distances into costs.
    const auto on_gpu = [&](std::size_t first, std::size_t last) {
      assign_on_gpu_typed(
        prob, last - first, [&data, first](std::size_t i) { return data.series(first + i); },
        static_cast<index_t>(first), medoid_series, medoids, labels, costs, opts.gpu_staging_bytes, false);
    };
    const int threads = std::max(1, get_max_threads());

    core::HybridSplit split;
    split.gpu_share = opts.gpu_share;
    const std::size_t lead = std::min(clara_block_points, n); // the GPU's first block: its calibration block
    const bool calibrate = opts.gpu_share < 0 && n >= clara_block_points + calibration_cpu_points && threads > 1;
    const std::size_t tail = calibrate ? n - calibration_cpu_points : n; // the CPU's calibration block: tail .. n - 1
    std::vector<double> calibrated; // its nearest distances, [s * (n - tail) + i]
    std::size_t n_gpu = 0;
    if (calibrate) {
      using clock = std::chrono::steady_clock;
      const auto start = clock::now();
      on_gpu(0, lead);
      const auto gpu_done = clock::now();
      calibrated.resize(samples * (n - tail));
      on_cpu(static_cast<index_t>(tail), n - tail, calibrated, true);
      const std::chrono::duration<double> gpu_time = gpu_done - start, team_time = clock::now() - gpu_done;
      split.gpu_rate = gpu_time.count() > 0.0 ? static_cast<double>(lead) / gpu_time.count() : 0.0;
      split.cpu_rate = team_time.count() > 0.0
                         ? static_cast<double>(n - tail) / team_time.count() * (threads - 1) / threads
                         : 0.0;
      split.source = "calibrated";
      const double denom = split.gpu_rate + split.cpu_rate;
      const double frac = denom > 0.0 ? (split.gpu_rate / denom) : recorded_gpu_share;
      n_gpu = std::clamp(static_cast<std::size_t>(std::llround(frac * static_cast<double>(n))), lead, tail);
    } else {
      if (opts.gpu_share < 0) {
        split.gpu_share = threads <= 1 ? 1.0 : recorded_gpu_share;
        split.source = "recorded";
      }
      n_gpu = static_cast<std::size_t>(std::llround(split.gpu_share * static_cast<double>(n)));
    }
    split.gpu_share = static_cast<double>(n_gpu) / static_cast<double>(n);

    // One parallel region, nothing nested in it. Thread 0 drives the GPU's share while CPU threads run the rest.
    const std::size_t cpu_points = tail - n_gpu;
    const auto team = static_cast<std::size_t>(threads);
    const std::size_t item = std::clamp<std::size_t>((cpu_points + 4 * team - 1) / (4 * team), 256, clara_block_points);
    const std::size_t items = (cpu_points + item - 1) / item;
    std::vector<double> nearest(samples * cpu_points); // item b's at samples * b * item, [s * count + i]
    using FailureSlots = dtwc::detail::FailureSlots<std::size_t>;
    using Slot = FailureSlots::Slot;
    FailureSlots failures(team, n);
    const auto gpu_share = [&](Slot &slot) {
      std::size_t first = calibrate ? lead : 0;
      try {
        if (first < std::min(lead, n_gpu)) on_gpu(first, std::min(lead, n_gpu));
        first = lead;
        if (n_gpu > lead) on_gpu(lead, n_gpu);
      } catch (...) {
        FailureSlots::record(slot, first, std::current_exception());
      }
    };
    const auto cpu_item = [&](Slot &slot, std::size_t b) {
      const std::size_t first = n_gpu + b * item, count = std::min(item, tail - first);
      if (first > slot.failed_at) return;
      try {
        on_cpu(static_cast<index_t>(first), count, std::span<double>(nearest).subspan(samples * b * item, samples * count),
               false);
      } catch (...) {
        FailureSlots::record(slot, first, std::current_exception());
      }
    };
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
    {
      Slot &slot = failures[static_cast<std::size_t>(omp_get_thread_num())];
      if (omp_get_thread_num() == 0) gpu_share(slot);
#pragma omp for schedule(dynamic) nowait
      for (index_t b = 0; b < static_cast<index_t>(items); ++b) cpu_item(slot, static_cast<std::size_t>(b));
    }
#else
    gpu_share(failures[0]);
    for (std::size_t b = 0; b < items; ++b) cpu_item(failures[0], b);
#endif
    failures.rethrow_lowest();
    for (std::size_t b = 0; b < items; ++b) {
      const std::size_t count = std::min(item, cpu_points - b * item);
      for (std::size_t s = 0; s < samples; ++s)
        costs[s].add(std::span<const double>(nearest).subspan(samples * b * item + s * count, count));
    }
    for (std::size_t s = 0; s < samples; ++s)
      costs[s].add(std::span<const double>(calibrated).subspan(s * (n - tail), n - tail));
    return split;
  }
#else
  void say_cpu_assignment(const Problem &prob, std::size_t n_points, std::size_t n_samples, std::size_t k)
  {
    if (prob.verbose() && prob.device().first == Device::GPU)
      std::cout << "FastCLARA: assigning " << n_points << " series to " << n_samples << " samples' "
                << n_samples * k << " medoids on the CPU (Metal has no kernel for the assignment)\n";
  }
#endif

  std::vector<core::ClusteringResult> clara_pams(
    const Problem &prob, const CLARAOptions &opts, const Data &source,
    const std::vector<std::vector<index_t>> &samples, const std::vector<std::vector<index_t>> &positions,
    bool owned, std::vector<index_t> &medoids)
  {
    const auto k = static_cast<std::size_t>(opts.n_clusters);
    std::vector<core::ClusteringResult> pams(samples.size());
    medoids.resize(samples.size() * k);
    for (std::size_t s = 0; s < samples.size(); ++s) {
      Problem sub_prob("clara_subsample_" + std::to_string(s));
      sub_prob.copy_distance_settings_from(prob);
      if (prob.device().first == Device::CPU_GPU) sub_prob.set_device(Device::GPU, prob.device().second); // one fill
      if (owned)
        sub_prob.set_data(clara_sample(source, positions[s], true));
      else
        sub_prob.set_view_data(clara_sample(source, positions[s], false));
      pams[s] = fast_pam(sub_prob, opts.n_clusters, opts.max_iter, clara_pam_seed(opts, static_cast<int>(s)));
      for (std::size_t m = 0; m < k; ++m)
        medoids[s * k + m] = samples[s][static_cast<std::size_t>(pams[s].medoid_indices[m])];
    }
    return pams;
  }

} // namespace detail

std::string describe(const core::HybridSplit &split, std::size_t n_points)
{
  std::ostringstream text;
  text << "cpu+gpu: the GPU assigned the first " << std::llround(split.gpu_share * static_cast<double>(n_points))
       << " of " << n_points << " series (share " << std::setprecision(17) << split.gpu_share << " of the series, "
       << split.source;
  if (split.gpu_rate > 0)
    text << std::setprecision(4) << ": the CPU's team " << split.cpu_rate << " and the GPU " << split.gpu_rate
         << " series a second";
  text << "), the CPU's team the rest";
  return text.str();
}

namespace detail {

  template <typename CheckOpt>
  inline void check_remaining_series(CheckOpt &check, std::size_t checked, std::size_t n_points)
  {
    if (!check) return;
    check->check(checked, n_points - checked);
    check->finish();
  }

  template <typename CheckOpt>
  struct FastClaraPassState
  {
    const Problem &prob;
    const CLARAOptions &opts;
    const std::vector<core::ClusteringResult> &pams;
    std::span<const index_t> medoids;
    std::vector<core::detail::OrderedMedoidObjective> &costs;
    CheckOpt &check;
    std::optional<core::HybridSplit> &split;
    std::size_t n_points;
    std::size_t n_samples;
    Device device;
    bool gpu;
  };

  template <typename LabelT, typename CheckOpt, typename Pair, typename PairF32>
  static core::ClusteringResult fast_clara_assign_pass(
    FastClaraPassState<CheckOpt> &state, const Pair *pair, const PairF32 *pair_f32)
  {
    const auto &data = state.prob.data();
    std::vector<std::vector<LabelT>> labels(state.n_samples, std::vector<LabelT>(state.n_points));
    const auto in_blocks = [&](const auto &assign) {
      assign_in_blocks(0, state.n_points, state.costs, [&](index_t first, std::size_t n, std::span<double> best) {
        const std::size_t next = static_cast<std::size_t>(first) + n;
        if (state.check) {
          state.check->check(static_cast<std::size_t>(first), n);
          if (state.check->marked()) check_remaining_series(state.check, next, state.n_points);
        }
        try {
          assign(first, n, best);
        } catch (...) {
          check_remaining_series(state.check, next, state.n_points);
          throw;
        }
      });
    };
    if (pair_f32) {
      in_blocks([&](index_t first, std::size_t n, std::span<double> best) {
        assign_points_cpu<float>(
          first, n, best, state.medoids, labels, state.prob.distance(), *pair_f32,
          [&](index_t p) { return data.series_f32(static_cast<std::size_t>(p)); },
          [&](index_t j) { return data.series_f32(static_cast<std::size_t>(state.medoids[static_cast<std::size_t>(j)])); });
      });
    } else {
#ifdef DTWC_HAS_CUDA
      if (state.gpu) {
        // The series and the medoids are read where they lie, a view's or owned: no copy of them is made.
        std::vector<std::span<const double>> medoid_series;
        medoid_series.reserve(state.medoids.size());
        for (const index_t medoid : state.medoids) medoid_series.push_back(data.series(static_cast<std::size_t>(medoid)));
        if (state.device == Device::CPU_GPU) {
          state.split = assign_hybrid(state.prob, data, medoid_series, state.medoids, labels, state.costs, state.opts, *pair);
          if (state.prob.verbose()) std::cout << "FastCLARA " << describe(*state.split, state.n_points) << '\n';
        } else {
          assign_on_gpu_typed(
            state.prob, static_cast<std::size_t>(data.size()), [&data](std::size_t i) { return data.series(i); },
            0, medoid_series, state.medoids, labels, state.costs, state.opts.gpu_staging_bytes, true);
        }
      } else
#else
      say_cpu_assignment(state.prob, state.n_points, state.n_samples, static_cast<std::size_t>(state.opts.n_clusters));
#endif
        in_blocks([&](index_t first, std::size_t n, std::span<double> best) {
          assign_points_cpu<data_t>(
            first, n, best, state.medoids, labels, state.prob.distance(), *pair,
            [&](index_t p) { return data.series(static_cast<std::size_t>(p)); },
            [&](index_t j) { return data.series(static_cast<std::size_t>(state.medoids[static_cast<std::size_t>(j)])); });
        });
    }

    if (state.check) state.check->finish();
    return clara_winner(state.pams, state.medoids, labels, state.costs);
  }

} // namespace detail

core::ClusteringResult fast_clara(Problem &prob, const CLARAOptions &opts)
{
  detail::validate_clara_request(prob, opts);
  const dtwc::detail::DeviceScope device_scope(prob, "fast_clara", Method::CLARA);

  const auto plan = detail::resolve_clara_plan(prob.size(), opts, "fast_clara");
  const index_t N = plan.n_points;
  const index_t sample_size = plan.sample_size;

  // If sample_size >= N, just run FastPAM on the full dataset.
  if (sample_size >= N) {
    return fast_pam(
      prob, opts.n_clusters, opts.max_iter, detail::clara_pam_seed(opts, 0));
  }

  // The parent's series are checked as the pass reads them, on the CPU (Problem::SeriesCheck): the empty series and
  // the band first, the samples' rows before the PAMs, each block of points just before it is assigned, so a mapped
  // file is read once; the verdict, type and text are dtw_function()'s, only later. A GPU checks them all first, as
  // dtw_function() does: CUDA's assignment packs and uploads the parent's series inside its call, where no block can
  // be checked (and Metal fills copies of the samples whatever the parent holds).
  const Device device = prob.device().first;
  const bool gpu = uses_gpu(device); // cpu+gpu checks as the GPU does: its GPU share reads the series inside its call
  const bool f32 = prob.data().is_f32() && !gpu; // a GPU refuses Float32 series in that check
  std::optional<Problem::SeriesCheck> check;
  if (!gpu) check.emplace(prob.series_check(f32 ? "Problem::dtw_function_f32" : "Problem::dtw_function", f32));
  const auto *const pair = f32 ? nullptr : check ? &prob.dtw_function(*check) : &prob.dtw_function();
  const auto *const pair_f32 = f32 ? &prob.dtw_function_f32(*check) : nullptr;

  // All samples first, from one engine; each PAM on a view of its series, which CUDA's fill reads through spans too (a
  // copy on Metal, whose fill uploads owned series).
  const auto samples = detail::draw_clara_samples(N, sample_size, opts);
  const auto n_points = static_cast<std::size_t>(N);
  // The pass stops at the first entirely-NaN series marked (Interpolate), whose distances throw, and at an error the
  // PAMs or a block's assignment raise on values the check takes (a distance that overflows): the series from
  // `checked` on are checked and finish() runs, so a refusal of dtw_function()'s check comes before that error.
  if (check) {
    check->check_rows(detail::sample_union(samples));
    if (check->marked()) detail::check_remaining_series(check, 0, n_points); // before the PAMs, whose fills would refuse it first
  }
  std::vector<index_t> medoids; // sample s's medoid m is slot s * k + m
  std::vector<core::ClusteringResult> pams;
  try {
#ifdef DTWC_HAS_CUDA
    constexpr bool copies = false;
#else
    const bool copies = gpu;
#endif
    pams = detail::clara_pams(prob, opts, prob.data(), samples, samples, copies, medoids);
  } catch (...) {
    detail::check_remaining_series(check, 0, n_points);
    throw;
  }

  // One pass: every point against the medoids of every sample. Use compact labels (uint8_t/uint16_t) when k fits.
  std::vector<core::detail::OrderedMedoidObjective> costs(samples.size());
  std::optional<core::HybridSplit> split;
  detail::FastClaraPassState<decltype(check)> pass_state{
    prob, opts, pams, medoids, costs, check, split, n_points, samples.size(), device, gpu
  };
  core::ClusteringResult result =
    opts.n_clusters <= 256
      ? detail::fast_clara_assign_pass<std::uint8_t>(pass_state, pair, pair_f32)
      : (opts.n_clusters <= 65536
           ? detail::fast_clara_assign_pass<std::uint16_t>(pass_state, pair, pair_f32)
           : detail::fast_clara_assign_pass<index_t>(pass_state, pair, pair_f32));
  result.hybrid = split;
  // The sample_size >= N branch above delegates to fast_pam, which publishes too.
  prob.set_result(result);
  return result;
}

} // namespace dtwc::algorithms

std::size_t dtwc::core::detail::clara_assign_scratch(bool release) noexcept
{
  return held_bytes(release, dtwc::algorithms::detail::assign_table(),
                    dtwc::algorithms::detail::assign_panel<float>().rows,
                    dtwc::algorithms::detail::assign_panel<data_t>().rows);
}
