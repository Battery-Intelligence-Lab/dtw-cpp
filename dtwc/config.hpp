/**
 * @file config.hpp
 * @brief dtwc::Config — every setting of one clustering run, keyed by the CLI long names —
 *        and apply(), which hands its clustering settings to a Problem.
 *
 * @details The command line, a TOML or YAML config file, Python keywords and
 * MATLAB name-value pairs are four spellings of one Config. Its member
 * initialisers are the library's defaults (dtwc_cl sets `output` to "./results"). The settings that describe the
 * clustering (distance, method, solver, device) reach a Problem through
 * apply(); the file options (input, output, checkpoint, ...) are run()'s, in
 * cli/run.hpp, and the text forms (cli::bind, parse_config, to_config_text)
 * are the CLI's, in cli/config.hpp.
 *
 * @author Volkan Kumtepeli
 * @date 24 Sep 2026
 */

#pragma once

#include "Problem.hpp" // MIPSettings
#include "algorithms/hierarchical.hpp"
#include "base/env.hpp"
#include "base/settings.hpp"
#include "core/dtw_options.hpp"
#include "core/storage.hpp"
#include "enums/Method.hpp"
#include "enums/Solver.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace dtwc {

/// Complete configuration for a clustering or distance run (shared across CLI, TOML/YAML, C++, Python, and MATLAB).
struct Config
{
  // Input and storage
  std::string input;                     ///< `--input`: CSV, Parquet, Arrow IPC, or a folder.
  std::string column;                    ///< `--column`: Parquet column holding the series.
  index_t skip_rows = 0;                 ///< `--skip-rows`
  index_t skip_cols = 0;                 ///< `--skip-cols`
  char delimiter = '\0';                 ///< `--delimiter`; '\0' infers it from the extension.
  core::Precision dtype = core::Precision::Float64; ///< `--dtype`
  /// `--ram-limit`: the memory the run plans for, in bytes (run(): a reserve for its threads, the series and the
  /// matrix in what is left); 0 = automatic, 90 % of what the process may use (core::memory_budget). A plan, not a
  /// cap: a run may use about a tenth more, more with series longer than planned, and the program's own few
  /// megabytes lie outside the plan.
  std::size_t ram_limit = 0;
  /// `--matrix-dtype`: the width of the distance matrix's values, float64 (default) or float32 (half the memory,
  /// each distance rounded to the nearest float); not `dtype`'s, the series'.
  core::Precision matrix_dtype = core::Precision::Float64;
  std::string dist_matrix;               ///< `--dist-matrix`: precomputed distance-matrix CSV.
  core::NotComputed not_computed = core::NotComputed::NaN; ///< `--not-computed`: what marks a pair it never computed
  // Method
  Method method = Method::Auto;          ///< `--method`
  index_t k = 0;                         ///< `--n-clusters`, required: 0 = not given
  int max_iter = 100;                    ///< `--max-iter`
  int n_init = 1;                        ///< `--n-init`
  std::uint64_t seed = settings::DEFAULT_RANDOM_SEED; ///< `--seed`
  index_t sample_size = -1;              ///< `--sample-size` (CLARA; -1 = auto)
  int n_samples = 5;                     ///< `--n-samples` (CLARA)
  index_t batch_size = -1;               ///< `--batch-size` (OneBatchPAM; -1 = auto)
  algorithms::Linkage linkage = algorithms::Linkage::Average; ///< `--linkage`
  double tadpole_dc = -1.0;              ///< `--dc` (TADPole; -1 = auto)
  // Distance
  int band = -1;                         ///< `--band` (-1 = full DTW)
  core::MetricType metric = core::MetricType::L1; ///< `--metric`
  core::DTWVariantParams variant;        ///< `--variant`, `--mv-mode` and the variant parameters
  core::MissingStrategy missing = core::MissingStrategy::Error; ///< `--missing-strategy`
  // Device
  Device device = Device::CPU;           ///< `--device`
  int device_index = 0;                  ///< N of `--device gpu:N`
  GpuPrecision gpu_precision = GpuPrecision::Auto; ///< `--gpu-precision`
  /// `--gpu-share`: the GPU's share of the work `cpu+gpu` splits (Problem::set_gpu_share); -1 measures it, a value in
  /// [0, 1] forces it. Any other device refuses a forced one.
  double gpu_share = -1.0;
  /// `--fallback`: a GPU request that cannot be honoured (no GPU backend or device, a variant, missing-data strategy,
  /// precision or number of features the kernels lack, a method with no GPU path) runs on the CPU instead of raising
  /// DeviceError, with one line on stderr and the run report saying so. Per call: not part of the process-wide
  /// dtwc::device(). A failure once the GPU has begun is an error either way.
  bool fallback = false;
  // Solver
  Solver solver = Solver::HiGHS;         ///< `--solver`
  MIPSettings mip;                       ///< `--mip-gap`, `--time-limit`, `--lr-max-nodes`, ...
  // Checkpoint
  std::string checkpoint;                ///< `--checkpoint` directory
  int checkpoint_interval = 0;           ///< `--checkpoint-interval` (0 = at the end only)
  // Output
  std::string output;                    ///< `--output` ("" = write nothing; dtwc_cl defaults to "./results")
  std::string name;                      ///< `--name` ("" = the input's file or folder name)
  bool verbose = false;                  ///< `--verbose`
  /// `--no-report` makes it false: no run report, neither Result::report()'s text nor `<name>_report.txt`.
  bool report = true;

  /// Set `input` portably from a filesystem::path (encoded as UTF-8).
  Config &set_input(const std::filesystem::path &path);
  /// Set `output` portably from a filesystem::path (encoded as UTF-8).
  Config &set_output(const std::filesystem::path &path);
  /// Set `checkpoint` portably from a filesystem::path (encoded as UTF-8).
  Config &set_checkpoint(const std::filesystem::path &path);
  /// Set `dist_matrix` portably from a filesystem::path (encoded as UTF-8).
  Config &set_dist_matrix(const std::filesystem::path &path);
};

/// `device` as to_config_text() writes it and detail::parse_device() reads it
/// back: cpu, gpu, gpu:N, cpu+gpu, cpu+gpu:N (N the GPU index when it is not 0).
inline std::string device_text(const Config &config)
{
  std::string text = to_string(config.device);
  if (uses_gpu(config.device) && config.device_index != 0) text += ':' + std::to_string(config.device_index);
  return text;
}

/// A byte count as every language takes `ram_limit`: 2G, 500M, 1.5GiB or
/// 1073741824; "" and 0 are 0, automatic. Units are binary and case-insensitive,
/// and a fraction of a byte rounds up, so a nonzero value never reads as 0.
/// @throws InvalidInput naming `key` (--ram-limit, ram_limit, RamLimit) for
///         anything else.
std::size_t parse_ram_limit(const std::string &text, std::string_view key);

/// Hand `prob` the settings of `config` that describe the clustering: the
/// distance, the method and its controls, the MIP solver and settings, the
/// device, the matrix dtype, the memory limit and verbose. The Problem checks each as it takes it;
/// `name` and the file options (input, output, checkpoint, dtype, ...) are not read.
/// With `config.fallback` the Problem keeps a GPU request it cannot honour, and computes on the CPU where a fill or a
/// method starts (Problem::set_device); without it the refusals below are raised here.
/// @throws InvalidInput for a value outside its domain or a distance no kernel
///         implements; SolverError for gurobi on a build without Gurobi;
///         DeviceError (GpuRefusal) for gpu on a build without a GPU backend, and for
///         onebatch or tadpole on a GPU (they compute on the CPU as they go);
///         InvalidInput for a gpu_share outside [0, 1] (-1 apart) and for a
///         forced one on a device other than cpu+gpu.
void apply(const Config &config, Problem &prob);

} // namespace dtwc
