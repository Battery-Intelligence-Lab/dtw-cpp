/**
 * @file config.cpp
 * @brief cli::bind(), the one key table of dtwc::Config, and the text forms built on it.
 *
 * @details Config files, TOML or YAML, are read by dtwc::cli::ConfigFile
 * (config_file.hpp), which bind() installs, so both formats take the same keys
 * and CLI11 keeps precedence (a flag beats the file) and the unknown-key error.
 *
 * @author Volkan Kumtepeli
 * @date 24 Sep 2026
 */

#include "config.hpp"

#include "config_file.hpp"

#include <CLI/CLI.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace dtwc {
namespace {

/// A bound field as config text: the default `--help` shows and the value
/// to_config_text() writes.
template <class T>
std::string text_of(const T &value)
{
  if constexpr (std::is_same_v<T, bool>) {
    return value ? "true" : "false";
  } else if constexpr (std::is_same_v<T, char>) {
    return value == '\0' ? std::string{} : std::string(1, value);
  } else if constexpr (std::is_same_v<T, double>) {
    return shortest_text(value);
  } else if constexpr (std::is_integral_v<T>) {
    return std::to_string(value);
  } else {
    return value;
  }
}

/// Format a string value as a quoted TOML basic string with control-byte escapes
/// and verbatim UTF-8 bytes so TOML parsers never read "nan", "true", or digits
/// as non-strings.
std::string quote_toml_string(const std::string &text)
{
  std::string quoted = "\"";
  for (const char c : CLI::detail::add_escaped_characters(text)) { // \b \t \n \f \r " and backslash
    const auto byte = static_cast<unsigned char>(c);
    if (byte < 0x20 || byte == 0x7f) {
      std::array<char, 8> code{};
      std::snprintf(code.data(), code.size(), "\\u%04x", static_cast<unsigned>(byte));
      quoted += code.data();
    } else {
      quoted += c;
    }
  }
  return quoted + '"';
}

/// The text of a number, put as CLI11 reads it right. It reads an empty one, such as an unset shell variable's, as 0: here
/// that is an error. It reads the integers "010" and "0_10" as octal: digits here are decimal, so leading zeros and the
/// separators go.
template <class T>
std::string read_number(std::string &text)
{
  CLI::detail::trim(text); // as CLI11's conversion does
  if constexpr (std::is_integral_v<T>) {
    const std::size_t first = !text.empty() && (text[0] == '-' || text[0] == '+') ? 1 : 0;
    if (text.find_first_not_of("0123456789_'", first) == std::string::npos) {
      std::erase_if(text, [](char c) { return c == '_' || c == '\''; });
      while (first + 1 < text.size() && text[first] == '0') text.erase(first, 1);
    }
  }
  return text.empty() ? "it takes a number, and the value given is empty" : "";
}

/// Binds `field` under `flags`; its text is rendered from the field.
template <class T>
CLI::Option *key(CLI::App &app, const std::string &flags, T &field, const std::string &help,
                 std::set<const CLI::Option *> *string_options = nullptr)
{
  CLI::Option *option = nullptr;
  if constexpr (std::is_same_v<T, bool>)
    option = app.add_flag(flags, field, help);
  else
    option = app.add_option(flags, field, help);
  if (string_options != nullptr && (std::is_same_v<T, std::string> || std::is_same_v<T, char>))
    string_options->insert(option);
  if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool> && !std::is_same_v<T, char>)
    option->transform(CLI::Validator(read_number<T>, ""));
  return option->default_function([&field] { return text_of(field); })->capture_default_str();
}

/// CLI11's view of a Name table: every spelling onto its canonical name.
template <class E, std::size_t N>
std::map<std::string, std::string> choices(const Name<E> (&table)[N])
{
  std::map<std::string, std::string> spellings;
  for (const auto &entry : table) spellings.emplace(entry.text, name_of(table, entry.value));
  return spellings;
}

/// Binds an enum field: CLI11 maps each spelling, ignoring case, to its
/// canonical name, which parse_name() turns into the value. A spelling CLI11 does
/// not know passes through unchanged, so parse_name() refuses it with its own message.
template <class E, std::size_t N>
CLI::Option *key(CLI::App &app, const std::string &flags, E &field, const Name<E> (&table)[N],
                 std::string_view what, const std::string &help,
                 std::set<const CLI::Option *> *string_options = nullptr)
{
  CLI::Option *option = app
                          .add_option_function<std::string>(
                            flags, [&field, &table, what](const std::string &text) {
                              field = parse_name(table, text, what);
                            }, help)
                          ->transform(CLI::Transformer(choices(table), CLI::ignore_case))
                          ->default_function([&field, &table] { return std::string(name_of(table, field)); })
                          ->capture_default_str();
  if (string_options != nullptr) string_options->insert(option);
  return option;
}

/// A value as a config-file token that CLI11's reader reads back unchanged.
std::string config_value(const std::string &text)
{
  if (std::all_of(text.begin(), text.end(), [](char c) { return std::isprint(static_cast<unsigned char>(c)) != 0; }))
    return CLI::detail::convert_arg_for_ini(text);
  return quote_toml_string(text);
}

void warn_deprecated(std::string_view old_flag, std::string_view new_flag)
{
  std::cerr << "[dtwc] warning: '" << old_flag << "' is deprecated, use '" << new_flag << "' instead\n";
}

std::string check_positive_int(std::string &text)
{
  long long v = 0;
  const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
  if (ec == std::errc{} && ptr == text.data() + text.size() && v < 1)
    return "must be a positive integer (>= 1), got " + text;
  return {};
}

std::string check_non_negative_int(std::string &text)
{
  long long v = 0;
  const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
  if (ec == std::errc{} && ptr == text.data() + text.size() && v < 0)
    return "must be a non-negative integer (>= 0), got " + text;
  return {};
}

/// v1.0.0's `--Nc i..j` clustered once per number of clusters in a range; a run takes one.
std::string one_number_of_clusters(std::string &text)
{
  if (const auto dots = text.find(".."); dots != std::string::npos)
    throw InvalidInput("-k/--n-clusters takes one number of clusters; '" + text
                       + "' is v1.0.0's range form (--Nc i..j), which ran once per k. Run dtwc_cl once per k instead: -k "
                       + text.substr(0, dots) + ", ..., -k " + text.substr(dots + 2) + ".");
  return {};
}

/// v1.0.0's spellings of the option `canonical`, hidden from --help. Each warns
/// and hands its value to that option, through its conversion and checks, unless
/// the option was given itself: the canonical spelling wins. Typed on the command
/// line, a spelling beats a config file's value, as every flag does.
void v1_spellings(CLI::App &app, const std::shared_ptr<const cli::ConfigFile> &file,
                  const std::string &canonical, std::initializer_list<const char *> spellings)
{
  CLI::Option *option = app.get_option(canonical);
  for (const std::string spelling : spellings)
    app
      .add_option_function<std::string>(
        spelling,
        [option, spelling, file](const std::string &value) {
          warn_deprecated(spelling, option->get_name());
          const bool typed = file->given(spelling); // on the command line, beside a config file
          if (typed ? file->given(option->get_name()) : option->count() > 0) return;
          option->clear(); // a typed spelling replaces the file's value
          option->add_result(value);
          option->run_callback();
          // From a file, still "not given": a config file applies a key only to an
          // option no one gave, so its canonical key, read after this one, must still win.
          if (!typed) option->clear();
        },
        "v1.0.0 spelling of " + option->get_name())
      ->group("");
}

std::set<const CLI::Option *> bind_options(CLI::App &app, Config &config)
{
  std::set<const CLI::Option *> string_options;
  app.set_config("--config", "", "Read TOML or YAML configuration file");
  const auto file = std::make_shared<cli::ConfigFile>(&app);
  app.config_formatter(file);
  // A key CLI11 cannot map to an option is a typo, not a comment.
  app.allow_config_extras(CLI::config_extras_mode::error);

  // Input and output
  key(app, "-i,--input", config.input, "Input file (CSV, Parquet, Arrow IPC) or folder", &string_options);
  key(app, "-o,--output", config.output, "Output directory", &string_options);
  key(app, "--name", config.name, "Problem name, used in output filenames (default: the input's file or folder name)",
      &string_options);
  key(app, "--column", config.column, "Column name to use as time series (Parquet only)", &string_options);
  key(app, "--dtype,--data-precision,--data-type", config.dtype, core::precision_names, "dtype",
      "Series data type: float64 (default, full precision) or float32 (2x memory saving) (aliases: f32, f64, "
      "float, double)",
      &string_options);
  key(app, "--matrix-dtype", config.matrix_dtype, core::precision_names, "matrix dtype",
      "Distance matrix value type: float64 (default) or float32 (half the memory; each distance rounded to a float, "
      "which can change costs, scores and medoids) (aliases: f32, f64, float, double)",
      &string_options);
  app.add_option_function<std::string>(
       "--ram-limit", [&config](const std::string &text) { config.ram_limit = parse_ram_limit(text, "--ram-limit"); },
       "Memory the run plans for (e.g. 2G, 500M, 128G); 0: automatic, 90% of the memory available. A reserve for "
       "the threads, then the series and the distance matrix: it sets the threads, when the matrix is mapped to a "
       "file and when Parquet and Arrow IPC series stream through clara")
    ->default_function([&config] { return text_of(config.ram_limit); })
    ->capture_default_str();

  // Clustering
  // 0, the default, is "not given": the run refuses it, and to_config_text() writes it.
  key(app, "-k,--n-clusters", config.k, "Number of clusters (required)")
    ->check(CLI::Validator(one_number_of_clusters, ""));
  key(app, "-m,--method", config.method, method_names, "method",
      "Clustering method: auto, pam, onebatch, clara, kmedoids, mip, lrcore, hierarchical, tadpole",
      &string_options);
  key(app, "-b,--band", config.band, "Sakoe-Chiba band width (-1 = full DTW)");
  key(app, "--metric", config.metric, core::metric_names, "metric", "Distance metric: l1, euclidean, squared_euclidean",
      &string_options);
  key(app, "--variant", config.variant.variant, core::variant_names, "variant",
      "DTW variant: standard, ddtw, wdtw, adtw, softdtw, msm, twe", &string_options);
  key(app, "--max-iter", config.max_iter, "Maximum iterations");
  key(app, "--n-init", config.n_init, "Number of random restarts (PAM/kMedoids)")
    ->check(CLI::Validator(check_positive_int, ""));
  key(app, "--dc", config.tadpole_dc, "TADPole density cutoff distance (default: auto-select)");

  // DTW variant parameters
  key(app, "--wdtw-g", config.variant.wdtw_g, "WDTW logistic weight steepness");
  key(app, "--adtw-penalty", config.variant.adtw_penalty, "ADTW non-diagonal step penalty");
  key(app, "--sdtw-gamma", config.variant.sdtw_gamma, "Soft-DTW smoothing parameter");
  key(app, "--msm-c", config.variant.msm_c, "MSM split/merge cost (default 1.0)");
  key(app, "--twe-nu", config.variant.twe_nu, "TWE stiffness nu (default 0.001)");
  key(app, "--twe-lambda", config.variant.twe_lambda, "TWE edit penalty lambda (default 1.0)");
  key(app, "--mv-mode", config.variant.mv_mode, core::mv_mode_names, "mv mode",
      "Multivariate mode (ndim>1): dependent, independent", &string_options);
  key(app, "--missing-strategy", config.missing, core::missing_strategy_names, "missing strategy",
      "Missing-data strategy: error, zero_cost, arow, interpolate", &string_options);

  // CLARA and OneBatchPAM; one seed for every stochastic method and MIP warm starts
  key(app, "--sample-size", config.sample_size, "CLARA subsample size (-1 = auto)");
  key(app, "--n-samples", config.n_samples, "CLARA number of subsamples");
  key(app, "--seed", config.seed, "Random seed for stochastic clustering and MIP warm starts");
  key(app, "--batch-size", config.batch_size, "OneBatchPAM fixed objective batch size (-1 = logarithmic auto)");
  key(app, "--linkage", config.linkage, algorithms::linkage_names, "linkage",
      "Hierarchical linkage: single, complete, average", &string_options);

  // CSV parsing
  key(app, "--skip-rows", config.skip_rows, "Number of header rows to skip")
    ->check(CLI::Validator(check_non_negative_int, ""));
  key(app, "--skip-cols", config.skip_cols, "Number of leading columns to skip")
    ->check(CLI::Validator(check_non_negative_int, ""));
  CLI::Option *delimiter_opt = app.add_option_function<std::string>(
       "--delimiter",
       [&config](const std::string &text) {
         if (text.size() > 1)
           throw InvalidInput("--delimiter takes one character, or \"\" to infer it from the file extension; got '"
                              + text + "'.");
         config.delimiter = text.empty() ? '\0' : text.front();
       },
       "CSV field delimiter, one character (default: inferred from the file extension)")
    ->default_function([&config] { return text_of(config.delimiter); })
    ->capture_default_str();
  string_options.insert(delimiter_opt);

  // Distance matrix and checkpoints
  key(app, "--dist-matrix", config.dist_matrix, "Path to precomputed distance matrix CSV", &string_options);
  key(app, "--not-computed", config.not_computed, core::not_computed_names, "not-computed mark",
      "What marks a pair --dist-matrix never computed: nan (an empty field or NaN), negative (also any value below 0, "
      "as v1.0.0 wrote -1)",
      &string_options);
  key(app, "--checkpoint", config.checkpoint, "Checkpoint directory: <name>.dtwm is saved there and resumed from",
      &string_options);
  key(app, "--checkpoint-interval", config.checkpoint_interval,
      "Needs --checkpoint: save the checkpoint every N filled distance-matrix rows (0: at the end)");

  // MIP solver
  key(app, "--solver", config.solver, solver_names, "solver", "MIP solver: highs, gurobi", &string_options);
  key(app, "--mip-gap", config.mip.mip_gap, "MIP optimality gap tolerance (default: 1e-5)");
  key(app, "--time-limit", config.mip.time_limit_sec, "MIP solver time limit in seconds (-1 = unlimited)");
  app.add_flag_function(
       "--no-warm-start", [&config](std::int64_t count) { config.mip.warm_start = count <= 0; },
       "Disable FastPAM warm start for MIP")
    ->default_function([&config] { return text_of(!config.mip.warm_start); })
    ->capture_default_str();
  key(app, "--numeric-focus", config.mip.numeric_focus, "Gurobi NumericFocus (0-3, default: 1)");
  key(app, "--mip-focus", config.mip.mip_focus, "Gurobi MIPFocus (0-3, default: 2)");
  key(app, "--verbose-solver", config.mip.verbose_solver, "Show MIP solver log output");
  key(app, "--lr-max-nodes", config.mip.lr_max_nodes, "Branch-and-bound node cap of --method lrcore");

  // Compute device
  CLI::Option *device_opt = app.add_option_function<std::string>(
       "-d,--device",
       [&config](const std::string &text) {
         const auto [device, index] = dtwc::detail::parse_device(text);
         config.device = device;
         config.device_index = index;
       },
       "Compute device: cpu, gpu, gpu:N (cuda and cuda:N are the same), cpu+gpu, cpu+gpu:N (FastCLARA's pass and "
       "the distance matrix's fill split between the CPU and a CUDA GPU)")
    ->default_function([&config] { return device_text(config); })
    ->capture_default_str();
  string_options.insert(device_opt);
  key(app, "--gpu-precision,--gpu-dtype", config.gpu_precision, gpu_precision_names, "gpu precision",
      "GPU kernel precision: auto (default), float32/f32/fp32, float64/f64/fp64/double", &string_options);
  key(app, "--gpu-share", config.gpu_share,
      "cpu+gpu: the GPU's share of the work, in [0, 1]; -1 (default) measures it at the start of the work. A "
      "forced share repeats a run; any other device refuses one");
  key(app, "--fallback", config.fallback,
      "Run on the CPU a GPU request that cannot be honoured (no GPU backend or device, a variant, missing-data strategy "
      "or precision the kernels lack, a method with no GPU path), saying so on stderr and in the report; without it "
      "that request exits 1");

  key(app, "-v,--verbose", config.verbose, "Verbose output");
  app.add_flag_function(
       "--no-report", [&config](std::int64_t count) { config.report = count <= 0; },
       "Write no run report (<name>_report.txt: the run's machine, memory plan, stages and result, in plain text)")
    ->default_function([&config] { return text_of(!config.report); })
    ->capture_default_str();

  // v1.0.0's spellings (its --method values kMedoids and MIP read already, case aside).
  v1_spellings(app, file, "--n-clusters", { "--Nc", "--clusters", "--number_of_clusters" });
  v1_spellings(app, file, "--name", { "--probName" });
  v1_spellings(app, file, "--input", { "--in" });
  v1_spellings(app, file, "--output", { "--out" });
  v1_spellings(app, file, "--skip-rows", { "--skipRows" });
  v1_spellings(app, file, "--skip-cols", { "--skipCols", "--skipColumns" });
  v1_spellings(app, file, "--max-iter", { "--maxIter", "--iter" });
  v1_spellings(app, file, "--n-init", { "--repeat", "--Nrepeat", "--Nrepetition", "--Nrep" });
  v1_spellings(app, file, "--solver", { "--mip_solver", "--mipSolver" });
  v1_spellings(app, file, "--band", { "--bandwidth", "--bandw", "--bandlength" });
  v1_spellings(app, file, "--dist-matrix", { "--distMat", "--distance_matrix", "--distances" });
  return string_options;
}

} // namespace

namespace cli {

void bind(CLI::App &app, Config &config)
{
  (void)bind_options(app, config);
}

} // namespace cli

std::string shortest_text(double value)
{
  std::array<char, 32> buffer{}; // the shortest round-trip form of a double is at most 24 characters
  return std::string(buffer.data(), std::to_chars(buffer.data(), buffer.data() + buffer.size(), value).ptr);
}

std::string to_config_text(const Config &config)
{
  Config bound = config; // bind() takes a mutable Config; rendering only reads it
  CLI::App app;
  const std::set<const CLI::Option *> string_options = bind_options(app, bound);
  std::string text;
  for (const CLI::Option *option : app.get_options()) {
    // --help and --config are not keys; group "" holds the deprecated spellings.
    if (!option->get_configurable() || option->get_group().empty()) continue;
    const std::string raw = option->get_default_str();
    text += option->get_single_name() + " = "
            + (string_options.contains(option) ? quote_toml_string(raw) : raw) + '\n';
  }
  return text;
}

Config parse_config(const std::vector<std::pair<std::string, std::string>> &pairs)
{
  Config config;
  if (pairs.empty()) return config;
  std::string text;
  for (const auto &[name, value] : pairs) {
    std::string key_name = name;
    for (char &c : key_name) {
      if (c == '_') c = '-';
      // No option name has any other character, and one could start a value, a
      // comment or a second line: reject it as CLI11 rejects an unknown key.
      else if (std::isalnum(static_cast<unsigned char>(c)) == 0 && c != '-')
        throw InvalidInput("INI was not able to parse " + name);
    }
    text += key_name + " = " + config_value(value) + '\n';
  }

  CLI::App app;
  cli::bind(app, config);
  std::istringstream stream(text);
  try {
    app.parse_from_stream(stream);
  } catch (const CLI::Error &error) {
    throw InvalidInput(error.what());
  }
  return config;
}

} // namespace dtwc
