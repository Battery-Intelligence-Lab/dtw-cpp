/**
 * @file dtwc_mex.cpp
 * @brief MATLAB MEX gateway for DTWC++: one entry point, mexFunction, that dispatches on a command string.
 *
 * @details Uses the legacy C MEX API (mex.h / matrix.h) with R2018a+
 *          interleaved complex (mxGetDoubles). mexLock() prevents DLL unload
 *          while handle objects exist. mexAtExit drains all handles.
 *
 *          The commands are the branches of mexFunction at the end of this file.
 *
 * @author Volkan Kumtepeli
 * @date 02 Apr 2026
 */

#include "mex.h"
#include "matrix.h"

#ifdef DTWC_MEX_MATLAB_LIBOMP
// On macOS this MEX runs on the libomp MATLAB ships, and on Windows with clang on
// its libiomp5md (bindings/matlab/CMakeLists.txt). Neither has
// __kmpc_dispatch_deinit, which Clang calls after every dynamic or guided loop:
// R2026a's libomp predates it, so dyld refused to load the MEX, and libiomp5md
// leaves it undefined at link time. LLVM's host runtime gives it an empty body in
// every release that has it (19.1.0 to 23.1.1, openmp/runtime/src/kmp_dispatch.cpp),
// so this is the same behaviour.
extern "C" void __kmpc_dispatch_deinit(void * /*loc*/, int /*gtid*/) {}
#endif

#include "../../dtwc/dtwc.hpp"
#include "../../dtwc/cli/run.hpp" // dtwc::run_name: the name a run gives its files
#include "../../dtwc/base/env.hpp"       // detail::parse_device: the device-name grammar
#include "../../dtwc/base/error.hpp"     // dtwc::InvalidInput/SolverError/DeviceError/IOError
#include "../../dtwc/test_api.hpp"       // dtwc::test::parallelisation()/gpu()
#include "../../dtwc/base/names.hpp"     // parse_name over the C++ name tables

#include <string>
#include <vector>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <unordered_map>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <algorithm>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

// =========================================================================
//  HandleManager: counter-based handle map for shared_ptr<T>
// =========================================================================

inline size_t &live_mex_handle_count()
{
  static size_t count = 0;
  return count;
}

inline void on_mex_handle_added()
{
  if (live_mex_handle_count()++ == 0) mexLock();
}

inline void on_mex_handle_removed(size_t n = 1)
{
  size_t &total = live_mex_handle_count();
  if (total == 0) return;
  total = (n >= total) ? 0 : (total - n);
  if (total == 0) mexUnlock();
}

template <typename T>
class HandleManager
{
  static std::unordered_map<uint64_t, std::shared_ptr<T>> map_;
  static uint64_t counter_;

public:
  static uint64_t create(std::shared_ptr<T> obj)
  {
    uint64_t h = ++counter_;
    map_.emplace(h, std::move(obj));
    on_mex_handle_added();
    return h;
  }

  static std::shared_ptr<T> &get(uint64_t h)
  {
    auto it = map_.find(h);
    if (it == map_.end())
      throw std::invalid_argument("Invalid handle: " + std::to_string(h));
    return it->second;
  }

  static void destroy(uint64_t h)
  {
    if (map_.erase(h) > 0) on_mex_handle_removed(1);
  }

  static void drain()
  {
    const size_t n = map_.size();
    map_.clear();
    if (n > 0) on_mex_handle_removed(n);
  }
};

template <typename T>
std::unordered_map<uint64_t, std::shared_ptr<T>> HandleManager<T>::map_;
template <typename T>
uint64_t HandleManager<T>::counter_ = 0;

// =========================================================================
//  Input validation guards (throw std::invalid_argument -> dtwc:invalidArgument
//  before mxGetDoubles/mxGetSingles, which return NULL on the wrong class)
// =========================================================================

/// Require an argument that is present, real and full (non-sparse): what every numeric
/// argument has in common. Throws std::invalid_argument BEFORE any data access.
static void require_real_full(const mxArray *mx, const char *arg_name)
{
  if (mx == nullptr)
    throw std::invalid_argument(std::string(arg_name) + ": argument is missing.");
  if (mxIsComplex(mx))
    throw std::invalid_argument(std::string(arg_name) + " must be real, not complex.");
  if (mxIsSparse(mx))
    throw std::invalid_argument(std::string(arg_name) + " must be a full (non-sparse) array.");
}

/// Require a full (non-sparse), real, non-empty, <=2-D array of class double, or
/// single for T = float. Throws std::invalid_argument BEFORE any data access.
template <typename T = double>
static void require_real(const mxArray *mx, const char *arg_name)
{
  constexpr bool single = std::is_same_v<T, float>;
  const std::string type = single ? "single" : "double";
  require_real_full(mx, arg_name);
  if (single ? !mxIsSingle(mx) : !mxIsDouble(mx))
    throw std::invalid_argument(std::string(arg_name) + " must be of class '" + type + "' (got '"
                                + std::string(mxGetClassName(mx)) + "'); convert with " + type + "(...) in MATLAB.");
  if (mxIsEmpty(mx))
    throw std::invalid_argument(std::string(arg_name) + " must not be empty.");
  if (mxGetNumberOfDimensions(mx) != 2)
    throw std::invalid_argument(std::string(arg_name) + " must be 1-D or 2-D (got an N-D array).");
}

/// Require a label vector: real, non-empty, full, class int32 OR double.
/// The ARI/NMI entry points intentionally accept both int32 and double labels.
static void require_label_vector(const mxArray *mx, const char *arg_name)
{
  require_real_full(mx, arg_name);
  if (!mxIsInt32(mx) && !mxIsDouble(mx))
    throw std::invalid_argument(std::string(arg_name) + " must be an int32 or double vector (got '"
                                + std::string(mxGetClassName(mx)) + "').");
  if (mxIsEmpty(mx))
    throw std::invalid_argument(std::string(arg_name) + " must not be empty.");
}

// =========================================================================
//  Helpers: MATLAB <-> C++ type conversion
// =========================================================================

/// The values of a real array of class double, or single for T = float.
template <typename T>
static T *real_data(const mxArray *mx)
{
  if constexpr (std::is_same_v<T, float>)
    return mxGetSingles(mx);
  else
    return mxGetDoubles(mx);
}

/// MATLAB double vector/row -> std::vector<double>
static std::vector<double> to_std_vector(const mxArray *mx, const char *arg_name = "input")
{
  require_real(mx, arg_name);
  const double *data = mxGetDoubles(mx);
  size_t n = mxGetNumberOfElements(mx);
  return std::vector<double>(data, data + n);
}

/// MATLAB N x L matrix -> vector of series (each row is one series), of class
/// double, or single for T = float
template <typename T>
static std::vector<std::vector<T>> matrix_to_series(const mxArray *mx, const char *arg_name = "data")
{
  require_real<T>(mx, arg_name);
  size_t N = mxGetM(mx); // rows = number of series
  size_t L = mxGetN(mx); // cols = series length
  const T *data = real_data<T>(mx);

  // MATLAB is column-major: data[row + col*N]
  std::vector<std::vector<T>> series(N, std::vector<T>(L));
  for (size_t i = 0; i < N; ++i)
    for (size_t j = 0; j < L; ++j)
      series[i][j] = data[i + j * N];

  return series;
}

/// Require a char/string mxArray BEFORE any dereference (string entry points).
/// Throws std::invalid_argument -> mapped to dtwc:invalidArgument by mexFunction.
static void require_char(const mxArray *mx, const char *arg_name)
{
  if (mx == nullptr)
    throw std::invalid_argument(std::string(arg_name) + ": argument is missing.");
  if (!mxIsChar(mx))
    throw std::invalid_argument(std::string(arg_name) + " must be a char row vector (string).");
}

/// Require a 1 x 1 MATLAB struct BEFORE mxGetField accesses.
static void require_scalar_struct(const mxArray *mx, const char *arg_name)
{
  if (mx == nullptr || !mxIsStruct(mx) || mxGetNumberOfElements(mx) != 1)
    throw std::invalid_argument(std::string(arg_name) + " must be a scalar struct.");
}

/// MATLAB cell array of numeric vectors -> vector of ragged series, of class
/// double, or single for T = float. Validates the container is a cell AND every
/// element is a real, full, non-empty vector of that class BEFORE any data-pointer
/// access.
template <typename T>
static std::vector<std::vector<T>> cell_to_series(const mxArray *mx, const char *arg_name = "data")
{
  if (mx == nullptr)
    throw std::invalid_argument(std::string(arg_name) + ": argument is missing.");
  if (!mxIsCell(mx))
    throw std::invalid_argument(std::string(arg_name) + " must be a cell array of numeric vectors.");
  const size_t N = mxGetNumberOfElements(mx);
  if (N == 0)
    throw std::invalid_argument(std::string(arg_name) + " (cell array) must not be empty.");

  std::vector<std::vector<T>> series;
  series.reserve(N);
  for (size_t i = 0; i < N; ++i) {
    const mxArray *cell = mxGetCell(mx, i);
    const std::string elem = std::string(arg_name) + "{" + std::to_string(i + 1) + "}";
    // Full validation BEFORE the data access: reject another class/complex/sparse/empty/N-D.
    require_real<T>(cell, elem.c_str());
    if (mxGetM(cell) != 1 && mxGetN(cell) != 1)
      throw std::invalid_argument(elem + " must be a vector: one series.");
    const T *data = real_data<T>(cell);
    const size_t n = mxGetNumberOfElements(cell);
    series.emplace_back(data, data + n);
  }
  return series;
}

/// A char array as UTF-8, the encoding of every string in DTWC++ (names, paths,
/// messages); mxArrayToString would give the local code page on Windows.
static std::string get_string(const mxArray *mx)
{
  char *str = mxArrayToUTF8String(mx);
  if (!str) return "";
  std::string result(str);
  mxFree(str);
  return result;
}

/// MATLAB cell array of char/string -> vector of std::string names.
/// Validates cell-ness and element char-ness BEFORE dereference.
static std::vector<std::string> cell_to_names(const mxArray *mx, size_t expected_N,
                                              const char *arg_name = "names")
{
  if (!mxIsCell(mx))
    throw std::invalid_argument(std::string(arg_name) + " must be a cell array of strings.");
  const size_t N = mxGetNumberOfElements(mx);
  if (N != expected_N)
    throw std::invalid_argument(std::string(arg_name) + " length (" + std::to_string(N)
                                + ") must match the number of series (" + std::to_string(expected_N) + ").");
  std::vector<std::string> names(N);
  for (size_t i = 0; i < N; ++i) {
    const mxArray *cell = mxGetCell(mx, i);
    if (cell == nullptr || !mxIsChar(cell))
      throw std::invalid_argument(std::string(arg_name) + "{" + std::to_string(i + 1)
                                  + "} must be a char row vector.");
    names[i] = get_string(cell);
  }
  return names;
}

/// std::vector<index_t> -> MATLAB 1xN double row vector (1-based indexing). MATLAB's
/// own numbers are doubles, and a double holds every index exactly up to 2^53.
static mxArray *ivec_to_mx_1based(const std::vector<dtwc::index_t> &v)
{
  mxArray *mx = mxCreateDoubleMatrix(1, v.size(), mxREAL);
  double *out = mxGetDoubles(mx);
  for (size_t i = 0; i < v.size(); ++i)
    out[i] = static_cast<double>(v[i] + 1); // 0-based -> 1-based
  return mx;
}

/// A 1 x n row of class double, or single for float values.
template <typename T>
static mxArray *to_row(std::span<const T> values)
{
  mxArray *row = mxCreateNumericMatrix(1, values.size(), std::is_same_v<T, float> ? mxSINGLE_CLASS : mxDOUBLE_CLASS, mxREAL);
  std::copy(values.begin(), values.end(), real_data<T>(row));
  return row;
}

/// Extract scalar double from mxArray (validates numeric/logical + real/full + non-empty).
static double get_scalar(const mxArray *mx, const char *arg_name = "argument")
{
  if (mx == nullptr || (!mxIsNumeric(mx) && !mxIsLogical(mx)))
    throw std::invalid_argument(std::string(arg_name) + " must be a numeric scalar.");
  require_real_full(mx, arg_name);
  if (mxIsEmpty(mx))
    throw std::invalid_argument(std::string(arg_name) + " must not be empty.");
  if (mxGetNumberOfElements(mx) != 1)
    throw std::invalid_argument(std::string(arg_name) + " must be a scalar.");
  return mxGetScalar(mx);
}

/// Extract a boolean scalar, rejecting NaN/Inf so NaN never coerces silently to true.
static bool get_bool_scalar(const mxArray *mx, const char *arg_name)
{
  const double value = get_scalar(mx, arg_name);
  if (!std::isfinite(value))
    throw std::invalid_argument(std::string(arg_name) + " must be finite (logical or 0/1), not NaN or Inf.");
  return value != 0.0;
}

/// Convert one MATLAB double to `Int` (`int` for the parameters C++ still takes as
/// an int, `index_t` for counts and indices) without ever invoking an out-of-range
/// or non-integral float-to-int conversion (both are undefined behaviour).
/// The smallest `Int` is minus a power of two, exact as a double, and the largest
/// `Int` + 1 is its negation, so `value >= -lowest` is the exact upper bound.
template <class Int = int>
static Int exact_int_from_double(double value, const char *arg_name)
{
  constexpr double lowest = static_cast<double>(std::numeric_limits<Int>::min());
  if (!std::isfinite(value) || std::floor(value) != value
      || value < lowest || value >= -lowest) {
    throw std::invalid_argument(
      std::string(arg_name) + " must be a finite integer in the C++ "
      + (sizeof(Int) == sizeof(int) ? "int" : "index_t") + " range.");
  }
  return static_cast<Int>(value);
}

template <class Int = int>
static Int get_exact_int(const mxArray *mx, const char *arg_name)
{
  return exact_int_from_double<Int>(get_scalar(mx, arg_name), arg_name);
}

/// Shift a validated 1-based MATLAB index down to 0-based. The first index is 1:
/// a smaller value is no index (0 would address the element before the first,
/// and the lowest index_t - 1 is signed overflow), so it is an error, not a shift.
static dtwc::index_t to_0based(dtwc::index_t value, const char *arg_name)
{
  if (value < 1)
    throw std::invalid_argument(
      std::string(arg_name) + " = " + std::to_string(value)
      + " is not a 1-based index (the first index is 1).");
  return value - 1;
}

static dtwc::index_t exact_int_1based_to_0based(double value, const char *arg_name)
{
  return to_0based(exact_int_from_double<dtwc::index_t>(value, arg_name), arg_name);
}

/// Decode a MATLAB label vector (double, as the results return them, or int32) to
/// index_t. A label is a name, not a position: any integer is one (0 and negatives
/// included), unshifted. Every double element goes through exact_int_from_double,
/// so NaN/Inf/fractional entries are rejected instead of being cast with undefined
/// behaviour.
static std::vector<dtwc::index_t> label_vector(const mxArray *mx, const char *arg_name)
{
  require_label_vector(mx, arg_name);
  const size_t n = mxGetNumberOfElements(mx);
  std::vector<dtwc::index_t> out(n);
  if (mxIsInt32(mx)) {
    const int32_t *p = static_cast<const int32_t *>(mxGetData(mx));
    for (size_t i = 0; i < n; ++i) out[i] = p[i];
  } else {
    const double *p = mxGetDoubles(mx);
    for (size_t i = 0; i < n; ++i)
      out[i] = exact_int_from_double<dtwc::index_t>(p[i], arg_name);
  }
  return out;
}

/// The two label vectors of ARI and NMI, which must have the same length.
static std::pair<std::vector<dtwc::index_t>, std::vector<dtwc::index_t>> two_label_vectors(const mxArray *first,
                                                                                           const mxArray *second)
{
  auto labels1 = label_vector(first, "labels_1");
  auto labels2 = label_vector(second, "labels_2");
  if (labels1.size() != labels2.size())
    throw std::invalid_argument("Label vectors must have the same length.");
  return { std::move(labels1), std::move(labels2) };
}

/// Decode a MATLAB double seed without invoking an out-of-range float-to-int
/// conversion. MATLAB represents every integer exactly only through flintmax, so
/// that is the largest seed a double can carry into the C++ uint64.
static std::uint64_t get_random_seed(const mxArray *mx)
{
  constexpr std::uint64_t max_seed = (std::uint64_t{ 1 } << 53) - 1;
  const double seed = get_scalar(mx, "seed");
  if (!std::isfinite(seed) || seed < 0.0 || std::floor(seed) != seed
      || seed > static_cast<double>(max_seed)) {
    throw std::invalid_argument(
      "seed must be a finite integer in [0, " + std::to_string(max_seed) + "].");
  }
  return static_cast<std::uint64_t>(seed);
}

/// Extract uint64 handle from mxArray
static uint64_t get_handle(const mxArray *mx)
{
  if (mx == nullptr)
    throw std::invalid_argument("handle argument is missing.");
  if (mxIsUint64(mx)) {
    require_real_full(mx, "handle");
    if (mxIsEmpty(mx))
      throw std::invalid_argument("handle must not be empty.");
    if (mxGetNumberOfElements(mx) != 1)
      throw std::invalid_argument("handle must be a scalar.");
    uint64_t *p = static_cast<uint64_t *>(mxGetData(mx));
    return p[0];
  }
  // Accept double as well (MATLAB defaults to double). A negative id wraps to a
  // value no handle has, so the lookup fails with "Invalid handle".
  return static_cast<uint64_t>(get_exact_int(mx, "handle"));
}

/// A handle as the 1 x 1 uint64 array MATLAB keeps it in.
static mxArray *handle_to_mx(uint64_t handle)
{
  mxArray *mx = mxCreateNumericMatrix(1, 1, mxUINT64_CLASS, mxREAL);
  *static_cast<uint64_t *>(mxGetData(mx)) = handle;
  return mx;
}

/// The Problem a handle names.
static dtwc::Problem &stored_problem(const mxArray *handle)
{
  return *HandleManager<dtwc::Problem>::get(get_handle(handle));
}

/// RamLimit: a byte count, or a size such as '8G' (dtwc::parse_ram_limit); 0 is automatic.
static std::size_t get_ram_limit(const mxArray *value)
{
  if (mxIsChar(value)) return dtwc::parse_ram_limit(get_string(value), "RamLimit");
  const auto bytes = get_exact_int<dtwc::index_t>(value, "RamLimit");
  if (bytes < 0) throw std::invalid_argument("RamLimit must be a byte count of at least 0, or a size such as '8G'.");
  return static_cast<std::size_t>(bytes);
}

/// A path argument: a char row vector, read as UTF-8 into a filesystem path.
static std::filesystem::path get_path(const mxArray *mx, const char *arg_name)
{
  require_char(mx, arg_name);
  return dtwc::utf8_to_path(get_string(mx));
}

/// A logical scalar argument: true or false.
static bool get_logical(const mxArray *mx, const char *arg_name)
{
  if (mx == nullptr || !mxIsLogical(mx) || mxGetNumberOfElements(mx) != 1)
    throw std::invalid_argument(std::string(arg_name) + " must be a logical scalar (true or false).");
  return mxIsLogicalScalarTrue(mx);
}

/// Optional trailing string argument; "" when absent or empty.
static std::string optional_string(int nrhs, const mxArray *prhs[], int index,
                                   const char *arg_name)
{
  if (nrhs <= index || mxIsEmpty(prhs[index])) return {};
  require_char(prhs[index], arg_name);
  return get_string(prhs[index]);
}

/// One delimiter character; 0 keeps the extension-derived default.
static char parse_delimiter(const std::string &value)
{
  if (value.empty()) return static_cast<char>(0);
  if (value.size() != 1)
    throw std::invalid_argument("delimiter must be a single character.");
  return value[0];
}

/// MATLAB precision parser: accepts MATLAB's `'single'`/`'double'` aliases alongside C++ `--dtype` names.
static dtwc::core::Precision parse_matlab_precision(const std::string &text, const char *what)
{
  if (dtwc::detail::equals_ignoring_ascii_case(text, "single")) return dtwc::core::Precision::Float32;
  if (dtwc::detail::equals_ignoring_ascii_case(text, "double")) return dtwc::core::Precision::Float64;
  return dtwc::parse_name(dtwc::core::precision_names, text, what);
}

/// Optional dtype name (core::precision_names or single/double); absent means float64.
static dtwc::core::Precision optional_dtype(int nrhs, const mxArray *prhs[], int index)
{
  const std::string text = optional_string(nrhs, prhs, index, "dtype");
  return text.empty() ? dtwc::core::Precision::Float64
                      : parse_matlab_precision(text, "dtype");
}

/// The settings a caller names: dtwc_cl's long names in CamelCase, the words of
/// Python's cluster() keywords.
enum class Key {
  Name,
  MatrixDtype,
  RamLimit,
  Method,
  Band,
  Metric,
  Variant,
  MaxIter,
  NInit,
  Dc,
  WdtwG,
  AdtwPenalty,
  SdtwGamma,
  MsmC,
  TweNu,
  TweLambda,
  MvMode,
  MissingStrategy,
  SampleSize,
  NSamples,
  Seed,
  BatchSize,
  Linkage,
  Solver,
  MipGap,
  TimeLimit,
  NoWarmStart,
  NumericFocus,
  MipFocus,
  VerboseSolver,
  LrMaxNodes,
  Device,
  GpuPrecision,
  GpuShare,
  Fallback,
  Verbose,
  NoReport
};

/// The distance settings: what dtwc.distance.dtw and Problem.set_distance take.
constexpr dtwc::Name<Key> distance_keys[]{
  { "Variant", Key::Variant },
  { "Band", Key::Band },
  { "Metric", Key::Metric },
  { "MissingStrategy", Key::MissingStrategy },
  { "MvMode", Key::MvMode },
  { "WdtwG", Key::WdtwG },
  { "AdtwPenalty", Key::AdtwPenalty },
  { "SdtwGamma", Key::SdtwGamma },
  { "MsmC", Key::MsmC },
  { "TweNu", Key::TweNu },
  { "TweLambda", Key::TweLambda },
};

/// Cross-collection cdist settings: distance_keys + Device, GpuPrecision, GpuShare, Fallback, MatrixDtype.
constexpr dtwc::Name<Key> cdist_keys[]{
  { "Variant", Key::Variant },
  { "Band", Key::Band },
  { "Metric", Key::Metric },
  { "MissingStrategy", Key::MissingStrategy },
  { "WdtwG", Key::WdtwG },
  { "AdtwPenalty", Key::AdtwPenalty },
  { "SdtwGamma", Key::SdtwGamma },
  { "MsmC", Key::MsmC },
  { "TweNu", Key::TweNu },
  { "TweLambda", Key::TweLambda },
  { "MvMode", Key::MvMode },
  { "Device", Key::Device },
  { "GpuPrecision", Key::GpuPrecision },
  { "GpuShare", Key::GpuShare },
  { "Fallback", Key::Fallback },
  { "MatrixDtype", Key::MatrixDtype },
};

/// The keys dtwc.cluster takes, in cli::bind's order (k is an argument of its
/// own): those dtwc::apply hands a Problem, Name, and NoReport (the run's, which a
/// Problem does not read); not dtype nor the file options.
constexpr dtwc::Name<Key> config_keys[]{
  { "Name", Key::Name },
  { "MatrixDtype", Key::MatrixDtype },
  { "RamLimit", Key::RamLimit },
  { "Method", Key::Method },
  { "Band", Key::Band },
  { "Metric", Key::Metric },
  { "Variant", Key::Variant },
  { "MaxIter", Key::MaxIter },
  { "NInit", Key::NInit },
  { "Dc", Key::Dc },
  { "WdtwG", Key::WdtwG },
  { "AdtwPenalty", Key::AdtwPenalty },
  { "SdtwGamma", Key::SdtwGamma },
  { "MsmC", Key::MsmC },
  { "TweNu", Key::TweNu },
  { "TweLambda", Key::TweLambda },
  { "MvMode", Key::MvMode },
  { "MissingStrategy", Key::MissingStrategy },
  { "SampleSize", Key::SampleSize },
  { "NSamples", Key::NSamples },
  { "Seed", Key::Seed },
  { "BatchSize", Key::BatchSize },
  { "Linkage", Key::Linkage },
  { "Solver", Key::Solver },
  { "MipGap", Key::MipGap },
  { "TimeLimit", Key::TimeLimit },
  { "NoWarmStart", Key::NoWarmStart },
  { "NumericFocus", Key::NumericFocus },
  { "MipFocus", Key::MipFocus },
  { "VerboseSolver", Key::VerboseSolver },
  { "LrMaxNodes", Key::LrMaxNodes },
  { "Device", Key::Device },
  { "GpuPrecision", Key::GpuPrecision },
  { "GpuShare", Key::GpuShare },
  { "Fallback", Key::Fallback },
  { "Verbose", Key::Verbose },
  { "NoReport", Key::NoReport },
};

/// Set the Config field `key` names from `value`, read as its kind; C++ checks the
/// value where it is used (apply(), core::validate).
static void set_key(dtwc::Config &c, Key key, const std::string &name, const mxArray *value)
{
  using namespace dtwc::core;
  const char *key_name = name.c_str();
  const auto text = [&] {
    require_char(value, key_name);
    return get_string(value);
  };
  switch (key) {
  case Key::Name:
    c.name = text();
    break;
  case Key::MatrixDtype:
    c.matrix_dtype = parse_matlab_precision(text(), "MatrixDtype");
    break;
  case Key::RamLimit:
    c.ram_limit = get_ram_limit(value);
    break;
  case Key::Method:
    c.method = dtwc::parse_name(dtwc::method_names, text(), "method");
    break;
  case Key::Band:
    c.band = get_exact_int(value, key_name);
    break;
  case Key::Metric:
    c.metric = dtwc::parse_name(metric_names, text(), "metric");
    break;
  case Key::Variant:
    c.variant.variant = dtwc::parse_name(variant_names, text(), "variant");
    break;
  case Key::MaxIter:
    c.max_iter = get_exact_int(value, key_name);
    break;
  case Key::NInit:
    c.n_init = get_exact_int(value, key_name);
    break;
  case Key::Dc:
    c.tadpole_dc = get_scalar(value, key_name);
    break;
  case Key::WdtwG:
    c.variant.wdtw_g = get_scalar(value, key_name);
    break;
  case Key::AdtwPenalty:
    c.variant.adtw_penalty = get_scalar(value, key_name);
    break;
  case Key::SdtwGamma:
    c.variant.sdtw_gamma = get_scalar(value, key_name);
    break;
  case Key::MsmC:
    c.variant.msm_c = get_scalar(value, key_name);
    break;
  case Key::TweNu:
    c.variant.twe_nu = get_scalar(value, key_name);
    break;
  case Key::TweLambda:
    c.variant.twe_lambda = get_scalar(value, key_name);
    break;
  case Key::MvMode:
    c.variant.mv_mode = dtwc::parse_name(mv_mode_names, text(), "mv mode");
    break;
  case Key::MissingStrategy:
    c.missing = dtwc::parse_name(missing_strategy_names, text(), "missing strategy");
    break;
  case Key::SampleSize:
    c.sample_size = get_exact_int<dtwc::index_t>(value, key_name);
    break;
  case Key::NSamples:
    c.n_samples = get_exact_int(value, key_name);
    break;
  case Key::Seed:
    c.seed = get_random_seed(value);
    break;
  case Key::BatchSize:
    c.batch_size = get_exact_int<dtwc::index_t>(value, key_name);
    break;
  case Key::Linkage:
    c.linkage = dtwc::parse_name(dtwc::algorithms::linkage_names, text(), "linkage");
    break;
  case Key::Solver:
    c.solver = dtwc::parse_name(dtwc::solver_names, text(), "solver");
    break;
  case Key::MipGap:
    c.mip.mip_gap = get_scalar(value, key_name);
    break;
  case Key::TimeLimit:
    c.mip.time_limit_sec = get_exact_int(value, key_name);
    break;
  case Key::NoWarmStart:
    c.mip.warm_start = !get_logical(value, key_name);
    break;
  case Key::NumericFocus:
    c.mip.numeric_focus = get_exact_int(value, key_name);
    break;
  case Key::MipFocus:
    c.mip.mip_focus = get_exact_int(value, key_name);
    break;
  case Key::VerboseSolver:
    c.mip.verbose_solver = get_logical(value, key_name);
    break;
  case Key::LrMaxNodes:
    c.mip.lr_max_nodes = get_exact_int<std::int64_t>(value, key_name);
    break;
  case Key::Device:
    std::tie(c.device, c.device_index) = dtwc::detail::parse_device(text());
    break;
  case Key::GpuPrecision:
    c.gpu_precision = dtwc::parse_name(dtwc::gpu_precision_names, text(), "gpu precision");
    break;
  case Key::GpuShare:
    c.gpu_share = get_scalar(value, key_name);
    break;
  case Key::Fallback:
    c.fallback = get_logical(value, key_name);
    break;
  case Key::Verbose:
    c.verbose = get_logical(value, key_name);
    break;
  case Key::NoReport:
    c.report = !get_logical(value, key_name);
    break;
  }
}

/// `config` with the name-value pairs prhs[first..nrhs) set, each name read from
/// `table` (ASCII case ignored); a name the table lacks is InvalidInput naming the valid ones.
template <std::size_t N>
static dtwc::Config read_keys(const dtwc::Name<Key> (&table)[N], const char *what, dtwc::Config config,
                              int nrhs, const mxArray *prhs[], int first)
{
  if ((nrhs - first) % 2 != 0)
    throw std::invalid_argument(std::string(what) + "s come in name-value pairs.");
  for (int i = first; i < nrhs; i += 2) {
    require_char(prhs[i], (std::string("a ") + what + "'s name").c_str());
    const std::string name = get_string(prhs[i]);
    set_key(config, dtwc::parse_name(table, name, what), name, prhs[i + 1]);
  }
  return config;
}

/// The distance configuration the name-value pairs prhs[first..nrhs) name, over the
/// C++ defaults; core::validate checks it where it is used (distance::dtw,
/// Problem::set_distance).
static dtwc::core::DistanceConfig distance_config(int nrhs, const mxArray *prhs[], int first)
{
  const dtwc::Config c = read_keys(distance_keys, "distance setting", {}, nrhs, prhs, first);
  return { .variant = c.variant, .metric = c.metric, .missing = c.missing, .band = c.band };
}

/// Build a ClusteringResult MATLAB struct from a C++ ClusteringResult
static mxArray *clustering_result_to_mx(const dtwc::core::ClusteringResult &result)
{
  const char *field_names[] = { "labels", "medoid_indices", "total_cost", "iterations", "converged" };
  mxArray *s = mxCreateStructMatrix(1, 1, 5, field_names);

  mxSetField(s, 0, "labels", ivec_to_mx_1based(result.labels));
  mxSetField(s, 0, "medoid_indices", ivec_to_mx_1based(result.medoid_indices));
  mxSetField(s, 0, "total_cost", mxCreateDoubleScalar(result.total_cost));

  mxSetField(s, 0, "iterations", mxCreateDoubleScalar(result.iterations));

  // converged as logical
  mxArray *conv_mx = mxCreateLogicalScalar(result.converged);
  mxSetField(s, 0, "converged", conv_mx);

  return s;
}

/// Build a Dendrogram MATLAB struct
static mxArray *dendrogram_to_mx(const dtwc::algorithms::Dendrogram &dend)
{
  const char *field_names[] = { "merges", "n_points" };
  mxArray *s = mxCreateStructMatrix(1, 1, 2, field_names);

  size_t n_merges = dend.merges.size();
  mxArray *merges_mx = mxCreateDoubleMatrix(n_merges, 4, mxREAL);
  double *out = mxGetDoubles(merges_mx);
  // Column-major: out[row + col * n_merges]
  for (size_t i = 0; i < n_merges; ++i) {
    const auto &step = dend.merges[i];
    out[i + 0 * n_merges] = static_cast<double>(step.cluster_a + 1); // 1-based
    out[i + 1 * n_merges] = static_cast<double>(step.cluster_b + 1); // 1-based
    out[i + 2 * n_merges] = step.distance;
    out[i + 3 * n_merges] = static_cast<double>(step.new_size);
  }
  mxSetField(s, 0, "merges", merges_mx);

  mxSetField(s, 0, "n_points", mxCreateDoubleScalar(static_cast<double>(dend.n_points)));

  return s;
}

/// Reconstruct a C++ Dendrogram from a MATLAB struct
static dtwc::algorithms::Dendrogram mx_to_dendrogram(const mxArray *mx)
{
  require_scalar_struct(mx, "dendrogram");
  dtwc::algorithms::Dendrogram dend;

  mxArray *merges_mx = mxGetField(mx, 0, "merges");
  mxArray *np_mx = mxGetField(mx, 0, "n_points");

  if (!merges_mx || !np_mx)
    throw std::invalid_argument("Invalid dendrogram struct: missing 'merges' or 'n_points' field.");

  // Guard before data access: 'merges' must be a real double matrix (empty is a
  // valid single-point dendrogram, so non-empty is NOT required here).
  if (mxIsComplex(merges_mx) || mxIsSparse(merges_mx) || !mxIsDouble(merges_mx))
    throw std::invalid_argument("dendrogram.merges must be a real, full, double matrix.");

  // The loop below reads column 3 (data[i + 3 * n_merges]), so the column count
  // is load-bearing: an Nx3 or transposed 'merges' over-reads the heap. Only the
  // empty single-point dendrogram may have no columns.
  const size_t n_merge_cols = mxGetN(merges_mx);
  if (!mxIsEmpty(merges_mx) && n_merge_cols != 4)
    throw std::invalid_argument(
      "dendrogram.merges must have exactly 4 columns "
      "[cluster_a, cluster_b, distance, new_size] (got "
      + std::to_string(n_merge_cols) + ").");

  dend.n_points = get_exact_int<dtwc::index_t>(np_mx, "dendrogram.n_points");

  size_t n_merges = mxIsEmpty(merges_mx) ? 0 : mxGetM(merges_mx);
  const double *data = mxGetDoubles(merges_mx);
  dend.merges.resize(n_merges);
  for (size_t i = 0; i < n_merges; ++i) {
    dend.merges[i].cluster_a = exact_int_1based_to_0based(
      data[i + 0 * n_merges], "dendrogram.merges(:,1)"); // 1-based -> 0-based
    dend.merges[i].cluster_b = exact_int_1based_to_0based(
      data[i + 1 * n_merges], "dendrogram.merges(:,2)");
    dend.merges[i].distance = data[i + 2 * n_merges];
    dend.merges[i].new_size = exact_int_from_double<dtwc::index_t>(
      data[i + 3 * n_merges], "dendrogram.merges(:,4)");
  }

  return dend;
}

// =========================================================================
//  Problem lifecycle commands
// =========================================================================

/// Problem::set_device from a device name, parsed by dtwc::detail::parse_device,
/// the grammar behind dtwc::device(name) and the CLI's --device; `fallback` (a logical, or absent) makes the request a
/// wish that a fill or a method resolves (Problem::set_device).
static void set_problem_device(dtwc::Problem &prob, const mxArray *device, const mxArray *fallback = nullptr)
{
  require_char(device, "device");
  const auto [selected, index] = dtwc::detail::parse_device(get_string(device));
  prob.set_device(selected, index, fallback != nullptr && get_logical(fallback, "Fallback"));
}

static void cmd_Problem_new(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  std::string name;
  if (nrhs > 1 && mxIsChar(prhs[1])) {
    name = get_string(prhs[1]);
  }
  auto prob = std::make_shared<dtwc::Problem>(name);
  prob->set_verbose(false);
  // Select the device before the handle exists: a rejected name leaks nothing.
  if (nrhs > 2) set_problem_device(*prob, prhs[2], nrhs > 3 ? prhs[3] : nullptr);
  mxArray *mx_h = handle_to_mx(0);
  uint64_t h = HandleManager<dtwc::Problem>::create(std::move(prob));
  *static_cast<uint64_t *>(mxGetData(mx_h)) = h;

  plhs[0] = mx_h;
}

static void cmd_Problem_delete(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_delete requires a handle.");
  uint64_t h = get_handle(prhs[1]);
  HandleManager<dtwc::Problem>::destroy(h);
}

static void cmd_Problem_get_info(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_get_info requires a handle.");
  auto &prob = stored_problem(prhs[1]);

  const char *field_names[] = {
    "name", "size", "band", "verbose", "max_iter", "n_repetitions", "dist_filled", "ram_limit"
  };
  mxArray *s = mxCreateStructMatrix(1, 1, 8, field_names);

  mxSetField(s, 0, "name", mxCreateString(prob.name().c_str()));
  mxSetField(s, 0, "size", mxCreateDoubleScalar(static_cast<double>(prob.size())));
  mxSetField(s, 0, "band", mxCreateDoubleScalar(static_cast<double>(prob.distance().band)));
  mxSetField(s, 0, "verbose", mxCreateLogicalScalar(prob.verbose()));
  mxSetField(s, 0, "max_iter", mxCreateDoubleScalar(prob.max_iter()));
  mxSetField(
    s, 0, "n_repetitions", mxCreateDoubleScalar(prob.n_repetitions()));
  mxSetField(s, 0, "dist_filled", mxCreateLogicalScalar(prob.is_distance_matrix_filled()));
  mxSetField(s, 0, "ram_limit", mxCreateDoubleScalar(static_cast<double>(prob.ram_limit())));

  plhs[0] = s;
}

// =========================================================================
//  Problem property get/set commands
// =========================================================================

/// Series in memory as the Data a Problem (Problem_set_data) or a run (run_workflow) takes, their values as T
/// (double, or float from single), named by `names_mx` and `ndim_mx` values a time step; either may be nullptr.
template <typename T>
static dtwc::Data series_data(const mxArray *source, const mxArray *names_mx, const mxArray *ndim_mx)
{
  // Ragged (cell array) vs rectangular (matrix). Both paths validate class /
  // complexity / shape BEFORE any data access.
  // No series (an empty cell, a 0 x L matrix) is a dataset too: cluster() refuses
  // it ("cluster: dataset is empty."), as in C++ and Python.
  if (source == nullptr)
    throw std::invalid_argument("data: argument is missing.");
  const bool rows_of_t = std::is_same_v<T, float> ? mxIsSingle(source) : mxIsDouble(source);
  const bool none = (mxGetNumberOfDimensions(source) == 2) && (mxIsCell(source)
      ? mxIsEmpty(source)
      : (rows_of_t && !mxIsComplex(source) && !mxIsSparse(source) && mxGetM(source) == 0));
  std::vector<std::vector<T>> series;
  if (!none) series = mxIsCell(source) ? cell_to_series<T>(source) : matrix_to_series<T>(source);
  const size_t N = series.size();

  // Optional series names (cell array of char). Empty ([]) => auto-derive "0..N-1".
  std::vector<std::string> names;
  if (names_mx != nullptr && !mxIsEmpty(names_mx)) {
    names = cell_to_names(names_mx, N, "names");
  } else {
    names.resize(N);
    for (size_t i = 0; i < N; ++i) names[i] = std::to_string(i);
  }

  // Optional ndim (multivariate interleaved layout). Default 1 (univariate).
  // Data::validate_ndim() throws if any series flat-size is not divisible by ndim.
  size_t ndim = 1;
  if (ndim_mx != nullptr && !mxIsEmpty(ndim_mx)) {
    const int nd = get_exact_int(ndim_mx, "ndim");
    if (nd < 1) throw std::invalid_argument("ndim must be a positive integer.");
    ndim = static_cast<size_t>(nd);
  }

  return dtwc::Data(std::move(series), std::move(names), ndim);
}

static void cmd_Problem_set_data(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  // Args: handle, data, [names cell], [ndim], [dtype]. `data` is either an N x L real
  // matrix (each row a series) OR a cell array of numeric row vectors (ragged /
  // variable-length series), of class double, or single for dtype 'float32'.
  if (nrhs < 3) throw std::invalid_argument("Problem_set_data requires handle and data.");
  auto &prob = stored_problem(prhs[1]);
  const mxArray *names = nrhs > 3 ? prhs[3] : nullptr;
  const mxArray *ndim = nrhs > 4 ? prhs[4] : nullptr;
  if (optional_dtype(nrhs, prhs, 5) == dtwc::core::Precision::Float32)
    prob.set_data(series_data<float>(prhs[2], names, ndim));
  else
    prob.set_data(series_data<double>(prhs[2], names, ndim));
}

static void cmd_Problem_set_band(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_band requires handle and band value.");
  auto &prob = stored_problem(prhs[1]);
  prob.set_band(get_exact_int(prhs[2], "band"));
}

static void cmd_Problem_set_verbose(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_verbose requires handle and bool.");
  const bool verbose = get_logical(prhs[2], "verbose");
  stored_problem(prhs[1]).set_verbose(verbose);
}

static void cmd_Problem_set_ram_limit(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_ram_limit requires handle and value.");
  stored_problem(prhs[1]).set_ram_limit(get_ram_limit(prhs[2]));
}

static void cmd_Problem_set_max_iter(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_max_iter requires handle and value.");
  auto &prob = stored_problem(prhs[1]);
  prob.set_max_iter(get_exact_int(prhs[2], "max_iter"));
}

static void cmd_Problem_set_n_repetition(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_n_repetition requires handle and value.");
  auto &prob = stored_problem(prhs[1]);
  prob.set_n_repetitions(get_exact_int(prhs[2], "n_repetitions"));
}

static void cmd_Problem_set_n_clusters(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_n_clusters requires handle and k.");
  auto &prob = stored_problem(prhs[1]);
  prob.set_n_clusters(get_exact_int<dtwc::index_t>(prhs[2], "k"));
}

static void cmd_Problem_set_missing_strategy(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_missing_strategy requires handle and string.");
  require_char(prhs[2], "missing strategy");
  auto &prob = stored_problem(prhs[1]);
  prob.set_missing_strategy(dtwc::parse_name(
    dtwc::core::missing_strategy_names, get_string(prhs[2]), "missing strategy"));
}

static void cmd_Problem_set_device(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_device requires handle and device name.");
  set_problem_device(stored_problem(prhs[1]), prhs[2], nrhs > 3 ? prhs[3] : nullptr);
}

static void cmd_Problem_set_variant(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_variant requires handle and variant string.");
  require_char(prhs[2], "variant");
  auto &prob = stored_problem(prhs[1]);
  using dtwc::core::DTWVariant;
  const DTWVariant variant = dtwc::parse_name(
    dtwc::core::variant_names, get_string(prhs[2]), "variant");

  dtwc::core::DTWVariantParams params = prob.variant_params();
  params.variant = variant;
  if (nrhs > 3) {
    const int n_params = nrhs - 3;
    switch (variant) {
    case DTWVariant::WDTW:
      if (n_params != 1) throw dtwc::InvalidInput("Problem.set_variant('wdtw', g): expects 1 parameter (g).");
      params.wdtw_g = get_scalar(prhs[3]);
      break;
    case DTWVariant::ADTW:
      if (n_params != 1) throw dtwc::InvalidInput("Problem.set_variant('adtw', penalty): expects 1 parameter (penalty).");
      params.adtw_penalty = get_scalar(prhs[3]);
      break;
    case DTWVariant::SoftDTW:
      if (n_params != 1) throw dtwc::InvalidInput("Problem.set_variant('softdtw', gamma): expects 1 parameter (gamma).");
      params.sdtw_gamma = get_scalar(prhs[3]);
      break;
    case DTWVariant::MSM:
      if (n_params != 1) throw dtwc::InvalidInput("Problem.set_variant('msm', c): expects 1 parameter (c).");
      params.msm_c = get_scalar(prhs[3]);
      break;
    case DTWVariant::TWE:
      if (n_params > 2) throw dtwc::InvalidInput("Problem.set_variant('twe', nu[, lambda]): expects 1 or 2 parameters.");
      params.twe_nu = get_scalar(prhs[3]);
      if (n_params == 2) params.twe_lambda = get_scalar(prhs[4]);
      break;
    default:
      throw dtwc::InvalidInput("Problem.set_variant: variant '" + get_string(prhs[2]) + "' takes no parameters.");
    }
  }

  prob.set_variant(params);
}

static void cmd_Problem_set_distance(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_set_distance requires a handle.");
  stored_problem(prhs[1]).set_distance(distance_config(nrhs, prhs, 2));
}

static void cmd_Problem_get_size(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_get_size requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  plhs[0] = mxCreateDoubleScalar(static_cast<double>(prob.size()));
}

static void cmd_Problem_get_name(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_get_name requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  plhs[0] = mxCreateString(prob.name().c_str());
}

static void cmd_Problem_get_centroids(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_get_centroids requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  plhs[0] = ivec_to_mx_1based(prob.centroids_ind);
}

static void cmd_Problem_get_clusters(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_get_clusters requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  plhs[0] = ivec_to_mx_1based(prob.clusters_ind);
}

static void cmd_Problem_is_distance_matrix_filled(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_is_distance_matrix_filled requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  plhs[0] = mxCreateLogicalScalar(prob.is_distance_matrix_filled());
}

// =========================================================================
//  Problem method commands
// =========================================================================

static void cmd_Problem_fill_distance_matrix(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_fill_distance_matrix requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  prob.fill_distance_matrix();
}

static void cmd_Problem_dist_by_ind(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 4) throw std::invalid_argument("Problem_dist_by_ind requires handle, i, j.");
  auto &prob = stored_problem(prhs[1]);
  // Problem::dist_by_ind is the unchecked hot path: this boundary owns the range check.
  const auto n = prob.size();
  const auto index = [&](int arg, const char *name) {
    const dtwc::index_t i = to_0based(get_exact_int<dtwc::index_t>(prhs[arg], name), name);
    if (i >= n)
      throw std::invalid_argument(std::string(name) + " = " + std::to_string(i + 1)
                                  + " is outside 1..N (N = " + std::to_string(n) + ").");
    return i;
  };
  const dtwc::index_t i = index(2, "i");
  const dtwc::index_t j = index(3, "j");
  prob.fill_distance_matrix(); // a no-op once filled: Problem::dist_by_ind reads the matrix
  plhs[0] = mxCreateDoubleScalar(prob.dist_by_ind(i, j));
}

/// Problem_cluster(handle) -> struct: Problem::cluster(), the method the Problem is set
/// to (auto resolved), its labels and medoids published on the Problem too.
static void cmd_Problem_cluster(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_cluster requires a handle.");
  plhs[0] = clustering_result_to_mx(stored_problem(prhs[1]).cluster());
}

static void cmd_Problem_find_total_cost(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_find_total_cost requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  double cost = prob.find_total_cost();
  plhs[0] = mxCreateDoubleScalar(cost);
}

/// A filled distance matrix as an N x N MATLAB array at its stored width: single for a float32 matrix (MatrixDtype),
/// else double. Symmetric, so the row-major expansion (io::to_full_matrix) is MATLAB's column-major array. What
/// Problem_get_distance_matrix and Result_distance_matrix return.
static mxArray *full_matrix(const dtwc::core::DistanceMatrix &dm)
{
  const size_t N = dm.size();
  if (dm.width() == dtwc::core::Precision::Float32) {
    mxArray *full = mxCreateNumericMatrix(N, N, mxSINGLE_CLASS, mxREAL);
    dtwc::io::to_full_matrix(dm, mxGetSingles(full));
    return full;
  }
  mxArray *full = mxCreateDoubleMatrix(N, N, mxREAL);
  dtwc::io::to_full_matrix(dm, mxGetDoubles(full));
  return full;
}

static void cmd_Problem_get_distance_matrix(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_get_distance_matrix requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  prob.fill_distance_matrix(); // a no-op once filled, as Python's distance_matrix()
  plhs[0] = full_matrix(prob.distance_matrix());
}

static void cmd_Problem_set_distance_matrix(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_distance_matrix requires handle and matrix.");
  auto &prob = stored_problem(prhs[1]);

  const bool single = mxIsSingle(prhs[2]); // a double or single D, stored at the matrix's width
  if (single)
    require_real<float>(prhs[2], "distance_matrix");
  else
    require_real(prhs[2], "distance_matrix");
  size_t N = mxGetM(prhs[2]);
  if (N != mxGetN(prhs[2]))
    throw std::invalid_argument("Distance matrix must be square.");
  if (N != prob.size())
    throw std::invalid_argument("Distance matrix size does not match problem size.");

  if (prob.distance_matrix().is_mapped())
    throw dtwc::InvalidInput(
      "Problem.set_distance_matrix: this Problem's distance matrix is "
      "memory-mapped (use_mmap_distance_matrix), and a supplied matrix is "
      "kept in RAM only; call refresh_distance_matrix() first.");
  const auto check_sym = [&](const auto *data) {
    for (size_t i = 0; i < N; ++i) {
      for (size_t j = 0; j < i; ++j) {
        const double a = static_cast<double>(data[i + j * N]);
        const double b = static_cast<double>(data[j + i * N]);
        if (!std::isnan(a) && !std::isnan(b) && a != b) {
          throw dtwc::InvalidInput(
            "Problem.set_distance_matrix: entry (" + std::to_string(i + 1) + ", " + std::to_string(j + 1)
            + ") is " + std::to_string(a) + " but (" + std::to_string(j + 1) + ", " + std::to_string(i + 1)
            + ") is " + std::to_string(b) + "; a distance matrix is symmetric.");
        }
      }
    }
  };
  if (single)
    check_sym(mxGetSingles(prhs[2]));
  else
    check_sym(mxGetDoubles(prhs[2]));

  // Built apart and refused before it replaces the Problem's matrix: a refusal leaves the old one in place.
  dtwc::core::DistanceMatrix dm(N, prob.matrix_dtype());
  const auto copy = [&](const auto *data) {
    for (size_t i = 0; i < N; ++i) {
      for (size_t j = 0; j <= i; ++j) {
        const double a = static_cast<double>(data[i + j * N]);
        const double b = static_cast<double>(data[j + i * N]);
        const double v = !std::isnan(a) ? a : b;
        if (!std::isnan(v)) // column-major; resize() left every pair to compute, a NaN keeps it so
          dm.set(i, j, v);
      }
    }
  };
  if (single)
    copy(mxGetSingles(prhs[2]));
  else
    copy(mxGetDoubles(prhs[2]));
  // A complete matrix is filled; NaN entries are computed on first use.
  const bool complete =
    dm.all_computed("Problem.set_distance_matrix", "Mark a pair still to compute with NaN: D(D < 0) = NaN.");
  prob.writable_distance_matrix() = std::move(dm);
  if (complete) prob.fill_distance_matrix();
}

// =========================================================================
//  Device commands (delegate to dtwc::device)
// =========================================================================

/// set_device(name) -> canonical name ("cpu"/"gpu"/"gpu:N"), exactly as C++
/// dtwc::device(name) returns it. It throws dtwc::DeviceError (mapped to
/// dtwc:deviceError) on an unknown name, on hpc (which C++ and MATLAB do not
/// have) and on gpu without a backend — NEVER a silent fallback.
static void cmd_set_device(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("set_device requires a device-name string.");
  require_char(prhs[1], "device"); // validate BEFORE the char array is read
  plhs[0] = mxCreateString(dtwc::device(get_string(prhs[1])).c_str());
}

/// get_device() -> canonical name of the currently selected device (dtwc::device()).
static void cmd_get_device(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  plhs[0] = mxCreateString(dtwc::device().c_str());
}

// =========================================================================
//  dtwc.test introspection API — struct with the SAME field names
//  as C++ dtwc::test::* and Python dtwcpp.test.*. Both take no data arguments
//  (like get_device / gpu_info), so there is nothing to require_*-validate.
// =========================================================================

/// test_parallelisation() -> struct {available, max_threads, threads_engaged, pass, reason}.
/// Runs a REAL OpenMP region via dtwc::test::parallelisation(); on the serial MEX
/// build (DTWC_SEQUENTIAL_BUILD) available=false with a non-empty reason.
static void cmd_test_parallelisation(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  const dtwc::test::ParallelReport r = dtwc::test::parallelisation();
  const char *fields[] = { "available", "max_threads", "threads_engaged", "pass", "reason" };
  mxArray *s = mxCreateStructMatrix(1, 1, 5, fields);
  mxSetField(s, 0, "available", mxCreateLogicalScalar(r.available));
  mxSetField(s, 0, "max_threads", mxCreateDoubleScalar(static_cast<double>(r.max_threads)));
  mxSetField(s, 0, "threads_engaged", mxCreateDoubleScalar(static_cast<double>(r.threads_engaged)));
  mxSetField(s, 0, "pass", mxCreateLogicalScalar(r.pass));
  mxSetField(s, 0, "reason", mxCreateString(r.reason.c_str()));
  plhs[0] = s;
}

/// test_gpu() -> struct {available, backend, device_name, validated, pass, reason, hybrid, hybrid_reason}.
/// Executes a tiny real GPU kernel + CPU-oracle validation via dtwc::test::gpu();
/// when no GPU backend is compiled in, available=false with a naming reason; hybrid says whether
/// device 'cpu+gpu' can run, and hybrid_reason why not.
static void cmd_test_gpu(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  const dtwc::test::GpuReport r = dtwc::test::gpu();
  const char *fields[] = { "available", "backend", "device_name", "validated", "pass", "reason", "hybrid", "hybrid_reason" };
  mxArray *s = mxCreateStructMatrix(1, 1, 8, fields);
  mxSetField(s, 0, "hybrid", mxCreateLogicalScalar(r.hybrid));
  mxSetField(s, 0, "hybrid_reason", mxCreateString(r.hybrid_reason.c_str()));
  mxSetField(s, 0, "available", mxCreateLogicalScalar(r.available));
  mxSetField(s, 0, "backend", mxCreateString(r.backend.c_str()));
  mxSetField(s, 0, "device_name", mxCreateString(r.device_name.c_str()));
  mxSetField(s, 0, "validated", mxCreateLogicalScalar(r.validated));
  mxSetField(s, 0, "pass", mxCreateLogicalScalar(r.pass));
  mxSetField(s, 0, "reason", mxCreateString(r.reason.c_str()));
  plhs[0] = s;
}

// =========================================================================
//  Problem: method, solver, MIP settings, checkpoint, matrix dtype, GPU precision, matrix files
// =========================================================================

static void cmd_Problem_set_method(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_method requires handle and method string.");
  require_char(prhs[2], "method");
  auto &prob = stored_problem(prhs[1]);
  prob.set_method(dtwc::parse_name(dtwc::method_names, get_string(prhs[2]), "method"));
}

static void cmd_Problem_set_solver(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_solver requires handle and solver string.");
  require_char(prhs[2], "solver");
  auto &prob = stored_problem(prhs[1]);
  const bool ok = prob.set_solver(
    dtwc::parse_name(dtwc::solver_names, get_string(prhs[2]), "solver"));
  plhs[0] = mxCreateLogicalScalar(ok); // false => requested solver not compiled in
}

/// The MIPSettings fields a struct carries, as get_mip_settings returns them.
static const char *mip_setting_names[] = { "mip_gap",       "time_limit_sec", "warm_start",    "numeric_focus",
                                          "mip_focus",     "verbose_solver", "lr_max_nodes" };

enum class MipField { MipGap, TimeLimitSec, WarmStart, NumericFocus, MipFocus, VerboseSolver, LrMaxNodes };

constexpr dtwc::Name<MipField> mip_field_names[] = {
  { "mip_gap", MipField::MipGap },
  { "time_limit_sec", MipField::TimeLimitSec },
  { "warm_start", MipField::WarmStart },
  { "numeric_focus", MipField::NumericFocus },
  { "mip_focus", MipField::MipFocus },
  { "verbose_solver", MipField::VerboseSolver },
  { "lr_max_nodes", MipField::LrMaxNodes },
  { "MipGap", MipField::MipGap },
  { "TimeLimitSec", MipField::TimeLimitSec },
  { "TimeLimit", MipField::TimeLimitSec },
  { "WarmStart", MipField::WarmStart },
  { "NumericFocus", MipField::NumericFocus },
  { "MipFocus", MipField::MipFocus },
  { "VerboseSolver", MipField::VerboseSolver },
  { "LrMaxNodes", MipField::LrMaxNodes },
};

/// set_mip_settings(struct): reads any subset of the MIPSettings fields present (snake_case or CamelCase).
static void cmd_Problem_set_mip_settings(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_mip_settings requires handle and a struct.");
  auto &prob = stored_problem(prhs[1]);
  const mxArray *s = prhs[2];
  require_scalar_struct(
    s,
    "mip_settings (fields: mip_gap, time_limit_sec, warm_start, numeric_focus, "
    "mip_focus, verbose_solver, lr_max_nodes)");

  dtwc::MIPSettings m = prob.mip_settings; // start from current, override present fields
  for (int i = 0; i < mxGetNumberOfFields(s); ++i) {
    const std::string field = mxGetFieldNameByNumber(s, i);
    const MipField which = dtwc::parse_name(mip_field_names, field, "mip setting");
    const mxArray *f = mxGetFieldByNumber(s, 0, i);
    switch (which) {
    case MipField::MipGap: m.mip_gap = get_scalar(f, field.c_str()); break;
    case MipField::TimeLimitSec: m.time_limit_sec = get_exact_int(f, field.c_str()); break;
    case MipField::WarmStart: m.warm_start = get_bool_scalar(f, field.c_str()); break;
    case MipField::NumericFocus: m.numeric_focus = get_exact_int(f, field.c_str()); break;
    case MipField::MipFocus: m.mip_focus = get_exact_int(f, field.c_str()); break;
    case MipField::VerboseSolver: m.verbose_solver = get_bool_scalar(f, field.c_str()); break;
    case MipField::LrMaxNodes: m.lr_max_nodes = get_exact_int<std::int64_t>(f, field.c_str()); break;
    }
  }
  prob.mip_settings = m;
}

/// get_mip_settings() -> struct mirroring MIPSettings (round-trip / introspection).
static void cmd_Problem_get_mip_settings(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_get_mip_settings requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  const auto &m = prob.mip_settings;
  mxArray *s = mxCreateStructMatrix(1, 1, static_cast<int>(std::size(mip_setting_names)), mip_setting_names);
  mxSetField(s, 0, "mip_gap", mxCreateDoubleScalar(m.mip_gap));
  mxSetField(s, 0, "time_limit_sec", mxCreateDoubleScalar(m.time_limit_sec));
  mxSetField(s, 0, "warm_start", mxCreateLogicalScalar(m.warm_start));
  mxSetField(s, 0, "numeric_focus", mxCreateDoubleScalar(m.numeric_focus));
  mxSetField(s, 0, "mip_focus", mxCreateDoubleScalar(m.mip_focus));
  mxSetField(s, 0, "verbose_solver", mxCreateLogicalScalar(m.verbose_solver));
  mxSetField(s, 0, "lr_max_nodes", mxCreateDoubleScalar(static_cast<double>(m.lr_max_nodes)));
  plhs[0] = s;
}

enum class CheckpointField { Directory, SaveInterval, Enabled };

constexpr dtwc::Name<CheckpointField> checkpoint_field_names[] = {
  { "directory", CheckpointField::Directory },
  { "save_interval", CheckpointField::SaveInterval },
  { "enabled", CheckpointField::Enabled },
  { "SaveInterval", CheckpointField::SaveInterval },
  { "RowInterval", CheckpointField::SaveInterval },
};

/// set_checkpoint(handle, struct) -- writes Problem::checkpoint, which
/// fill_distance_matrix() consumes (snake_case or CamelCase field names).
static void cmd_Problem_set_checkpoint(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3)
    throw std::invalid_argument("Problem_set_checkpoint requires handle and a struct.");
  auto &prob = stored_problem(prhs[1]);
  const mxArray *s = prhs[2];
  require_scalar_struct(s, "checkpoint (fields: directory, save_interval, enabled)");

  dtwc::CheckpointOptions options = prob.checkpoint;
  for (int i = 0; i < mxGetNumberOfFields(s); ++i) {
    const std::string field = mxGetFieldNameByNumber(s, i);
    const CheckpointField which = dtwc::parse_name(checkpoint_field_names, field, "checkpoint option");
    const mxArray *f = mxGetFieldByNumber(s, 0, i);
    switch (which) {
    case CheckpointField::Directory:
      require_char(f, "checkpoint.directory");
      options.directory = get_string(f);
      break;
    case CheckpointField::SaveInterval:
      options.save_interval = get_exact_int(f, "checkpoint.save_interval");
      break;
    case CheckpointField::Enabled:
      options.enabled = get_bool_scalar(f, "enabled");
      break;
    }
  }
  prob.checkpoint = options;
}

/// get_checkpoint() -> struct mirroring CheckpointOptions (round-trip).
static void cmd_Problem_get_checkpoint(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_get_checkpoint requires a handle.");
  const auto &options = stored_problem(prhs[1]).checkpoint;
  const char *fields[] = { "directory", "save_interval", "enabled" };
  mxArray *s = mxCreateStructMatrix(1, 1, 3, fields);
  mxSetField(s, 0, "directory", mxCreateString(options.directory.c_str()));
  mxSetField(s, 0, "save_interval", mxCreateDoubleScalar(static_cast<double>(options.save_interval)));
  mxSetField(s, 0, "enabled", mxCreateLogicalScalar(options.enabled));
  plhs[0] = s;
}

/// set_matrix_dtype(name) — the width of the distance matrix's values, by the `--matrix-dtype` names (or single/double).
static void cmd_Problem_set_matrix_dtype(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_matrix_dtype requires handle and dtype name.");
  require_char(prhs[2], "dtype");
  stored_problem(prhs[1])
    .set_matrix_dtype(parse_matlab_precision(get_string(prhs[2]), "MatrixDtype"));
}

/// set_gpu_share(share) — the GPU's share of the work device cpu+gpu splits; -1 measures it, C++ checks the value.
static void cmd_Problem_set_gpu_share(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_gpu_share requires handle and share.");
  stored_problem(prhs[1]).set_gpu_share(get_scalar(prhs[2], "share"));
}

/// set_gpu_precision(name) — what a GPU computes in, by the `--gpu-precision` names.
static void cmd_Problem_set_gpu_precision(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_set_gpu_precision requires handle and precision name.");
  require_char(prhs[2], "precision");
  stored_problem(prhs[1])
    .set_gpu_precision(dtwc::parse_name(dtwc::gpu_precision_names, get_string(prhs[2]), "gpu precision"));
}

static void cmd_Problem_refresh_distance_matrix(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_refresh_distance_matrix requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  prob.refresh_distance_matrix();
}

/// read_distance_matrix(path[, not_computed]): not_computed by the `--not-computed` names.
static void cmd_Problem_read_distance_matrix(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Problem_read_distance_matrix requires handle and path.");
  auto &prob = stored_problem(prhs[1]);
  auto not_computed = dtwc::core::NotComputed::NaN;
  if (nrhs > 3) {
    require_char(prhs[3], "NotComputed");
    not_computed = dtwc::parse_name(dtwc::core::not_computed_names, get_string(prhs[3]), "NotComputed");
  }
  prob.read_distance_matrix(get_path(prhs[2], "path"), not_computed);
}

static void cmd_Problem_max_distance(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_max_distance requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  plhs[0] = mxCreateDoubleScalar(static_cast<double>(prob.max_distance()));
}

static void cmd_Problem_n_clusters(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Problem_n_clusters requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  plhs[0] = mxCreateDoubleScalar(static_cast<double>(prob.n_clusters()));
}

// =========================================================================
//  Checkpoint / resume commands
// =========================================================================

static void cmd_save_checkpoint(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("save_checkpoint requires handle and directory path.");
  require_char(prhs[2], "path");
  auto &prob = stored_problem(prhs[1]);
  // The Problem's metric is part of the checkpoint identity: an L1 and a SquaredL2 matrix
  // over the same data are different numbers.
  dtwc::save_checkpoint(prob, get_string(prhs[2]));
}

static void cmd_load_checkpoint(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("load_checkpoint requires handle and directory path.");
  require_char(prhs[2], "path");
  auto &prob = stored_problem(prhs[1]);
  const bool ok = dtwc::load_checkpoint(prob, get_string(prhs[2]));
  plhs[0] = mxCreateLogicalScalar(ok);
}

// =========================================================================
//  DTW distance
// =========================================================================

/// dtw(x, y, name, value, ...): dtwc::distance::dtw, the checked boundary. The
/// configuration is checked first (core::validate), then x and y: NaN or ±inf is
/// dtwc:invalidArgument naming x or y and the 0-based position, and a missing-data
/// strategy reads NaN as missing.
static void cmd_dtw(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("dtw requires x and y.");
  require_real(prhs[1], "x");
  require_real(prhs[2], "y");
  const auto c = distance_config(nrhs, prhs, 3);
  plhs[0] = mxCreateDoubleScalar(dtwc::distance::dtw(
    std::span<const double>(mxGetDoubles(prhs[1]), mxGetNumberOfElements(prhs[1])),
    std::span<const double>(mxGetDoubles(prhs[2]), mxGetNumberOfElements(prhs[2])),
    c.variant,
    c.band,
    c.metric,
    c.missing));
}

/// cdist(X, Y, ndim, x_dtype, y_dtype, Name, Value, ...) -> n_X x n_Y matrix (double or single).
static void cmd_cdist(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  (void)nlhs;
  if (nrhs < 6)
    throw std::invalid_argument("cdist requires X, Y, ndim, x_dtype, and y_dtype.");
  dtwc::Config cfg;
  std::tie(cfg.device, cfg.device_index) = dtwc::detail::parse_device(dtwc::device());
  cfg = read_keys(cdist_keys, "cdist setting", cfg, nrhs, prhs, 6);

  const auto x_prec = optional_dtype(nrhs, prhs, 4);
  const auto y_prec = optional_dtype(nrhs, prhs, 5);
  const mxArray *ndim_mx = prhs[3];
  dtwc::Data X_data = (x_prec == dtwc::core::Precision::Float32)
                        ? series_data<float>(prhs[1], nullptr, ndim_mx)
                        : series_data<double>(prhs[1], nullptr, ndim_mx);
  dtwc::Data Y_data = (y_prec == dtwc::core::Precision::Float32)
                        ? series_data<float>(prhs[2], nullptr, ndim_mx)
                        : series_data<double>(prhs[2], nullptr, ndim_mx);

  const dtwc::core::DistanceConfig dist_cfg{
    .variant = cfg.variant,
    .metric = cfg.metric,
    .missing = cfg.missing,
    .band = cfg.band,
  };
  const auto n_x = static_cast<std::size_t>(X_data.size());
  const auto n_y = static_cast<std::size_t>(Y_data.size());
  if (cfg.matrix_dtype == dtwc::core::Precision::Float32) {
    const std::vector<float> dists =
      dtwc::cdist_f32(X_data, Y_data, dist_cfg, cfg.device, cfg.device_index, cfg.gpu_precision, cfg.gpu_share,
                      cfg.fallback);
    mxArray *out = mxCreateNumericMatrix(n_x, n_y, mxSINGLE_CLASS, mxREAL);
    float *dst = mxGetSingles(out);
    for (std::size_t i = 0; i < n_x; ++i)
      for (std::size_t j = 0; j < n_y; ++j)
        dst[i + j * n_x] = dists[i * n_y + j]; // column-major
    plhs[0] = out;
  } else {
    const std::vector<double> dists =
      dtwc::cdist(X_data, Y_data, dist_cfg, cfg.device, cfg.device_index, cfg.gpu_precision, cfg.gpu_share, cfg.fallback);
    mxArray *out = mxCreateDoubleMatrix(n_x, n_y, mxREAL);
    double *dst = mxGetDoubles(out);
    for (std::size_t i = 0; i < n_x; ++i)
      for (std::size_t j = 0; j < n_y; ++j)
        dst[i + j * n_x] = dists[i * n_y + j]; // column-major
    plhs[0] = out;
  }
}

static void cmd_soft_dtw_gradient(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("soft_dtw_gradient requires x and y.");
  auto x = to_std_vector(prhs[1], "x");
  auto y = to_std_vector(prhs[2], "y");
  double gamma = 1.0;
  if (nrhs > 3) gamma = get_scalar(prhs[3]);
  plhs[0] = to_row<double>(dtwc::soft_dtw_gradient<double>(x, y, gamma));
}

static void cmd_derivative_transform(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("derivative_transform requires a vector.");
  auto x = to_std_vector(prhs[1]);
  plhs[0] = to_row<double>(dtwc::derivative_transform<double>(x));
}

static void cmd_z_normalize(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("z_normalize requires a vector.");
  auto x = to_std_vector(prhs[1]);
  plhs[0] = to_row<double>(dtwc::core::z_normalized<double>(x.data(), x.size()));
}

// =========================================================================
//  Algorithm commands
// =========================================================================

static void cmd_fast_pam(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("fast_pam requires handle and k.");
  auto &prob = stored_problem(prhs[1]);
  const auto k = get_exact_int<dtwc::index_t>(prhs[2], "k");
  int max_iter = 100;
  if (nrhs > 3) max_iter = get_exact_int(prhs[3], "max_iter");
  const std::uint64_t seed = nrhs > 4 ? get_random_seed(prhs[4]) : dtwc::settings::DEFAULT_RANDOM_SEED;

  plhs[0] = clustering_result_to_mx(dtwc::fast_pam(prob, k, max_iter, seed));
}

static void cmd_fast_clara(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("fast_clara requires handle and k.");
  auto &prob = stored_problem(prhs[1]);

  dtwc::algorithms::CLARAOptions opts;
  opts.n_clusters = get_exact_int<dtwc::index_t>(prhs[2], "k");
  if (nrhs > 3) opts.sample_size = get_exact_int<dtwc::index_t>(prhs[3], "sample_size");
  if (nrhs > 4) opts.n_samples = get_exact_int(prhs[4], "n_samples");
  if (nrhs > 5) opts.max_iter = get_exact_int(prhs[5], "max_iter");
  if (nrhs > 6) opts.random_seed = get_random_seed(prhs[6]);
  opts.gpu_share = prob.gpu_share(); // the Problem's, as Problem.cluster() hands it on

  auto result = dtwc::algorithms::fast_clara(prob, opts);
  plhs[0] = clustering_result_to_mx(result);
}

static void cmd_build_dendrogram(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("build_dendrogram requires a handle.");
  auto &prob = stored_problem(prhs[1]);

  dtwc::algorithms::HierarchicalOptions opts;
  if (nrhs > 2) {
    require_char(prhs[2], "linkage");
    opts.linkage = dtwc::parse_name(dtwc::algorithms::linkage_names, get_string(prhs[2]), "linkage");
  }
  if (nrhs > 3) opts.max_points = get_exact_int<dtwc::index_t>(prhs[3], "max_points");

  auto dend = dtwc::algorithms::build_dendrogram(prob, opts);
  plhs[0] = dendrogram_to_mx(dend);
}

static void cmd_cut_dendrogram(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 4) throw std::invalid_argument("cut_dendrogram requires dendrogram struct, handle, and k.");

  auto dend = mx_to_dendrogram(prhs[1]);
  auto &prob = stored_problem(prhs[2]);
  const auto k = get_exact_int<dtwc::index_t>(prhs[3], "k");

  auto result = dtwc::algorithms::cut_dendrogram(dend, prob, k);
  plhs[0] = clustering_result_to_mx(result);
}

// =========================================================================
//  Scoring commands
// =========================================================================

static void cmd_silhouette(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("silhouette requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  plhs[0] = to_row<double>(dtwc::scores::silhouette(prob));
}

static void cmd_davies_bouldin(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("davies_bouldin requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  plhs[0] = mxCreateDoubleScalar(dtwc::scores::davies_bouldin(prob));
}

static void cmd_dunn(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("dunn requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  plhs[0] = mxCreateDoubleScalar(dtwc::scores::dunn(prob));
}

static void cmd_inertia(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("inertia requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  plhs[0] = mxCreateDoubleScalar(dtwc::scores::inertia(prob));
}

static void cmd_calinski_harabasz(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("calinski_harabasz requires a handle.");
  auto &prob = stored_problem(prhs[1]);
  plhs[0] = mxCreateDoubleScalar(dtwc::scores::calinski_harabasz(prob));
}

static void cmd_adjusted_rand(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("adjusted_rand requires two label vectors.");
  const auto [labels1, labels2] = two_label_vectors(prhs[1], prhs[2]);
  plhs[0] = mxCreateDoubleScalar(dtwc::scores::adjusted_rand(labels1, labels2));
}

static void cmd_normalized_mutual_info(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("normalized_mutual_info requires two label vectors.");
  const auto [labels1, labels2] = two_label_vectors(prhs[1], prhs[2]);
  plhs[0] = mxCreateDoubleScalar(dtwc::scores::normalized_mutual_info(labels1, labels2));
}

// =========================================================================
//  Tier-1: dtwc.cluster, dtwc.load and dtwc.Result are Python's cluster(),
//  load() and Result. dtwc.cluster runs dtwc::run, as dtwc_cl and Python do
//  (run_workflow): the keys set a dtwc::Config, C++ reads a path itself and takes series
//  in memory (Parquet, which parquetread reads, and arrays) as a Data, and the
//  run's dtwc::Result stays here under a handle that dtwc.Result wraps
//  (Result_*). The estimator (DTWClustering) and the Tier-2 functions keep the
//  Problem route: apply hands the Config to a Problem. Text is read by
//  dtwc::read_data, the reader dtwc_cl and Python use.
// =========================================================================

/// The default Config of dtwc.cluster's keys: k, and the device dtwc.device() names.
static dtwc::Config config_defaults(const mxArray *k)
{
  dtwc::Config defaults;
  defaults.k = get_exact_int<dtwc::index_t>(k, "k");
  std::tie(defaults.device, defaults.device_index) = dtwc::detail::parse_device(dtwc::device());
  return defaults;
}

/// apply(handle, k, Name, Value, ...) -> device: a dtwc::Config from k and the
/// keys (a key not given keeps dtwc_cl's default; the device is dtwc.device()'s
/// unless Device names one), handed to the Problem by dtwc::apply, which checks
/// each setting; Name, if given, names the Problem. Returns the device as
/// device_text writes it ('cpu', 'gpu', 'gpu:N').
static void cmd_apply(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("apply requires a handle and k.");
  auto &prob = stored_problem(prhs[1]);
  const dtwc::Config config = read_keys(config_keys, "key", config_defaults(prhs[2]), nrhs, prhs, 3);
  dtwc::apply(config, prob);
  if (!config.name.empty()) prob.set_name(config.name);
  plhs[0] = mxCreateString(dtwc::device_text(config).c_str());
}

/// The run's Result a handle names (run_workflow).
static const dtwc::Result &stored_result(const mxArray *handle)
{
  return *HandleManager<dtwc::Result>::get(get_handle(handle));
}

/// The run of cmd_run_workflow: dtwc::run of `config` on the path source_mx names, or on the series in memory it
/// holds (named by names_mx), its Result stored under a handle, and the struct it returns.
static mxArray *execute_mex_run(dtwc::Config &config, const mxArray *source_mx, const mxArray *names_mx,
                                const mxArray *ndim_mx)
{
  std::optional<dtwc::Data> data;
  if (mxIsChar(source_mx)) {
    if (!mxIsEmpty(names_mx))
      throw std::invalid_argument("run_workflow: names name series in memory; pass {} for a path.");
    config.input = get_string(source_mx);
  } else if (config.dtype == dtwc::core::Precision::Float32) {
    data = series_data<float>(source_mx, names_mx, ndim_mx);
  } else {
    data = series_data<double>(source_mx, names_mx, ndim_mx);
  }
  auto res_ptr = std::make_shared<dtwc::Result>(dtwc::detail::run(config, std::move(data), {}));
  const dtwc::Result &result = *res_ptr;
  const std::string name = dtwc::run_name(config);
  const std::string method_name(dtwc::name_of(dtwc::method_names, result.method()));
  const char *fields[] = { "handle", "labels", "medoids", "cost", "device", "name", "report",
                           "method", "iterations", "converged" };
  // Construct the MATLAB output and handle cell before publishing to HandleManager
  // so any validation/allocation failure never leaves a dangling locked handle.
  mxArray *out = mxCreateStructMatrix(1, 1, 10, fields);
  mxArray *mx_h = handle_to_mx(0);
  mxSetField(out, 0, "handle", mx_h);
  mxSetField(out, 0, "labels", ivec_to_mx_1based(result.labels()));
  mxSetField(out, 0, "medoids", ivec_to_mx_1based(result.medoids()));
  mxSetField(out, 0, "cost", mxCreateDoubleScalar(result.cost()));
  mxSetField(out, 0, "device", mxCreateString(result.device().c_str()));
  mxSetField(out, 0, "name", mxCreateString(name.c_str()));
  mxSetField(out, 0, "report", mxCreateString(result.report().c_str()));
  mxSetField(out, 0, "method", mxCreateString(method_name.c_str()));
  mxSetField(out, 0, "iterations", mxCreateDoubleScalar(static_cast<double>(result.iterations())));
  mxSetField(out, 0, "converged", mxCreateLogicalScalar(result.converged()));
  const uint64_t handle = HandleManager<dtwc::Result>::create(std::move(res_ptr));
  *static_cast<uint64_t *>(mxGetData(mx_h)) = handle;
  return out;
}

/// run_workflow(source, names, ndim, skip_cols, skip_rows, delimiter, dtype, name, output, checkpoint,
/// checkpoint_interval, k, Name, Value, ...) -> struct {handle, labels, medoids, cost, device, name, report, method, iterations, converged}: dtwc::run,
/// the run dtwc_cl makes, which dtwc.cluster calls for a path and for series in memory. `source` is a path C++ reads
/// (CSV/TSV text, a folder of it or an Arrow IPC file, which the run's memory plan may stream through FastCLARA) with
/// its reader options, and `names` {}; or series in memory (Parquet that parquetread read, or arrays), an N x L matrix
/// or a cell of vectors as Problem_set_data takes them (of class double, or single for dtype 'float32'), `ndim` values a
/// time step, named by `names` ({}: 0, 1, ...), skip_cols and skip_rows 0 and delimiter '' (the run refuses a reader
/// option beside series in memory). `output` is the directory the run writes its result files and report into ('' writes
/// none; Config::output is "./results"), `checkpoint` the directory it saves its distance matrix in and resumes from,
/// `checkpoint_interval` the rows between saves. k and the keys are dtwc.cluster's (config_keys); the device is
/// dtwc.device()'s unless Device names one; the run is named Name, else `name` (the Dataset's), else as dtwc_cl names it
/// (run_name). dtwc::apply checks every key on a Problem of no series before anything is read, so a bad value reads as
/// apply says it, whatever the input (run's own check would name dtwc_cl's flags). The Result is stored under a handle
/// after the output struct is built; the labels and medoids come back 1-based, the device as device_text writes it,
/// the report '' under NoReport. MIP solves on the HiGHS this MEX links: no external solver.
static void cmd_run_workflow(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  (void)nlhs;
  if (nrhs < 13)
    throw std::invalid_argument("run_workflow requires source, names, ndim, skip_cols, skip_rows, delimiter, dtype, name, output, checkpoint, checkpoint_interval, and k.");
  dtwc::Config config = read_keys(config_keys, "key", config_defaults(prhs[12]), nrhs, prhs, 13);
  {
    dtwc::Problem settings;
    dtwc::apply(config, settings);
  }
  if (config.name.empty()) config.name = optional_string(nrhs, prhs, 8, "name");
  config.dtype = optional_dtype(nrhs, prhs, 7);
  config.skip_cols = get_exact_int<dtwc::index_t>(prhs[4], "skip_cols");
  config.skip_rows = get_exact_int<dtwc::index_t>(prhs[5], "skip_rows");
  config.delimiter = parse_delimiter(optional_string(nrhs, prhs, 6, "delimiter"));
  config.output = optional_string(nrhs, prhs, 9, "output");
  config.checkpoint = optional_string(nrhs, prhs, 10, "checkpoint");
  config.checkpoint_interval = get_exact_int(prhs[11], "checkpoint_interval");
  plhs[0] = execute_mex_run(config, prhs[1], prhs[2], prhs[3]);
}

/// Result_score(handle, name) -> scalar: the run's Result::score, the score scores::score names. A streamed run holds
/// no series: InvalidInput.
static void cmd_Result_score(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Result_score requires a handle and a score name.");
  require_char(prhs[2], "score");
  const double score = stored_result(prhs[1]).score(get_string(prhs[2]));
  plhs[0] = mxCreateDoubleScalar(score);
}

/// Result_distance_matrix(handle) -> N x N: the run's matrix, filled where its method left it, at its stored width
/// (detail::filled_matrix); a streamed run's is InvalidInput.
static void cmd_Result_distance_matrix(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Result_distance_matrix requires a handle.");
  plhs[0] = full_matrix(dtwc::detail::filled_matrix(stored_result(prhs[1])));
}

/// Result_save(handle, directory): Result::save, the result files dtwc_cl writes, then the run report.
static void cmd_Result_save(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 3) throw std::invalid_argument("Result_save requires a handle and a directory.");
  const auto directory = get_path(prhs[2], "directory");
  stored_result(prhs[1]).save(directory);
}

static void cmd_Result_delete(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("Result_delete requires a handle.");
  HandleManager<dtwc::Result>::destroy(get_handle(prhs[1]));
}

/// read_data(path, skip_cols, skip_rows, delimiter, dtype) -> {series}, {names}, ndim:
/// dtwc::read_data, for CSV/TSV text, folders of it and Arrow IPC, each series a
/// double row, or single for dtype 'float32' (each value the double parse rounded).
/// An Arrow IPC file's Data is a view of it: its names are read through name(i).
static void cmd_read_data(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 4) throw std::invalid_argument("read_data requires a path, skip_cols and skip_rows.");
  const auto path = get_path(prhs[1], "path");
  const auto skip_cols = get_exact_int<dtwc::index_t>(prhs[2], "skip_cols");
  const auto skip_rows = get_exact_int<dtwc::index_t>(prhs[3], "skip_rows");
  const char delimiter = parse_delimiter(optional_string(nrhs, prhs, 4, "delimiter"));
  const dtwc::Data data = dtwc::read_data(path, skip_cols, skip_rows, delimiter, {}, optional_dtype(nrhs, prhs, 5));
  const auto n = static_cast<size_t>(data.size());
  const bool want_names = (nlhs > 1);
  plhs[0] = mxCreateCellMatrix(1, n);
  mxArray *names = want_names ? mxCreateCellMatrix(1, n) : nullptr;
  for (size_t i = 0; i < n; ++i) {
    mxSetCell(plhs[0], i, data.is_f32() ? to_row(data.series_f32(i)) : to_row(data.series(i)));
    if (want_names) mxSetCell(names, i, mxCreateString(std::string(data.name(i)).c_str()));
  }
  if (want_names) plhs[1] = names;
  if (nlhs > 2) plhs[2] = mxCreateDoubleScalar(static_cast<double>(data.ndim));
}

/// parquet_files(path) -> {files}: the Parquet files a path names, as
/// dtwc::read_data lists them (the file, or a folder's .parquet/.pq files, sorted,
/// hidden ones skipped); {} for any other input.
static void cmd_parquet_files(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("parquet_files requires a path.");
  const auto files = dtwc::parquet_files(get_path(prhs[1], "path"));
  plhs[0] = mxCreateCellMatrix(1, files.size());
  for (size_t i = 0; i < files.size(); ++i)
    mxSetCell(plhs[0], i, mxCreateString(dtwc::path_to_utf8(files[i]).c_str()));
}

/// dtype(text) -> char: the canonical name of a dtype spelling, by the C++ table
/// dtwc_cl's --dtype reads ('f32' -> 'float32'); an unknown one is dtwc:invalidArgument.
static void cmd_dtype(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("dtype requires a name.");
  require_char(prhs[1], "dtype");
  const auto precision = parse_matlab_precision(get_string(prhs[1]), "dtype");
  plhs[0] = mxCreateString(std::string(dtwc::name_of(dtwc::core::precision_names, precision)).c_str());
}

/// default_name(path) -> char: the name dtwc_cl gives a run of `path` (its file name
/// without the extension, or its folder's name); 'dataset' for '' (series in memory).
static void cmd_default_name(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
  if (nrhs < 2) throw std::invalid_argument("default_name requires a path.");
  plhs[0] = mxCreateString(dtwc::detail::default_name(get_path(prhs[1], "path")).c_str());
}

// =========================================================================
//  Cleanup callback - called when MEX is unloaded (clear mex / exit)
// =========================================================================

static void cleanup_at_exit()
{
  HandleManager<dtwc::Problem>::drain();
  HandleManager<dtwc::Result>::drain();
}

static bool first_call = true;

// =========================================================================
//  MEX entry point - longjmp-safe error handling
// =========================================================================

void mexFunction(int nlhs, mxArray *plhs[],
                 int nrhs, const mxArray *prhs[])
{
  if (first_call) {
    mexAtExit(cleanup_at_exit);
    first_call = false;
  }

  if (nrhs < 1 || !mxIsChar(prhs[0]))
    mexErrMsgIdAndTxt("dtwc:invalidArgument",
                      "First argument must be a command string.");

  // longjmp-safe: catch C++ exceptions, exit scope, THEN call mexErrMsgIdAndTxt. It does not
  // return, so only trivially destructible locals hold the error (a longer message is cut to
  // the buffer), and cmd lives inside the try, gone before a handler runs.
  const char *error_id = nullptr; // a string literal
  char error_msg[4096];           // written by the handler that sets error_id
  try {
    std::string cmd = get_string(prhs[0]);
    // Device
    if (cmd == "version") {
      if (nlhs > 0) plhs[0] = mxCreateString(DTWC_VERSION_STRING);
    } else if (cmd == "default_random_seed") {
      if (nlhs > 0)
        plhs[0] = mxCreateDoubleScalar(
          static_cast<double>(dtwc::settings::DEFAULT_RANDOM_SEED));
    } else if (cmd == "set_device")
      cmd_set_device(nlhs, plhs, nrhs, prhs);
    else if (cmd == "get_device")
      cmd_get_device(nlhs, plhs, nrhs, prhs);
    else if (cmd == "gpu_available")
      plhs[0] = mxCreateLogicalScalar(dtwc::gpu_available());
    else if (cmd == "gpu_info")
      plhs[0] = mxCreateString(dtwc::gpu_info().c_str());
    // dtwc.test introspection API
    else if (cmd == "test_parallelisation")
      cmd_test_parallelisation(nlhs, plhs, nrhs, prhs);
    else if (cmd == "test_gpu")
      cmd_test_gpu(nlhs, plhs, nrhs, prhs);
    // Problem lifecycle
    else if (cmd == "Problem_new")
      cmd_Problem_new(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_delete")
      cmd_Problem_delete(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_get_info")
      cmd_Problem_get_info(nlhs, plhs, nrhs, prhs);
    // Problem properties
    else if (cmd == "Problem_set_data")
      cmd_Problem_set_data(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_band")
      cmd_Problem_set_band(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_verbose")
      cmd_Problem_set_verbose(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_ram_limit")
      cmd_Problem_set_ram_limit(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_max_iter")
      cmd_Problem_set_max_iter(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_n_repetition")
      cmd_Problem_set_n_repetition(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_n_clusters")
      cmd_Problem_set_n_clusters(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_missing_strategy")
      cmd_Problem_set_missing_strategy(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_device")
      cmd_Problem_set_device(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_variant")
      cmd_Problem_set_variant(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_distance")
      cmd_Problem_set_distance(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_get_size")
      cmd_Problem_get_size(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_get_name")
      cmd_Problem_get_name(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_get_centroids")
      cmd_Problem_get_centroids(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_get_clusters")
      cmd_Problem_get_clusters(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_is_distance_matrix_filled")
      cmd_Problem_is_distance_matrix_filled(nlhs, plhs, nrhs, prhs);
    // Problem: method, solver, MIP settings, GPU precision, matrix dtype, checkpoint, n_clusters
    else if (cmd == "Problem_set_method")
      cmd_Problem_set_method(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_solver")
      cmd_Problem_set_solver(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_mip_settings")
      cmd_Problem_set_mip_settings(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_get_mip_settings")
      cmd_Problem_get_mip_settings(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_gpu_precision")
      cmd_Problem_set_gpu_precision(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_gpu_share")
      cmd_Problem_set_gpu_share(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_matrix_dtype")
      cmd_Problem_set_matrix_dtype(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_checkpoint")
      cmd_Problem_set_checkpoint(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_get_checkpoint")
      cmd_Problem_get_checkpoint(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_n_clusters")
      cmd_Problem_n_clusters(nlhs, plhs, nrhs, prhs);
    // Problem methods
    else if (cmd == "Problem_fill_distance_matrix")
      cmd_Problem_fill_distance_matrix(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_refresh_distance_matrix")
      cmd_Problem_refresh_distance_matrix(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_read_distance_matrix")
      cmd_Problem_read_distance_matrix(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_max_distance")
      cmd_Problem_max_distance(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_dist_by_ind")
      cmd_Problem_dist_by_ind(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_cluster")
      cmd_Problem_cluster(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_find_total_cost")
      cmd_Problem_find_total_cost(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_get_distance_matrix")
      cmd_Problem_get_distance_matrix(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Problem_set_distance_matrix")
      cmd_Problem_set_distance_matrix(nlhs, plhs, nrhs, prhs);
    // Checkpoint / resume
    else if (cmd == "save_checkpoint")
      cmd_save_checkpoint(nlhs, plhs, nrhs, prhs);
    else if (cmd == "load_checkpoint")
      cmd_load_checkpoint(nlhs, plhs, nrhs, prhs);
    // Stateless DTW functions
    else if (cmd == "dtw")
      cmd_dtw(nlhs, plhs, nrhs, prhs);
    else if (cmd == "cdist")
      cmd_cdist(nlhs, plhs, nrhs, prhs);
    else if (cmd == "soft_dtw_gradient")
      cmd_soft_dtw_gradient(nlhs, plhs, nrhs, prhs);
    else if (cmd == "derivative_transform")
      cmd_derivative_transform(nlhs, plhs, nrhs, prhs);
    else if (cmd == "z_normalize")
      cmd_z_normalize(nlhs, plhs, nrhs, prhs);
    // Algorithms
    else if (cmd == "fast_pam")
      cmd_fast_pam(nlhs, plhs, nrhs, prhs);
    else if (cmd == "fast_clara")
      cmd_fast_clara(nlhs, plhs, nrhs, prhs);
    else if (cmd == "build_dendrogram")
      cmd_build_dendrogram(nlhs, plhs, nrhs, prhs);
    else if (cmd == "cut_dendrogram")
      cmd_cut_dendrogram(nlhs, plhs, nrhs, prhs);
    // Scoring
    else if (cmd == "silhouette")
      cmd_silhouette(nlhs, plhs, nrhs, prhs);
    else if (cmd == "davies_bouldin")
      cmd_davies_bouldin(nlhs, plhs, nrhs, prhs);
    else if (cmd == "dunn")
      cmd_dunn(nlhs, plhs, nrhs, prhs);
    else if (cmd == "inertia")
      cmd_inertia(nlhs, plhs, nrhs, prhs);
    else if (cmd == "calinski_harabasz")
      cmd_calinski_harabasz(nlhs, plhs, nrhs, prhs);
    else if (cmd == "adjusted_rand")
      cmd_adjusted_rand(nlhs, plhs, nrhs, prhs);
    else if (cmd == "normalized_mutual_info")
      cmd_normalized_mutual_info(nlhs, plhs, nrhs, prhs);
    // Tier-1: dtwc::run and its Result, a Config applied to a Problem, the C++ reader
    else if (cmd == "run_workflow")
      cmd_run_workflow(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Result_score")
      cmd_Result_score(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Result_distance_matrix")
      cmd_Result_distance_matrix(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Result_save")
      cmd_Result_save(nlhs, plhs, nrhs, prhs);
    else if (cmd == "Result_delete")
      cmd_Result_delete(nlhs, plhs, nrhs, prhs);
    else if (cmd == "apply")
      cmd_apply(nlhs, plhs, nrhs, prhs);
    else if (cmd == "read_data")
      cmd_read_data(nlhs, plhs, nrhs, prhs);
    else if (cmd == "parquet_files")
      cmd_parquet_files(nlhs, plhs, nrhs, prhs);
    else if (cmd == "default_name")
      cmd_default_name(nlhs, plhs, nrhs, prhs);
    else if (cmd == "dtype")
      cmd_dtype(nlhs, plhs, nrhs, prhs);
    else {
      throw std::invalid_argument("Unknown command: '" + cmd + "'.");
    }
  }
  // Catch dtwc::Error leaf types before std::runtime_error, from which they derive.
  catch (const dtwc::UndefinedScore &e) {
    // Must precede InvalidInput: UndefinedScore derives from it.
    error_id = "dtwc:undefinedScore";
    std::snprintf(error_msg, sizeof error_msg, "%s", e.what());
  } catch (const dtwc::InvalidInput &e) {
    error_id = "dtwc:invalidArgument";
    std::snprintf(error_msg, sizeof error_msg, "%s", e.what());
  } catch (const dtwc::SolverError &e) {
    error_id = "dtwc:solverError";
    std::snprintf(error_msg, sizeof error_msg, "%s", e.what());
  } catch (const dtwc::DeviceError &e) {
    error_id = "dtwc:deviceError";
    std::snprintf(error_msg, sizeof error_msg, "%s", e.what());
  } catch (const dtwc::IOError &e) {
    error_id = "dtwc:ioError";
    std::snprintf(error_msg, sizeof error_msg, "%s", e.what());
  } catch (const dtwc::Error &e) {
    error_id = "dtwc:error";
    std::snprintf(error_msg, sizeof error_msg, "%s", e.what());
  } catch (const std::invalid_argument &e) {
    error_id = "dtwc:invalidArgument";
    std::snprintf(error_msg, sizeof error_msg, "%s", e.what());
  } catch (const std::out_of_range &e) {
    error_id = "dtwc:outOfRange";
    std::snprintf(error_msg, sizeof error_msg, "%s", e.what());
  } catch (const std::runtime_error &e) {
    error_id = "dtwc:runtime";
    std::snprintf(error_msg, sizeof error_msg, "%s", e.what());
  } catch (const std::exception &e) {
    error_id = "dtwc:internal";
    std::snprintf(error_msg, sizeof error_msg, "%s", e.what());
  } catch (...) {
    error_id = "dtwc:internal";
    std::snprintf(error_msg, sizeof error_msg, "%s", "Unknown C++ exception");
  }

  // No object with a destructor is alive in this frame here: the jump skips none
  if (error_id)
    mexErrMsgIdAndTxt(error_id, "%s", error_msg);
}
