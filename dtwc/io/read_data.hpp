/**
 * @file read_data.hpp
 * @brief dtwc::read_data: the one way from a CSV/TSV or Arrow IPC path to Data, for dtwc_cl, dtwc::load and Python's
 *        and MATLAB's load(). Parquet is dtwc::io::read_arrow's (io/read_arrow.hpp, dtwc_io).
 *
 * @author Volkan Kumtepeli
 * @date 01 Oct 2026
 */

#pragma once

#include "../Data.hpp"
#include "../base/settings.hpp"
#include "../core/storage.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace dtwc {

/// The input formats: read_data reads Text and Arrow IPC; dtwc::io::read_arrow (dtwc_io) Parquet.
enum class InputFormat { Text, Parquet, ArrowIPC };

/**
 * @brief The reader `path` needs, judged from the file system alone, before any file is opened.
 *
 * A .parquet/.pq file, or a folder holding one, is Parquet; an .arrow/.ipc/.feather file is Arrow IPC; anything else is
 * CSV/TSV text, one file or a folder of them. This reader has no Arrow C++: Parquet is an IOError naming the build
 * option, never read as text (dtwc_cl asks dtwc::io::arrow_format first in a build with Arrow).
 */
InputFormat input_format(const std::filesystem::path &path);

/// A Parquet input's files in read order: the file itself, or a folder's .parquet/.pq files in the order the text
/// reader reads a folder (sorted, hidden files skipped).
std::vector<std::filesystem::path> parquet_files(const std::filesystem::path &path);

/// Whether `path` is an Arrow IPC file: an .arrow/.ipc/.feather name that is not a folder.
bool is_arrow_ipc(const std::filesystem::path &path);

/// Refuse a reader option the input cannot honour, as InvalidInput: a negative skip_cols or skip_rows for any input;
/// skip_cols and skip_rows drop the leading columns and rows of CSV/TSV text or Parquet, delimiter splits text, column
/// selects a Parquet column. `format` is empty for series passed in memory, which no reader parses.
void require_reader_options(std::optional<InputFormat> format, index_t skip_cols, index_t skip_rows, char delimiter,
                            std::string_view column);

/**
 * @brief Read every series a CSV/TSV or Arrow IPC `path` names; Parquet is input_format()'s IOError.
 *
 * - Text: skip_cols leading fields and skip_rows leading lines are dropped; delimiter '\0' is inferred from the
 *   extension. A file holds one series per row, named by its 1-based row number; a folder one series per file, named
 *   by its stem.
 * - Parquet (dtwc::io::read_arrow), each file of a folder alike: skip_cols drops its leading columns and skip_rows its
 *   leading rows. `column` reads one column: a list is one series per row, a scalar one series. Otherwise the first
 *   Float32/Float64 column or list of them decides: a list is one series per row; a scalar the one series when it is
 *   the file's only Float32/Float64 column, else each row is a series of its values in the file's columns, string
 *   columns and a pandas index aside (any other column is an IOError naming it). One series is named by its file's
 *   stem; the rows by the file's first string column (a null: series_<index>), else series_<index>, numbered across a
 *   folder's files.
 * - Arrow IPC (dtwc::io::read_arrow_ipc, io/arrow_ipc.hpp, in every build): the series are the rows of the `data`
 *   column across every record batch, named by a Utf8/LargeUtf8 `name` column (else series_<index>); the schema
 *   metadata `ndim` gives the features per time step. The series are views of the file, read in place.
 *
 * `dtype` is the precision the series are stored in: Float32 rounds each value as it is read (a text value's double
 * parse), never holding a double copy of the series.
 *
 * A null is InvalidInput, an option the format cannot honour InvalidInput, a read failure an IOError naming the file,
 * and memory the system refuses std::bad_alloc (Python's MemoryError; dtwc::run names its stage).
 */
Data read_data(const std::filesystem::path &path, index_t skip_cols = 0, index_t skip_rows = 0, char delimiter = '\0',
               const std::string &column = {}, core::Precision dtype = core::Precision::Float64);

namespace detail {

/// The name of a run, or of a dataset, that was not given one: the input's file
/// name without its extension, or its folder's name; "dataset" for series in
/// memory (an empty path) and for a path that names neither.
std::string default_name(const std::filesystem::path &input);

/// Called in a reader's catch (...): rethrows the exception being handled, an
/// IOError or a std::exception that is no dtwc::Error as an IOError naming
/// `path` ("load: failed to read '<path>': ..."), so every reader says it alike;
/// a std::bad_alloc as it is: memory the system refused is no fault of the file.
[[noreturn]] void rethrow_naming_the_file(const std::filesystem::path &path);

} // namespace detail

} // namespace dtwc
