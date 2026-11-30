/**
 * @file test_io_error_contract.cpp
 * @brief The file-error rule (a file failure is an IOError) at four seams where it had slipped.
 *
 * @details
 *  - Tier-1 load: every reader error became an `IOError`, and `load` added its
 *    `load: failed to read '<path>': ` prefix only to other exceptions, so the
 *    prefix vanished. The type stays `IOError`; the prefix is back.
 *  - `ignoreBOM`: a partial byte-order mark that cannot be handed back named no file.
 *  - The text reader's line loop: a stream that failed mid-file ended the loop as a
 *    file that ended there, and the rows before the failure came back as the dataset.
 *  - `dtwc_cl`: Parquet input on a build without Arrow was `InvalidInput`. A
 *    format this build cannot read is `IOError`; Arrow IPC every build reads.
 *
 * dtwc_cl's pipeline is dtwc::run, which the third case drives; both
 * it and Python's load() read through dtwc::read_data, which the last case drives.
 *
 * @author Volkan Kumtepeli
 * @date 24 Sep 2026
 */

#include "cli/run.hpp"
#include "dtwc.hpp"

#include "../support/scratch_directory.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <istream>
#include <new>
#include <optional>
#include <streambuf>
#include <string>
#include <string_view>
#include <vector>
#include <system_error>

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::MessageMatches;
using Catch::Matchers::StartsWith;
using dtwc::test_support::ScratchDirectory;
namespace fs = std::filesystem;

namespace {

/// Holds one byte at a time, as a pipe's reader may: unget() cannot hand back
/// a byte read before the current one.
class OneByteAtATime : public std::streambuf
{
  std::string bytes_;
  std::size_t next_ = 0;
  char current_ = 0;

protected:
  int_type underflow() override
  {
    if (next_ == bytes_.size()) return traits_type::eof();
    current_ = bytes_[next_++];
    setg(&current_, &current_, &current_ + 1);
    return traits_type::to_int_type(current_);
  }

public:
  explicit OneByteAtATime(std::string bytes) : bytes_(std::move(bytes)) {}
};

/// Serves `text` whole, then fails as a stream buffer does: std::bad_alloc, the memory the system refused, or
/// std::ios_base::failure, which libstdc++'s filebuf throws for a read error.
class FailsAfter : public std::streambuf
{
  std::string text_;
  bool out_of_memory_;
  bool served_ = false;

protected:
  int_type underflow() override
  {
    if (!served_) {
      served_ = true;
      setg(text_.data(), text_.data(), text_.data() + text_.size());
      return traits_type::to_int_type(*gptr());
    }
    if (out_of_memory_) throw std::bad_alloc();
    throw std::ios_base::failure("read error");
  }

public:
  FailsAfter(std::string text, bool out_of_memory) : text_(std::move(text)), out_of_memory_(out_of_memory) {}
};

} // namespace

TEST_CASE("Tier-1 load: a reader IOError keeps its type and names the load",
          "[io][error][load]")
{
  const ScratchDirectory dir{ "io_error_contract" };
  const fs::path missing = dir.path / "missing.csv";
  const fs::path bad = dir.path / "bad.csv";
  std::ofstream(bad, std::ios::binary) << "1,2,x\n4,5,6\n";

  const std::string prefix = "load: failed to read '";
  CHECK_THROWS_MATCHES(dtwc::cluster(dtwc::load(missing), 1), dtwc::IOError,
                       MessageMatches(StartsWith(prefix + missing.string() + "': ")
                                      && ContainsSubstring("could not be opened")));
  CHECK_THROWS_MATCHES(dtwc::cluster(dtwc::load(bad), 1), dtwc::IOError,
                       MessageMatches(StartsWith(prefix + bad.string() + "': ")
                                      && ContainsSubstring("invalid numeric field 'x'")));
}

TEST_CASE("ignoreBOM: a partial mark that cannot be handed back names the file",
          "[io][error][bom]")
{
  OneByteAtATime bytes("\xEF\xBB" "x\n");
  std::istream in(&bytes);
  CHECK_THROWS_MATCHES(dtwc::ignoreBOM(in, "staged/series.csv"), dtwc::IOError,
                       MessageMatches(ContainsSubstring("'staged/series.csv'")
                                      && ContainsSubstring("partial UTF-8 byte-order mark")));
}

TEST_CASE("text reader: a stream that fails mid-file is an exception, never a shorter dataset",
          "[io][error][out_of_memory]")
{
  // std::getline catches what a stream buffer throws and sets badbit, which `while (std::getline(...))` reads as the
  // end of the file: the rows read so far came back as the whole file. The buffer serves two rows, then fails.
  const auto read = [](bool out_of_memory) {
    FailsAfter buffer("1,2,3\n4,5,6\n", out_of_memory);
    std::istream in(&buffer);
    return dtwc::text_io_detail::for_each_data_line(in, "series.csv", 0, -1, [](std::string_view, std::size_t) {});
  };
  SECTION("memory the system refused leaves as std::bad_alloc")
  {
    CHECK_THROWS_AS(read(true), std::bad_alloc);
  }
  SECTION("any other failure of the stream is an IOError naming the file and the row")
  {
    CHECK_THROWS_MATCHES(read(false), dtwc::IOError,
                         MessageMatches(ContainsSubstring("'series.csv'") && ContainsSubstring("row 3")));
  }
}

TEST_CASE("dtwc_cl: an input format this build cannot read is IOError",
          "[cli][io][error]")
{
  // The format is judged by the name alone, before any file is opened: none exists.
  const auto run_on = [](const char *input) {
    dtwc::Config config;
    config.input = input;
    config.k = 2;
    config.output.clear();
    (void)dtwc::run(config);
  };
  // Python's load() calls read_data directly, without run().
  const auto read_on = [](const char *input) { (void)dtwc::read_data(input); };
  const auto check = [](const auto &reach) {
    // Control: the formats every build reads, text and Arrow IPC, fail in their reader, naming the file.
    CHECK_THROWS_MATCHES(reach("missing.csv"), dtwc::IOError,
                         MessageMatches(StartsWith("load: failed to read 'missing.csv': ")));
    CHECK_THROWS_MATCHES(reach("missing.arrow"), dtwc::IOError,
                         MessageMatches(StartsWith("load: failed to read 'missing.arrow': ")));
#ifndef DTWC_HAS_PARQUET
    CHECK_THROWS_MATCHES(reach("missing.parquet"), dtwc::IOError,
                         MessageMatches(ContainsSubstring("Parquet input")
                                        && ContainsSubstring("-DDTWC_ENABLE_ARROW=ON")));
#endif
  };
  check(run_on);
  check(read_on);
#ifdef DTWC_HAS_ARROW
  // The core's reader has no Arrow C++ in any build (dtwc_cl reads Parquet through dtwc_io), so it refuses it here too.
  CHECK_THROWS_MATCHES(read_on("missing.parquet"), dtwc::IOError, MessageMatches(ContainsSubstring("Parquet input")));
#endif
}

TEST_CASE("read_data: a reader option the format cannot honour is InvalidInput",
          "[io][error]")
{
  // Refused before any file is opened (none exists): ignoring it would be silent.
  CHECK_THROWS_MATCHES(dtwc::read_data("missing.csv", 0, 0, '\0', "v"), dtwc::InvalidInput,
                       MessageMatches(ContainsSubstring("--column selects a Parquet column")));
#ifdef DTWC_HAS_PARQUET
  // A build that reads Parquet does so through dtwc_cl's reader, which refuses the text-only option for it.
  dtwc::Config config;
  config.input = "missing.parquet";
  config.k = 2;
  config.delimiter = ';';
  config.output.clear();
  CHECK_THROWS_MATCHES(dtwc::run(config), dtwc::InvalidInput, MessageMatches(ContainsSubstring("--delimiter")));
#endif
#ifdef DTWC_HAS_ARROW
  // The C++ API reads an Arrow IPC path through io::read_arrow, which has no delimiter: it refuses one as read_data does.
  const auto semicolon = dtwc::load("missing.arrow", 0, 0, ';');
  CHECK_THROWS_MATCHES(dtwc::cdist(semicolon, semicolon), dtwc::InvalidInput,
                       MessageMatches(ContainsSubstring("--delimiter")));
#endif
}

TEST_CASE("read_data: a negative skip is InvalidInput for every input", "[io][error]")
{
  // One check where the counts enter the readers, whatever the format, before
  // any file is opened (none exists): the text reader read skip_rows -1 as 0.
  using dtwc::InputFormat;
  for (const std::optional<InputFormat> format : { std::optional<InputFormat>{}, std::optional{ InputFormat::Text },
                                                   std::optional{ InputFormat::Parquet },
                                                   std::optional{ InputFormat::ArrowIPC } }) {
    CHECK_THROWS_MATCHES(dtwc::require_reader_options(format, 0, -1, '\0', ""), dtwc::InvalidInput,
                         MessageMatches(ContainsSubstring("must be non-negative, got -1 and 0.")));
    CHECK_THROWS_MATCHES(dtwc::require_reader_options(format, -1, 0, '\0', ""), dtwc::InvalidInput,
                         MessageMatches(ContainsSubstring("must be non-negative, got 0 and -1.")));
  }
  // dtwc_cl's pipeline, and C++ and Python reading text, reach it.
  dtwc::Config config;
  config.input = "missing.csv";
  config.k = 2;
  config.skip_rows = -1;
  config.output.clear();
  CHECK_THROWS_MATCHES(dtwc::run(config), dtwc::InvalidInput, MessageMatches(ContainsSubstring("--skip-rows")));
  CHECK_THROWS_MATCHES(dtwc::read_data("missing.csv", 0, -1), dtwc::InvalidInput,
                       MessageMatches(ContainsSubstring("--skip-rows")));
}

TEST_CASE("read_data: a folder is text whatever its name", "[io][load]")
{
  // Only a file's extension names its format: a folder named runs.arrow that
  // holds CSV files is not an Arrow file to open (or to refuse without Arrow).
  const ScratchDirectory dir{ "read_data_folder" };
  const fs::path folder = dir.path / "runs.arrow";
  fs::create_directories(folder);
  std::ofstream(folder / "a.csv", std::ios::binary) << "1\n2\n";
  const auto data = dtwc::read_data(folder);
  REQUIRE(data.size() == 1);
  CHECK(data.p_names.front() == "a");
  CHECK(data.p_vec.front() == std::vector<double>{ 1.0, 2.0 });
}
