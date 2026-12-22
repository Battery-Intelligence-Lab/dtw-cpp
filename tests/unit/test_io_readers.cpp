/**
 * @file test_io_readers.cpp
 * @brief The Parquet route of dtwc::io::read_arrow, and the Parquet reader's
 *        streaming entries: names, values, nulls, offsets, metadata.
 *
 * Each test builds a Parquet fixture with the Arrow C++ API in a temp
 * directory, then exercises the reader. The tests are gated on DTWC_HAS_ARROW /
 * DTWC_HAS_PARQUET exactly like the readers themselves (see dtwc/CMakeLists.txt);
 * when Arrow is not built the file registers a single skipped case. Arrow IPC,
 * which every build reads, is tests/unit/io/test_arrow_ipc.cpp's.
 *
 * @author Volkan Kumtepeli
 * @date 07 Jul 2026
 */

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "../support/scratch_directory.hpp"

#if !defined(DTWC_HAS_ARROW)

TEST_CASE("I/O reader hardening tests skipped", "[io]")
{
  SKIP("DTWC_HAS_ARROW not defined — Arrow/Parquet readers not built");
}

#else

#include <arrow/api.h>
#include <arrow/io/api.h>

#include <base/error.hpp>
#include <core/portable_random.hpp>
#include <fileOperations.hpp>
#include <io/read_arrow.hpp>

#if defined(DTWC_HAS_PARQUET)
#include <parquet/arrow/writer.h>
#include <algorithms/detail/fast_clara_plan.hpp>
#include <algorithms/detail/fast_clara_stream.hpp>
#include <algorithms/fast_clara.hpp>
#include <api.hpp>
#include <cli/config.hpp>
#include <io/parquet_chunk_reader.hpp>
#include <Problem.hpp>
#include <warping.hpp> // detail::require_finite, the refusals' text
#endif

using Catch::Matchers::WithinAbs;

namespace {

template <class T>
T unwrap(arrow::Result<T> r)
{
  REQUIRE(r.ok());
  return r.ValueOrDie(); // reference, copied out (cheap for shared_ptr)
}

/// The directory of every file this binary writes: unique to the process, removed at exit.
std::filesystem::path tmpdir()
{
  static const dtwc::test_support::ScratchDirectory dir{ "io_reader_test" };
  return dir.path;
}

// Build a List<Float64> array from ragged series.
std::shared_ptr<arrow::Array> make_list_f64(const std::vector<std::vector<double>> &series,
                                            arrow::MemoryPool *pool = arrow::default_memory_pool())
{
  auto vb = std::make_shared<arrow::DoubleBuilder>(pool);
  arrow::ListBuilder lb(pool, vb);
  for (const auto &s : series) {
    REQUIRE(lb.Append().ok());
    REQUIRE(vb->AppendValues(s).ok());
  }
  std::shared_ptr<arrow::Array> out;
  REQUIRE(lb.Finish(&out).ok());
  return out;
}

// A list column holding a null cell, and one holding a null inside a cell.
std::vector<std::pair<std::string, std::shared_ptr<arrow::Array>>> null_lists()
{
  auto pool = arrow::default_memory_pool();
  std::vector<std::pair<std::string, std::shared_ptr<arrow::Array>>> out;
  for (const bool null_cell : { true, false }) {
    auto vb = std::make_shared<arrow::DoubleBuilder>(pool);
    arrow::ListBuilder lb(pool, vb);
    REQUIRE(lb.Append().ok());
    if (null_cell) {
      REQUIRE(vb->AppendValues(std::vector<double>{ 1.0, 2.0 }).ok());
      REQUIRE(lb.AppendNull().ok());
    } else {
      REQUIRE(vb->Append(1.0).ok());
      REQUIRE(vb->AppendNull().ok());
      REQUIRE(vb->Append(3.0).ok());
    }
    std::shared_ptr<arrow::Array> arr;
    REQUIRE(lb.Finish(&arr).ok());
    out.emplace_back(null_cell ? "null cell" : "null element", arr);
  }
  return out;
}

} // namespace

// -------------------------- Parquet reader ----------------------------

#if defined(DTWC_HAS_PARQUET)

namespace {

void write_parquet(const std::filesystem::path &path,
                   const std::shared_ptr<arrow::Table> &table, std::int64_t rows_per_group = 1024,
                   arrow::MemoryPool *pool = arrow::default_memory_pool())
{
  auto out = unwrap(arrow::io::FileOutputStream::Open(dtwc::path_to_utf8(path))); // Arrow paths are UTF-8
  REQUIRE(parquet::arrow::WriteTable(*table, pool, out, rows_per_group,
                                     parquet::WriterProperties::Builder().memory_pool(pool)->build())
            .ok());
  REQUIRE(out->Close().ok());
}

/// FastCLARA streamed from the Parquet file `path` a row group at a time, within `limit` bytes: the stream dtwc_cl's
/// run makes of a file that does not fit its RAM limit. `prob` holds no series.
dtwc::core::ClusteringResult streamed_from_parquet(dtwc::Problem &prob, dtwc::algorithms::CLARAOptions options,
                                                   const std::filesystem::path &path, const std::string &column,
                                                   std::size_t limit)
{
  const dtwc::io::ParquetChunkReader reader(path, column);
  options.ram_limit_bytes = limit;
  const auto plan = dtwc::algorithms::detail::resolve_clara_plan(reader.logical_series_count(), options, "fast_clara");
  return dtwc::algorithms::detail::fast_clara_chunked<false>(prob, options, reader, plan);
}

// Build a List<Float32> array from ragged series.
std::shared_ptr<arrow::Array> make_list_f32(const std::vector<std::vector<float>> &series)
{
  auto pool = arrow::default_memory_pool();
  auto vb = std::make_shared<arrow::FloatBuilder>(pool);
  arrow::ListBuilder lb(pool, vb);
  for (const auto &s : series) {
    REQUIRE(lb.Append().ok());
    REQUIRE(vb->AppendValues(s).ok());
  }
  std::shared_ptr<arrow::Array> out;
  REQUIRE(lb.Finish(&out).ok());
  return out;
}

} // namespace

TEST_CASE("Parquet chunk extractors reject corrupt list offsets",
          "[io][parquet][streaming][security]")
{
  arrow::DoubleBuilder values_builder(arrow::default_memory_pool());
  REQUIRE(values_builder.AppendValues(
    std::vector<double>{1.0, 2.0, 3.0, 4.0, 5.0}).ok());
  std::shared_ptr<arrow::Array> values;
  REQUIRE(values_builder.Finish(&values).ok());

  auto offsets = arrow::Buffer::FromVector(
    std::vector<int32_t>{0, 6, 3});
  auto type = arrow::list(arrow::float64());
  auto list = std::static_pointer_cast<arrow::Array>(
    std::make_shared<arrow::ListArray>(
      type, /*length=*/2, offsets, values));
  auto column = std::make_shared<arrow::ChunkedArray>(list);

  std::vector<std::vector<dtwc::data_t>> f64;
  std::vector<std::vector<float>> f32;
  CHECK_THROWS_WITH(
    dtwc::io::detail::extract_series_from_column(column, type, f64),
    Catch::Matchers::ContainsSubstring("outside the values buffer"));
  CHECK_THROWS_WITH(
    dtwc::io::detail::extract_series_from_column(column, type, f32),
    Catch::Matchers::ContainsSubstring("outside the values buffer"));

  // The range of the chunk's values is checked before they are sliced for their null count: past the values, over
  // values that hold a null, the refusal is the corrupt chunk's, not the null's.
  arrow::DoubleBuilder with_null_builder(arrow::default_memory_pool());
  REQUIRE(with_null_builder.Append(1.0).ok());
  REQUIRE(with_null_builder.AppendNull().ok());
  REQUIRE(with_null_builder.AppendValues(std::vector<double>{3.0, 4.0, 5.0}).ok());
  std::shared_ptr<arrow::Array> with_null;
  REQUIRE(with_null_builder.Finish(&with_null).ok());
  auto past_the_values = std::static_pointer_cast<arrow::Array>(
    std::make_shared<arrow::ListArray>(
      type, /*length=*/2, arrow::Buffer::FromVector(std::vector<int32_t>{0, 2, 9}), with_null));
  CHECK_THROWS_WITH(
    dtwc::io::detail::extract_series_from_column(
      std::make_shared<arrow::ChunkedArray>(past_the_values), type, f64),
    Catch::Matchers::ContainsSubstring("outside the values buffer"));
}

TEST_CASE("Parquet: scalar Float64 column still reads", "[io][parquet]")
{
  // Positive control: the common Float64 scalar path must survive the fix.
  auto pool = arrow::default_memory_pool();
  arrow::DoubleBuilder db(pool);
  REQUIRE(db.AppendValues(std::vector<double>{ 1.0, 2.0, 3.0 }).ok());
  std::shared_ptr<arrow::Array> arr;
  REQUIRE(db.Finish(&arr).ok());
  auto schema = arrow::schema({ arrow::field("v", arrow::float64()) });
  auto table = arrow::Table::Make(schema, { arr });
  auto tmp = tmpdir() / "scalar_f64.parquet";
  write_parquet(tmp, table);

  auto data = dtwc::io::read_arrow(tmp, "v");
  REQUIRE(data.size() == 1);
  CHECK(data.name(0) == "scalar_f64"); // one scalar column is one series, named by its file
  REQUIRE(data.p_vec[0].size() == 3);
  CHECK_THAT(data.p_vec[0][0], WithinAbs(1.0, 1e-12));
  CHECK_THAT(data.p_vec[0][2], WithinAbs(3.0, 1e-12));
  std::filesystem::remove(tmp);
}

TEST_CASE("Parquet chunk metadata preserves scalar-column series semantics",
          "[io][parquet][streaming]")
{
  auto pool = arrow::default_memory_pool();
  arrow::DoubleBuilder db(pool);
  REQUIRE(db.AppendValues(std::vector<double>{ 1.0, 2.0, 3.0, 4.0 }).ok());
  std::shared_ptr<arrow::Array> arr;
  REQUIRE(db.Finish(&arr).ok());
  auto schema = arrow::schema({ arrow::field("v", arrow::float64()) });
  auto tmp = tmpdir() / "scalar_chunk_contract.parquet";
  write_parquet(tmp, arrow::Table::Make(schema, { arr }));

  {
    dtwc::io::ParquetChunkReader reader(tmp, "v");
    CHECK(reader.total_rows() == 4);
    CHECK_FALSE(reader.is_list_layout());
    CHECK(reader.logical_series_count() == 1);
    CHECK(reader.estimated_resident_bytes(false) > 0);
  }
  std::filesystem::remove(tmp);
}

TEST_CASE("Parquet: scalar Float32 column converted to double", "[io][parquet]")
{
  // Bug 1 (scalar path): the eager reader cast every scalar chunk to
  // DoubleArray; find_column accepts Float32 columns, so an f32 file was read as
  // doubles (garbage + OOB). The fix adds the FLOAT branch (convert to data_t).
  // PRE-FIX the value assertions see garbage (or crash on the OOB read);
  // POST-FIX they see the exact converted values.
  auto pool = arrow::default_memory_pool();
  arrow::FloatBuilder fb(pool);
  REQUIRE(fb.AppendValues(std::vector<float>{ 1.5f, 2.5f, 3.5f, 4.5f }).ok());
  std::shared_ptr<arrow::Array> arr;
  REQUIRE(fb.Finish(&arr).ok());
  auto schema = arrow::schema({ arrow::field("v", arrow::float32()) });
  auto table = arrow::Table::Make(schema, { arr });
  auto tmp = tmpdir() / "scalar_f32.parquet";
  write_parquet(tmp, table);

  auto data = dtwc::io::read_arrow(tmp, "v");
  REQUIRE(data.size() == 1);
  const auto &s = data.p_vec[0];
  REQUIRE(s.size() == 4);
  CHECK_THAT(s[0], WithinAbs(1.5, 1e-6));
  CHECK_THAT(s[1], WithinAbs(2.5, 1e-6));
  CHECK_THAT(s[2], WithinAbs(3.5, 1e-6));
  CHECK_THAT(s[3], WithinAbs(4.5, 1e-6));
  std::filesystem::remove(tmp);
}

TEST_CASE("Parquet: List<Float32> column converted to double", "[io][parquet]")
{
  // Bug 1 (list path): list values were cast to DoubleArray with no FLOAT
  // branch. PRE-FIX garbage/OOB; POST-FIX exact conversion.
  auto arr = make_list_f32({ { 1.5f, 2.5f, 3.5f }, { 4.5f, 5.5f } });
  auto schema = arrow::schema({ arrow::field("data", arr->type()) });
  auto table = arrow::Table::Make(schema, { arr });
  auto tmp = tmpdir() / "list_f32.parquet";
  write_parquet(tmp, table);

  auto data = dtwc::io::read_arrow(tmp, "data");
  REQUIRE(data.size() == 2);
  REQUIRE(data.p_vec[0].size() == 3);
  REQUIRE(data.p_vec[1].size() == 2);
  CHECK_THAT(data.p_vec[0][0], WithinAbs(1.5, 1e-6));
  CHECK_THAT(data.p_vec[0][2], WithinAbs(3.5, 1e-6));
  CHECK_THAT(data.p_vec[1][1], WithinAbs(5.5, 1e-6));

  auto auto_detected = dtwc::io::read_arrow(tmp);
  REQUIRE(auto_detected.size() == data.size());
  CHECK(auto_detected.p_vec == data.p_vec);

  {
    dtwc::io::ParquetChunkReader reader(tmp); // same shared auto-detection
    CHECK(reader.is_list_layout());
    CHECK(reader.logical_series_count() == 2);
    CHECK(reader.estimated_resident_bytes(false)
          >= reader.estimated_resident_bytes(true));
    CHECK(reader.estimated_materialization_peak_bytes(true)
          >= reader.estimated_resident_bytes(false));
    CHECK_THROWS_WITH(
      reader.row_groups_per_batch(0, true),
      Catch::Matchers::ContainsSubstring("one row group needs"));
    CHECK(reader.row_groups_per_batch(
            std::numeric_limits<size_t>::max(), true) == 1);
    auto sparse = reader.read_rows({1, 0});
    REQUIRE(sparse.size() == 2);
    CHECK(sparse.name(0) == "series_1");
    CHECK(sparse.name(1) == "series_0");
    auto sparse_f32 = reader.read_rows<float>({1, 0});
    REQUIRE(sparse_f32.is_f32());
    CHECK(sparse_f32.name(0) == "series_1");
    CHECK_THAT(sparse_f32.series_f32(1)[2], WithinAbs(3.5f, 1e-6f));
    auto duplicates = reader.read_rows({1, 1});
    REQUIRE(duplicates.size() == 2);
    CHECK(duplicates.p_vec[0] == duplicates.p_vec[1]);
  }
  std::filesystem::remove(tmp);
}

TEST_CASE("Parquet metadata estimate uses decoded list values, not dictionary pages",
          "[io][parquet][streaming][ram]")
{
  constexpr size_t rows = 128;
  constexpr size_t values_per_row = 256;
  std::vector<std::vector<double>> series(
    rows, std::vector<double>(values_per_row, 7.0));
  auto arr = make_list_f64(series);
  auto schema = arrow::schema({ arrow::field("series", arr->type()) });
  auto tmp = tmpdir() / "dictionary_compressed_lists.parquet";
  write_parquet(tmp, arrow::Table::Make(schema, { arr }));

  {
    dtwc::io::ParquetChunkReader reader(tmp, "series");
    const size_t decoded_values = rows * values_per_row * sizeof(double);
    CHECK(reader.logical_series_count() == static_cast<int64_t>(rows));
    CHECK(reader.estimated_resident_bytes(false) >= decoded_values);
    CHECK(reader.estimated_materialization_peak_bytes(false)
          >= 2 * decoded_values);
    // read_rows holds the selected series' objects beside one decode before it decodes: a byte less is refused.
    const size_t first_decode = dtwc::io::ParquetChunkReader::series_bytes(0, 1, false) + reader.decode_bytes();
    CHECK_THROWS_WITH(reader.read_rows({ 0 }, first_decode - 1),
                      Catch::Matchers::ContainsSubstring("decoding their rows needs"));
    CHECK(reader.read_rows({ 0 }, first_decode).size() == 1);
  }
  std::filesystem::remove(tmp);
}

TEST_CASE("Parquet series selection maps Arrow fields to physical leaf columns",
          "[io][parquet][streaming][schema]")
{
  arrow::DoubleBuilder a_builder(arrow::default_memory_pool());
  arrow::DoubleBuilder b_builder(arrow::default_memory_pool());
  REQUIRE(a_builder.AppendValues(std::vector<double>{11.0, 12.0}).ok());
  REQUIRE(b_builder.AppendValues(std::vector<double>{21.0, 22.0}).ok());
  std::shared_ptr<arrow::Array> a;
  std::shared_ptr<arrow::Array> b;
  REQUIRE(a_builder.Finish(&a).ok());
  REQUIRE(b_builder.Finish(&b).ok());
  const arrow::FieldVector metadata_fields{
    arrow::field("a", arrow::float64()),
    arrow::field("b", arrow::float64())};
  auto metadata = unwrap(arrow::StructArray::Make({a, b}, metadata_fields));
  auto series = make_list_f64({{1.0, 2.0}, {3.0, 4.0, 5.0}});
  auto schema = arrow::schema({
    arrow::field("metadata", metadata->type()),
    arrow::field("series", series->type())});
  auto tmp = tmpdir() / "preceding_multi_leaf.parquet";
  write_parquet(tmp, arrow::Table::Make(schema, {metadata, series}));

  auto eager = dtwc::io::read_arrow(tmp, "series");
  REQUIRE(eager.size() == 2);
  CHECK(eager.p_vec[0] == std::vector<double>{1.0, 2.0});
  CHECK(eager.p_vec[1] == std::vector<double>{3.0, 4.0, 5.0});
  auto eager_auto = dtwc::io::read_arrow(tmp);
  CHECK(eager_auto.p_vec == eager.p_vec);
  {
    dtwc::io::ParquetChunkReader reader(tmp, "series");
    CHECK(reader.logical_series_count() == 2);
    auto sparse = reader.read_rows({1});
    CHECK(sparse.p_vec[0] == eager.p_vec[1]);
  }
  std::filesystem::remove(tmp);
}

TEST_CASE("Parquet folder: the text reader's file order, unique names, UTF-8 stems",
          "[io][parquet]")
{
  // Each list file restarted its names at series_0, a scalar file was named
  // by its stem in the ANSI code page (and Arrow could not open the file),
  // and a hidden file was read as series.
  const auto folder = tmpdir() / "parquet_folder";
  std::filesystem::create_directories(folder);
  const auto write_list = [&](const std::string &stem, const std::vector<std::vector<double>> &rows) {
    const auto series = make_list_f64(rows);
    write_parquet(folder / (stem + ".parquet"),
                  arrow::Table::Make(arrow::schema({ arrow::field("series", series->type()) }), { series }));
  };
  write_list("b", { { 3.0 }, { 4.0 } });
  write_list("a", { { 1.0 }, { 2.0 } });
  write_list(".hidden", { { 9.0 } });
  arrow::DoubleBuilder scalar_builder;
  REQUIRE(scalar_builder.AppendValues(std::vector<double>{ 5.0, 6.0 }).ok());
  std::shared_ptr<arrow::Array> scalar;
  REQUIRE(scalar_builder.Finish(&scalar).ok());
  write_parquet(folder / dtwc::utf8_to_path("caf\xC3\xA9.parquet"),
                arrow::Table::Make(arrow::schema({ arrow::field("v", arrow::float64()) }), { scalar }));

  const auto data = dtwc::io::read_arrow(folder);
  CHECK(data.p_names
        == std::vector<std::string>{ "series_0", "series_1", "series_2", "series_3", "caf\xC3\xA9" });
  CHECK(data.p_vec == std::vector<std::vector<double>>{ { 1.0 }, { 2.0 }, { 3.0 }, { 4.0 }, { 5.0, 6.0 } });
  std::filesystem::remove_all(folder);
}

TEST_CASE("Parquet: a null in a scalar column is rejected, not read as garbage",
          "[io][parquet][security]")
{
  // Neither Parquet reader looked at nulls. A null slot in
  // a scalar column carries whatever the values buffer happens to hold, and
  // that value went straight into the DTW distances. arrow_c_data.cpp already
  // rejects nulls; the Parquet readers must match. PRE-FIX both calls below
  // return successfully with a fabricated value.
  auto pool = arrow::default_memory_pool();
  arrow::DoubleBuilder db(pool);
  REQUIRE(db.Append(1.0).ok());
  REQUIRE(db.AppendNull().ok());
  REQUIRE(db.Append(3.0).ok());
  std::shared_ptr<arrow::Array> arr;
  REQUIRE(db.Finish(&arr).ok());
  auto schema = arrow::schema({ arrow::field("v", arrow::float64()) });
  auto tmp = tmpdir() / "scalar_null.parquet";
  write_parquet(tmp, arrow::Table::Make(schema, { arr }));

  CHECK_THROWS_WITH(dtwc::io::read_arrow(tmp, "v"),
                    Catch::Matchers::ContainsSubstring("null"));

  auto column = std::make_shared<arrow::ChunkedArray>(arr);
  std::vector<std::vector<dtwc::data_t>> f64;
  std::vector<std::vector<float>> f32;
  CHECK_THROWS_WITH(
    dtwc::io::detail::extract_series_from_column(column, arrow::float64(), f64),
    Catch::Matchers::ContainsSubstring("null"));
  CHECK_THROWS_WITH(
    dtwc::io::detail::extract_series_from_column(column, arrow::float64(), f32),
    Catch::Matchers::ContainsSubstring("null"));
  std::filesystem::remove(tmp);
}

TEST_CASE("Parquet: a null list cell or null list element is rejected",
          "[io][parquet][security]")
{
  // A null LIST cell used to yield a wrong (empty or shifted) series; a null
  // element inside an otherwise valid cell used to yield raw buffer bytes.
  for (const auto &[label, arr] : null_lists()) {
    CAPTURE(label);
    auto schema = arrow::schema({ arrow::field("series", arr->type()) });
    auto tmp = tmpdir() / ("list_" + label.substr(5) + ".parquet");
    write_parquet(tmp, arrow::Table::Make(schema, { arr }));
    CHECK_THROWS_WITH(dtwc::io::read_arrow(tmp, "series"),
                      Catch::Matchers::ContainsSubstring("null"));

    auto column = std::make_shared<arrow::ChunkedArray>(arr);
    std::vector<std::vector<dtwc::data_t>> f64;
    std::vector<std::vector<float>> f32;
    CHECK_THROWS_WITH(
      dtwc::io::detail::extract_series_from_column(column, arr->type(), f64),
      Catch::Matchers::ContainsSubstring("null"));
    CHECK_THROWS_WITH(
      dtwc::io::detail::extract_series_from_column(column, arr->type(), f32),
      Catch::Matchers::ContainsSubstring("null"));
    std::filesystem::remove(tmp);
  }

  // Only the rows that are read are checked: a null in a row --skip-rows drops is no refusal, as in a CSV file's
  // skipped lines.
  auto pool = arrow::default_memory_pool();
  auto values_builder = std::make_shared<arrow::DoubleBuilder>(pool);
  arrow::ListBuilder list_builder(pool, values_builder);
  REQUIRE(list_builder.Append().ok());
  REQUIRE(values_builder->Append(1.0).ok());
  REQUIRE(values_builder->AppendNull().ok());
  REQUIRE(list_builder.Append().ok());
  REQUIRE(values_builder->AppendValues(std::vector<double>{ 4.0, 5.0 }).ok());
  std::shared_ptr<arrow::Array> rows;
  REQUIRE(list_builder.Finish(&rows).ok());
  auto tmp = tmpdir() / "list_null_in_skipped_row.parquet";
  write_parquet(tmp, arrow::Table::Make(arrow::schema({ arrow::field("series", rows->type()) }), { rows }));
  CHECK_THROWS_WITH(dtwc::io::read_arrow(tmp, "series"), Catch::Matchers::ContainsSubstring("null"));
  CHECK(dtwc::io::read_arrow(tmp, "series", 0, 1).p_vec == std::vector<std::vector<double>>{ { 4.0, 5.0 } });
  std::filesystem::remove(tmp);
}

// The reader fixtures tests/python/test_io.py and tests/matlab/test_tier1_route_parity.m read too, written by
// tests/data/reader/make_parquet_fixtures.py: one file per layout, the same series and names in every language.
TEST_CASE("Parquet: each layout's series and names as Python and MATLAB read them", "[io][parquet]")
{
  using Series = std::vector<std::vector<double>>;
  using Names = std::vector<std::string>;
  const auto fixture = [](const char *name) {
    return std::filesystem::path{ DTWC_TEST_DATA_DIR }.parent_path() / "tests" / "data" / "reader" / name;
  };
  // Three Float32/Float64 columns: each row a series, named by the string id.
  const auto rows = dtwc::io::read_arrow(fixture("parquet_rows.parquet"));
  CHECK(rows.p_vec == Series{ { 0, 0.5, 0.25 }, { 1, 1.5, 1.25 }, { 10, 10.5, 10.25 } });
  CHECK(rows.p_names == Names{ "a", "b", "c" });
  // --skip-cols 1 --skip-rows 1: the id column, dropped, names nothing; the rows count after the first.
  const auto skipped = dtwc::io::read_arrow(fixture("parquet_rows.parquet"), "", 1, 1);
  CHECK(skipped.p_vec == Series{ { 1, 1.5, 1.25 }, { 10, 10.5, 10.25 } });
  CHECK(skipped.p_names == Names{ "series_0", "series_1" });
  // A list column: a series per row, named by the string column, a null as series_<i>.
  const auto list = dtwc::io::read_arrow(fixture("parquet_list.parquet"));
  CHECK(list.p_vec == Series{ { 0, 0.5 }, { 2.5, 1, 0.25 }, { 9, 9.5 } });
  CHECK(list.p_names == Names{ "x", "series_1", "z" });
  // One Float64 column: one series, named by its file.
  const auto one = dtwc::io::read_arrow(fixture("parquet_one_column.parquet"));
  CHECK(one.p_vec == Series{ { 3, 1, 4, 1.5 } });
  CHECK(one.p_names == Names{ "parquet_one_column" });
  // The unnamed index of a pandas frame, here of floats, is no sample.
  const auto index = dtwc::io::read_arrow(fixture("parquet_index.parquet"));
  CHECK(index.p_vec == Series{ { 0, 0.5 }, { 1, 1.5 } });
  CHECK(index.p_names == Names{ "series_0", "series_1" });
}

TEST_CASE("Parquet: a sample column neither Float32/Float64 nor a string is refused by name",
          "[io][parquet]")
{
  // Each row is a series of the file's float columns, so an integer id would be one of its samples.
  arrow::Int64Builder ids;
  arrow::DoubleBuilder t0;
  arrow::DoubleBuilder t1;
  REQUIRE(ids.AppendValues(std::vector<int64_t>{ 1, 2 }).ok());
  REQUIRE(t0.AppendValues(std::vector<double>{ 0.0, 1.0 }).ok());
  REQUIRE(t1.AppendValues(std::vector<double>{ 0.5, 1.5 }).ok());
  auto schema = arrow::schema({ arrow::field("id", arrow::int64()), arrow::field("t0", arrow::float64()),
                                arrow::field("t1", arrow::float64()) });
  const auto tmp = tmpdir() / "int_id.parquet";
  write_parquet(tmp, arrow::Table::Make(schema, { unwrap(ids.Finish()), unwrap(t0.Finish()), unwrap(t1.Finish()) }));
  CHECK_THROWS_MATCHES(
    dtwc::io::read_arrow(tmp), dtwc::IOError,
    Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring(
      "Parquet column 'id' is int64, neither Float32/Float64 nor Utf8/LargeUtf8, so it cannot be a sample of the "
      "series each row holds; drop the leading columns with --skip-cols (skip_cols), or read one column with "
      "--column.")));
  // Either way out reads the file.
  CHECK(dtwc::io::read_arrow(tmp, "", 1).p_vec == std::vector<std::vector<double>>{ { 0.0, 0.5 }, { 1.0, 1.5 } });
  CHECK(dtwc::io::read_arrow(tmp, "t1").p_vec == std::vector<std::vector<double>>{ { 0.5, 1.5 } });
  std::filesystem::remove(tmp);
}

TEST_CASE("Parquet: the index of a pandas frame is no sample", "[io][parquet]")
{
  // pandas writes it as a column like the others and lists it in the JSON it leaves in the schema's metadata.
  const auto samples = [](const std::string &json) {
    const auto f64 = arrow::float64();
    const auto schema = arrow::schema(
      { arrow::field("t0", f64), arrow::field("t1", f64), arrow::field("stop", f64),
        arrow::field("Capacity [Ah]", f64), arrow::field("T (\xC2\xB0" "C) \"\xF0\x9F\x94\x8B\"", f64) },
      arrow::key_value_metadata({ "pandas" }, { json }));
    return dtwc::io::detail::resolve_parquet_layout(schema, "").samples.size();
  };
  CHECK(samples(R"({"index_columns": [], "columns": []})") == 5);
  CHECK(samples(R"({"index_columns": ["stop"], "columns": []})") == 4);
  CHECK(samples(R"({"columns":[],"index_columns":["stop"]})") == 4); // JSON without spaces, in another order
  CHECK(samples(R"({"index_columns": ["Capacity [Ah]", "T (\u00b0C) \"\ud83d\udd0b\""], "columns": []})") == 3);
  // A RangeIndex has no column; pandas describes it by an object, whose keys are no columns.
  CHECK(samples(R"({"index_columns": [{"kind": "range", "name": null, "start": 0, "stop": 2, "step": 1}]})") == 5);
  // Text that is cut short or damaged names nothing, and reading it ends.
  for (const char *json : { "", "{", R"({"index_columns")", R"({"index_columns": ["stop)", R"({"index_columns": ["\)", R"({"index_columns": ["\u1)",
                            R"({"index_columns": ["stop\ud83d"]})" }) // half of a character above U+FFFF
    CHECK(samples(json) == 5);
}

// The streamed nearest-medoid assignment runs in parallel over each chunk (more
// than 64 rows). The in-RAM route must give the same clustering bit for bit.
TEST_CASE("Parquet: streamed FastCLARA equals the in-RAM run",
          "[io][parquet][streaming]")
{
  std::vector<std::vector<double>> series;
  std::vector<std::string> names;
  for (int i = 0; i < 150; ++i) {
    const double base = 10.0 * (i % 3) + 0.01 * i;
    series.push_back({ base, base + 1.0, base + 0.5, base + 2.0 });
    names.push_back("s" + std::to_string(i));
  }

  dtwc::algorithms::CLARAOptions options;
  options.n_clusters = 3;
  options.sample_size = 30;
  options.n_samples = 2;
  options.random_seed = 7;

  dtwc::Problem in_ram{"clara_in_ram"};
  in_ram.set_data(dtwc::Data(std::vector<std::vector<double>>(series),
                             std::vector<std::string>(names)));
  const auto expected = dtwc::algorithms::fast_clara(in_ram, options);

  auto schema = arrow::schema({ arrow::field("data", arrow::list(arrow::float64())) });
  auto tmp = tmpdir() / "clara_streaming.parquet";
  write_parquet(tmp, arrow::Table::Make(schema, { make_list_f64(series) }));
  dtwc::Problem settings_only{"clara_streamed"};
  const auto streamed = streamed_from_parquet(settings_only, options, tmp, "data", 1u << 20);
  std::filesystem::remove(tmp);

  CHECK(streamed.medoid_indices == expected.medoid_indices);
  CHECK(streamed.labels == expected.labels);
  CHECK(streamed.total_cost == expected.total_cost);
  CHECK(streamed.labels.size() == series.size());

  // The same series as rows of four Float64 columns, streamed by row groups of 16.
  std::vector<std::shared_ptr<arrow::Field>> fields;
  std::vector<std::shared_ptr<arrow::Array>> columns;
  for (std::size_t j = 0; j < 4; ++j) {
    arrow::DoubleBuilder column;
    for (const auto &values : series) REQUIRE(column.Append(values[j]).ok());
    fields.push_back(arrow::field("t" + std::to_string(j), arrow::float64()));
    columns.push_back(unwrap(column.Finish()));
  }
  write_parquet(tmp, arrow::Table::Make(arrow::schema(fields), columns), 16);
  dtwc::Problem rows_settings{"clara_rows_streamed"};
  const auto rows_streamed = streamed_from_parquet(rows_settings, options, tmp, "", 1u << 20);
  std::filesystem::remove(tmp);
  CHECK(rows_streamed.medoid_indices == expected.medoid_indices);
  CHECK(rows_streamed.labels == expected.labels);
  CHECK(rows_streamed.total_cost == expected.total_cost);
}

// Only the stream's assignment pass reads the rows outside the samples. Each
// batch it decodes goes through the in-RAM run's checks, so the stream refuses
// what the in-RAM run refuses, with the same message naming the row: NaN,
// +inf, -inf, an empty list cell, a row longer than the band allows. (Without
// the checks it published a cost of 1.8e308 for all but NaN, which it reported
// as a point's non-finite distance to a medoid.)
TEST_CASE("Parquet: streamed FastCLARA refuses the rows the in-RAM run refuses",
          "[io][parquet][streaming]")
{
  std::vector<std::vector<double>> walks(64); // 4 row groups of 16
  std::uint64_t state = 7;
  for (auto &walk : walks) {
    double x = 0.0;
    for (int t = 0; t < 8; ++t) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      x += static_cast<double>(state >> 33) / 2147483648.0 - 1.0;
      walk.push_back(x);
    }
  }
  dtwc::algorithms::CLARAOptions options;
  options.n_clusters = 2;
  options.sample_size = 8;
  options.n_samples = 1;
  options.random_seed = 3;
  std::mt19937_64 rng(options.random_seed);
  const auto sample = dtwc::core::portable_sample_indices<dtwc::index_t>(64, 8, rng);
  REQUIRE(std::find(sample.begin(), sample.end(), 50) == sample.end()); // row 50 is outside the sample

  constexpr double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  struct Poison
  {
    std::vector<double> row;
    int band;
    const char *says;
  };
  auto with = [&](std::size_t at, double value) {
    auto row = walks[50];
    row[at] = value;
    return row;
  };
  const std::vector<Poison> poisons{
    { with(2, nan), -1, "series 'series_50' (index 50)[2] is NaN" },
    { with(2, inf), -1, "series 'series_50' (index 50)[2] is +inf" },
    { with(5, -inf), -1, "series 'series_50' (index 50)[5] is -inf" },
    { {}, -1, "series 50 ('series_50') is empty" },
    { std::vector<double>(30, 0.5), 2, "and series 'series_50' (index 50, length 30), so no warping path fits" },
  };
  const auto path = tmpdir() / "clara_poisoned.parquet";
  for (const auto &poison : poisons) {
    auto rows = walks;
    rows[50] = poison.row;
    write_parquet(path, arrow::Table::Make(arrow::schema({ arrow::field("series", arrow::list(arrow::float64())) }),
                                           { make_list_f64(rows) }),
                  16);
    INFO(poison.says);
    dtwc::Problem in_ram{ "in_ram" };
    in_ram.set_band(poison.band);
    CHECK_THROWS_MATCHES(
      [&] {
        in_ram.set_data(dtwc::io::read_arrow(path, "series"));
        return dtwc::algorithms::fast_clara(in_ram, options);
      }(),
      dtwc::InvalidInput, Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring(poison.says)));

    dtwc::Problem streamed{ "streamed" };
    streamed.set_band(poison.band);
    // Beside one decode, two batches of a row group fit: the next decodes while one is assigned.
    const std::size_t limit = dtwc::io::ParquetChunkReader(path, "series").decode_bytes() + 8192;
    CHECK_THROWS_MATCHES(streamed_from_parquet(streamed, options, path, "series", limit), dtwc::InvalidInput,
                         Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring(poison.says)));
  }
  std::filesystem::remove(path);
}

// The stream checks the sampled rows before its PAM, then each row group as it decodes, each in row order (RowCheck):
// it names the first row it refuses in that order. The in-RAM run of the same file names the lowest, ±inf before an
// entirely-NaN row under Interpolate (Problem's check). Two refused rows in one row group, refused rows in two, a
// sampled row above an unsampled lower one, an entirely-NaN row before an infinite one; each route's full text:
// require_finite's at the row it names, or the entirely-NaN one.
TEST_CASE("Parquet: the stream refuses the first row it reads, the in-RAM run the lowest",
          "[io][parquet][streaming]")
{
  using dtwc::core::MissingStrategy;
  constexpr double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  std::vector<std::vector<double>> walks(64, std::vector<double>(8)); // 4 row groups of 16
  for (std::size_t i = 0; i < walks.size(); ++i)
    for (std::size_t t = 0; t < 8; ++t) walks[i][t] = 0.25 * static_cast<double>((5 * i + 3 * t) % 13);
  dtwc::algorithms::CLARAOptions options;
  options.n_clusters = 2;
  options.sample_size = 8;
  options.n_samples = 1;
  options.random_seed = 3;
  std::mt19937_64 rng(options.random_seed);
  const auto sample = dtwc::core::portable_sample_indices<dtwc::index_t>(64, 8, rng);
  const auto sampled = [&](std::size_t row) {
    return std::find(sample.begin(), sample.end(), static_cast<dtwc::index_t>(row)) != sample.end();
  };
  const auto unsampled = [&](std::size_t from, std::size_t skip = 0) { // the skip-th unsampled row from `from`
    for (;; ++from)
      if (!sampled(from) && skip-- == 0) return from;
  };
  const auto r = static_cast<std::size_t>(sample.back()); // sampled, above an unsampled row
  std::size_t u = r;
  while (u > 0 && sampled(--u)) {}
  const std::size_t a = unsampled(32), b = unsampled(32, 1), c = unsampled(16), d = unsampled(48), e = unsampled(18),
                    f = unsampled(52);
  REQUIRE((!sampled(u) && u < r && a < b && b < 48 && c < 32 && d >= 48 && e < 32 && f < 64));

  constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
  struct Case
  {
    const char *what;
    MissingStrategy missing;
    std::vector<std::pair<std::size_t, double>> poisons; // a row's position 1 gets the value
    std::size_t entirely_nan;                            // a row NaN in every position, or none
    std::size_t stream_row, in_ram_row;
  };
  const std::vector<Case> cases{
    { "two rows of one row group", MissingStrategy::Error, { { b, inf }, { a, nan } }, none, a, a },
    { "two row groups", MissingStrategy::Error, { { d, -inf }, { c, inf } }, none, c, c },
    { "a sampled row above an unsampled lower one", MissingStrategy::Error, { { r, -inf }, { u, nan } }, none, r, u },
    { "an entirely-NaN row before an infinite one", MissingStrategy::Interpolate, { { f, inf } }, e, e, f },
  };
  const auto text = [](const std::vector<double> &values, std::size_t row, const char *where, MissingStrategy missing,
                       bool entirely_nan) {
    const std::string name = "series 'series_" + std::to_string(row) + "' (index " + std::to_string(row) + ")";
    if (entirely_nan)
      return std::string(where) + ": " + name
             + " has no observed value (every value is NaN; for arow, every time step holds one), so it has no distance to any other; drop the series.";
    try {
      dtwc::detail::require_finite(std::span<const double>(values), name, where, missing != MissingStrategy::Error);
    } catch (const dtwc::InvalidInput &refused) {
      return std::string(refused.what());
    }
    FAIL("require_finite takes row " << row);
    return std::string();
  };
  const auto path = tmpdir() / "clara_first_refused.parquet";
  for (const Case &c : cases) {
    INFO(c.what);
    auto rows = walks;
    for (const auto &[row, value] : c.poisons) rows[row][1] = value;
    if (c.entirely_nan != none) std::fill(rows[c.entirely_nan].begin(), rows[c.entirely_nan].end(), nan);
    write_parquet(path, arrow::Table::Make(arrow::schema({ arrow::field("series", arrow::list(arrow::float64())) }),
                                           { make_list_f64(rows) }),
                  16);

    dtwc::Problem in_ram{ "in_ram" };
    in_ram.set_missing_strategy(c.missing);
    in_ram.set_data(dtwc::io::read_arrow(path, "series"));
    CHECK_THROWS_MATCHES(dtwc::algorithms::fast_clara(in_ram, options), dtwc::InvalidInput,
                         Catch::Matchers::Message(text(rows[c.in_ram_row], c.in_ram_row, "Problem::dtw_function",
                                                       c.missing, c.in_ram_row == c.entirely_nan)));

    dtwc::Problem streamed{ "streamed" };
    streamed.set_missing_strategy(c.missing);
    const std::size_t limit = dtwc::io::ParquetChunkReader(path, "series").decode_bytes() + 8192; // a row group a batch
    CHECK_THROWS_MATCHES(streamed_from_parquet(streamed, options, path, "series", limit), dtwc::InvalidInput,
                         Catch::Matchers::Message(
                           text(rows[c.stream_row], c.stream_row, "fast_clara", c.missing, c.stream_row == c.entirely_nan)));
  }
  std::filesystem::remove(path);
}

// The stream decoded a batch of row groups in one read, and Arrow's buffers grew to a power of two above the
// batch's values, about 2.5 times them, which the batch's price did not hold: under --ram-limit 1G a stream peaked
// at 1.48 GB of private bytes (2026-10-09). It decodes a record batch at a time, whatever its batches' size: Arrow's
// buffers stay within decode_bytes(), the decode the stream prices beside its batches.
TEST_CASE("Parquet: a stream's decoding stays within the reader's decode price", "[io][parquet][streaming][ram]")
{
  std::vector<std::vector<double>> series(32768, std::vector<double>(64)); // 8 row groups of 2 MiB of values
  std::uint64_t state = 11;
  for (auto &walk : series) {
    double x = 0.0;
    for (auto &value : walk) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      x += static_cast<double>(state >> 33) / 2147483648.0 - 1.0;
      value = x;
    }
  }
  // Built and written through a pool of its own, so the default pool's high-water mark is the reads' (the system pool
  // would not do: it is the default one where Arrow is built with neither jemalloc nor mimalloc).
  const auto writing = arrow::MemoryPool::CreateDefault();
  const auto path = tmpdir() / "clara_stream_decode.parquet";
  write_parquet(path, arrow::Table::Make(arrow::schema({ arrow::field("series", arrow::list(arrow::float64())) }),
                                         { make_list_f64(series, writing.get()) }),
                4096, writing.get());
  const auto decode = static_cast<int64_t>(dtwc::io::ParquetChunkReader(path, "series").decode_bytes());
  auto *pool = arrow::default_memory_pool();
  REQUIRE(pool->max_memory() < decode / 2); // no earlier read in this process reached what this one may

  dtwc::algorithms::CLARAOptions options;
  options.n_clusters = 3;
  options.n_samples = 2;
  options.random_seed = 5;
  dtwc::Problem in_ram{ "in_ram" };
  dtwc::Problem streamed{ "streamed" };
  // A limit that fits a batch of all 8 groups: 16 MiB of values decoding at once.
  const auto result = streamed_from_parquet(streamed, options, path, "series", std::size_t{ 64 } << 20);
  CHECK(pool->max_memory() <= decode);

  in_ram.set_data(dtwc::io::read_arrow(path, "series"));
  const auto expected = dtwc::algorithms::fast_clara(in_ram, options);
  CHECK(result.labels == expected.labels);
  CHECK(result.medoid_indices == expected.medoid_indices);
  CHECK(result.total_cost == expected.total_cost);
  std::filesystem::remove(path);
}

// CLARA with more clusters than series is refused with the text every input gives, before CLARA's plan (whose own
// text it gave, where a CSV gave require_clusterable's).
TEST_CASE("Parquet: CLARA with more clusters than series is refused as for every input", "[io][parquet]")
{
  const auto input = tmpdir() / "k_over_n.parquet";
  write_parquet(input, arrow::Table::Make(arrow::schema({ arrow::field("series", arrow::list(arrow::float64())) }),
                                          { make_list_f64({ { 1.0, 2.0 }, { 3.0 }, { 4.0, 5.0 } }) }),
                2);
  dtwc::Config config;
  config.input = dtwc::path_to_utf8(input);
  config.column = "series";
  config.method = dtwc::Method::CLARA;
  config.k = 5;
  config.output.clear();
  CHECK_THROWS_MATCHES(dtwc::run(config), dtwc::InvalidInput,
                       Catch::Matchers::Message("cluster: k must not exceed the number of series."));
  std::filesystem::remove(input);
}

// A RAM-limited run holds no series, so Result::save has no names or distance
// matrix to read. It writes what dtwc_cl writes for it: the
// labels and medoids under the reader's series_<i> names, then the run report; no
// matrix or silhouettes, which it has none of.
TEST_CASE("Parquet: a streamed Result::save writes series_<i> names and the report, no matrix",
          "[io][parquet][streaming]")
{
  std::vector<std::vector<double>> series;
  for (int i = 0; i < 8; ++i) series.push_back(std::vector<double>(64, 10.0 * (i / 4) + 0.1 * i));
  const auto input = tmpdir() / "streamed_save.parquet";
  write_parquet(input, arrow::Table::Make(arrow::schema({ arrow::field("series", arrow::list(arrow::float64())) }),
                                          { make_list_f64(series) }),
                2);

  dtwc::Config config;
  config.input = dtwc::path_to_utf8(input);
  config.column = "series";
  config.method = dtwc::Method::CLARA;
  config.k = 2;
  config.sample_size = 4;
  config.n_samples = 2;
  // A byte below the file's resident estimate, which the stream's pass fits under: FastCLARA streams it. That is the
  // data cap: the limit is it beside the reserve for the threads' working set, which -v's memory plan names.
  const std::size_t data_cap =
    dtwc::io::ParquetChunkReader(input, "series").estimated_materialization_peak_bytes(false) - 1;
  config.ram_limit = data_cap;
  config.output.clear();
  config.name = "streamed";
  config.verbose = true;
  std::ostringstream probe;
  auto *const previous = std::cout.rdbuf(probe.rdbuf());
  try {
    (void)dtwc::run(config); // refused or run, -v prints its plan first
  } catch (const dtwc::InvalidInput &) {
  } catch (...) {
    std::cout.rdbuf(previous);
    throw;
  }
  std::cout.rdbuf(previous);
  const std::string plan = probe.str();
  std::smatch reserve;
  INFO(plan);
  REQUIRE(std::regex_search(plan, reserve, std::regex("Memory plan: budget [0-9]+ bytes, reserve ([0-9]+) bytes")));
  config.ram_limit = std::stoull(reserve[1].str()) + data_cap;
  config.verbose = false;
  const auto result = dtwc::run(config);
  std::filesystem::remove(input);

  const auto out = tmpdir() / "streamed_save";
  REQUIRE_NOTHROW(result.save(out));

  const auto lines = [&](const char *file) {
    std::ifstream in(out / file);
    REQUIRE(in.good());
    std::vector<std::string> rows;
    for (std::string row; std::getline(in, row);) {
      if (!row.empty() && row.back() == '\r') row.pop_back();
      rows.push_back(row);
    }
    return rows;
  };
  const auto labels = lines("streamed_labels.csv");
  REQUIRE(labels.size() == series.size() + 1);
  CHECK(labels.front() == "name,cluster");
  for (std::size_t i = 0; i < series.size(); ++i)
    CHECK(labels[i + 1] == "series_" + std::to_string(i) + "," + std::to_string(result.labels()[i]));
  const auto medoids = lines("streamed_medoids.csv");
  REQUIRE(medoids.size() == 3);
  for (std::size_t c = 0; c < 2; ++c) {
    const auto index = std::to_string(result.medoids()[c]);
    CHECK(medoids[c + 1] == std::to_string(c) + "," + index + ",series_" + index);
  }
  CHECK_FALSE(std::filesystem::exists(out / "streamed_distance_matrix.csv"));
  CHECK_FALSE(std::filesystem::exists(out / "streamed_silhouettes.csv"));
  // The run report, save()'s last file, as the run rendered it.
  std::ifstream report(out / "streamed_report.txt", std::ios::binary);
  REQUIRE(report.good());
  std::string text{ std::istreambuf_iterator<char>(report), std::istreambuf_iterator<char>() };
  std::erase(text, '\r'); // the text-mode stream's line ends on Windows
  CHECK_FALSE(result.report().empty());
  CHECK(text == result.report());
}

#else

// An Arrow build without Parquet must not pass on the Arrow cases alone: this
// test is not MAY_SKIP, so the harness scores the skip as a failure.
TEST_CASE("Parquet readers are built with Arrow", "[io][parquet]")
{
  SKIP("DTWC_HAS_ARROW is defined without DTWC_HAS_PARQUET");
}

#endif // DTWC_HAS_PARQUET

#endif // DTWC_HAS_ARROW
