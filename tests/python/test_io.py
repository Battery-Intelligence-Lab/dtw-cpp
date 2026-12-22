"""
@file test_io.py
@brief Tests for dtwcpp.io — CSV, HDF5, Parquet and Arrow IPC I/O utilities.
@author Volkan Kumtepeli
@date 29 Mar 2026
"""

from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import dtwcpp
from dtwcpp.io import (
    load_dataset_csv,
    load_dataset_hdf5,
    load_dataset_parquet,
    save_dataset_csv,
    save_dataset_hdf5,
    save_dataset_parquet,
)

_has_h5py = importlib.util.find_spec("h5py") is not None
_has_pyarrow = importlib.util.find_spec("pyarrow") is not None

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_data() -> np.ndarray:
    """3 series of length 5."""
    rng = np.random.default_rng(42)
    return rng.standard_normal((3, 5))


@pytest.fixture
def sample_names() -> list[str]:
    return ["series_a", "series_b", "series_c"]


@pytest.fixture
def sample_distmat() -> np.ndarray:
    """Symmetric 3x3 distance matrix."""
    d = np.array([
        [0.0, 1.5, 2.3],
        [1.5, 0.0, 0.8],
        [2.3, 0.8, 0.0],
    ])
    return d


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


class TestCSV:
    def test_roundtrip_with_header(self, tmp_path, sample_data, sample_names):
        p = tmp_path / "data.csv"
        save_dataset_csv(sample_data, p, names=sample_names)
        loaded, names = load_dataset_csv(p)
        np.testing.assert_allclose(loaded, sample_data, atol=1e-10)
        assert names == sample_names

    def test_roundtrip_no_header(self, tmp_path, sample_data):
        p = tmp_path / "data.csv"
        save_dataset_csv(sample_data, p)
        loaded, names = load_dataset_csv(p)
        np.testing.assert_allclose(loaded, sample_data, atol=1e-10)
        assert names == []  # no header

    def test_pathlib_and_str(self, tmp_path, sample_data):
        """Both str and Path arguments should work."""
        p = tmp_path / "test.csv"
        save_dataset_csv(sample_data, str(p))
        loaded, _ = load_dataset_csv(str(p))
        np.testing.assert_allclose(loaded, sample_data, atol=1e-10)

    def test_byte_order_mark_is_not_a_header(self, tmp_path):
        """A UTF-8 BOM (Excel's "CSV UTF-8") must not make a numeric first row
        look like a header."""
        p = tmp_path / "bom.csv"
        p.write_bytes(b"\xef\xbb\xbf1,2,3\n4,5,6\n")
        loaded, names = load_dataset_csv(p)
        np.testing.assert_array_equal(loaded, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        assert names == []

        p.write_bytes(b"\xef\xbb\xbfa,b,c\n1,2,3\n")
        loaded, names = load_dataset_csv(p)
        np.testing.assert_array_equal(loaded, [[1.0, 2.0, 3.0]])
        assert names == ["a", "b", "c"]


# ---------------------------------------------------------------------------
# The reader corpus: dtwcpp.load hands a text file to the C++ reader dtwc_cl
# uses, with its options, and returns what it reads or raises
# ---------------------------------------------------------------------------

_CORPUS = Path(__file__).resolve().parents[1] / "data" / "reader"


@pytest.mark.parametrize(
    ("name", "skip_rows", "skip_cols", "expected"),
    [
        # The series the C++ reader reads (tests/unit/unit_test_fileOperations.cpp)...
        ("bom.csv", 0, 0, [[1, 2, 3], [4, 5, 6]]),
        ("trailing_blank.csv", 0, 0, [[1, 2, 3], [4, 5, 6]]),
        ("trailing_blank_crlf.csv", 0, 0, [[1, 2, 3], [4, 5, 6]]),  # its CRLF twin
        ("spaces.csv", 0, 0, [[1, 2, 3]]),
        ("sci.csv", 0, 0, [[1e-3, 200, 0.5, 5, -0.0, 7]]),
        ("denorm.csv", 0, 0, [[5e-324, 1]]),
        ("folder_two_column", 0, 1, [[0.5, 0.6, 0.9]]),
        # ...and the files it refuses, with the error type it raises.
        ("folder_two_column", 0, 0, dtwcpp.IOError),
        ("folder_decimal_comma", 0, 0, dtwcpp.IOError),
        ("folder_blank_line", 0, 0, dtwcpp.IOError),
        ("folder_leading_missing", 1, 1, dtwcpp.IOError),
        ("interior_blank.csv", 0, 0, dtwcpp.IOError),
        ("ws_line.csv", 0, 0, dtwcpp.IOError),
        ("plusminus.csv", 0, 0, dtwcpp.IOError),
        ("hexfloat.csv", 0, 0, dtwcpp.IOError),
        ("nbsp_latin1.csv", 0, 0, dtwcpp.IOError),
        ("overflow.csv", 0, 0, dtwcpp.IOError),
        ("underflow.csv", 0, 0, dtwcpp.IOError),
        ("ctrl_z.csv", 0, 0, dtwcpp.IOError),
    ],
)
def test_reader_corpus_reads_as_dtwc_cl(name, skip_rows, skip_cols, expected):
    dataset = dtwcpp.load(_CORPUS / name, skip_rows=skip_rows, skip_cols=skip_cols)
    if isinstance(expected, type):
        with pytest.raises(expected) as caught:
            dataset.as_data()
        assert type(caught.value) is expected
    else:  # bit for bit: -0.0 and the smallest subnormal included
        assert [[v.hex() for v in row] for row in dataset.as_series()] == \
            [[float(v).hex() for v in row] for row in expected]


@pytest.mark.parametrize(
    ("name", "skip_cols", "skip_rows", "series", "names"),
    [
        ("parquet_rows.parquet", 0, 0, [[0, 0.5, 0.25], [1, 1.5, 1.25], [10, 10.5, 10.25]], ["a", "b", "c"]),
        ("parquet_rows.parquet", 1, 1, [[1, 1.5, 1.25], [10, 10.5, 10.25]], ["series_0", "series_1"]),
        ("parquet_list.parquet", 0, 0, [[0, 0.5], [2.5, 1, 0.25], [9, 9.5]], ["x", "series_1", "z"]),
        ("parquet_one_column.parquet", 0, 0, [[3, 1, 4, 1.5]], ["parquet_one_column"]),
        ("parquet_index.parquet", 0, 0, [[0, 0.5], [1, 1.5]], ["series_0", "series_1"]),
    ],
)
def test_parquet_layouts_read_as_cpp_and_matlab_read_them(tmp_path, name, skip_cols, skip_rows, series, names):
    """One file per layout of the Parquet column rule (make_parquet_fixtures.py beside them): the
    series and names tests/unit/test_io_readers.cpp (C++) and test_tier1_route_parity.m (MATLAB)
    expect. Rows of Float32/Float64 columns are named by the string id, which --skip-cols drops;
    a list column's rows by its string column, a null as series_<i>; one float column is one
    series, named by its file; pandas' unnamed index is no sample. load_dataset_parquet and
    dtwc-convert, which skip nothing, read each file the same."""
    pytest.importorskip("pyarrow")
    from dtwcpp import convert
    data = dtwcpp.load(_CORPUS / name, skip_cols=skip_cols, skip_rows=skip_rows).as_data()
    assert data.p_vec == series
    assert data.p_names == names
    if skip_cols or skip_rows:
        return
    got, got_names = load_dataset_parquet(_CORPUS / name)
    assert [list(row) for row in got] == series and got_names == names
    assert convert.main([str(_CORPUS / name), "-o", str(tmp_path / "x.arrow")]) == 0
    written = dtwcpp.load(tmp_path / "x.arrow").as_data()
    assert written.p_vec == series and written.p_names == names


def test_parquet_read_refused_memory_is_memory_error_naming_the_file(monkeypatch):
    """Memory pyarrow is refused while it reads a Parquet file (pyarrow.ArrowMemoryError) is MemoryError naming the
    file, as memory the C++ readers are refused is; a file that cannot be read stays dtwcpp.IOError."""
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    def refused(*args, **kwargs):
        raise pa.ArrowMemoryError("malloc of size 1048576 failed")

    monkeypatch.setattr(pq, "read_table", refused)
    with pytest.raises(MemoryError, match=r"^load: failed to read '.*parquet_rows\.parquet': malloc of size") as caught:
        dtwcpp.load(_CORPUS / "parquet_rows.parquet").as_data()
    assert type(caught.value) is MemoryError


_IPC_THREE = [[0, 0.5, 0.25], [1.5, 2], [3]]


@pytest.mark.parametrize(
    ("name", "series", "names", "ndim"),
    [
        ("ipc_list.arrow", _IPC_THREE, ["a", "series_1", "c"], 1),
        ("ipc_large_list.arrow", _IPC_THREE, ["a", "series_1", "c"], 1),
        ("ipc_float32.arrow", _IPC_THREE, ["x", "y", "z"], 1),
        ("ipc_no_name.arrow", _IPC_THREE, ["series_0", "series_1", "series_2"], 1),
        ("ipc_ndim2.arrow", [[0, 1, 2, 3], [4, 5]], ["series_0", "series_1"], 2),
        ("ipc_batches.arrow", [[0, 1], [2], [3], [4, 5], [6], [7, 8, 9]],
         ["a", "b", "series_2", "d", "series_4", "f"], 1),
        ("ipc_stream.arrow", _IPC_THREE, ["a", "series_1", "c"], 1),
    ],
)
def test_arrow_ipc_fixtures_read_as_cpp_and_matlab_read_them(name, series, names, ndim):
    """Each Arrow IPC fixture (make_ipc_fixtures.py beside them), read in place by the bound C++ reader without
    pyarrow: the series and names tests/unit/io/test_arrow_ipc.cpp (C++) and test_tier1_route_parity.m (MATLAB)
    expect, in either precision. A file read in its own precision is a view of it."""
    dataset = dtwcpp.load(_CORPUS / name)
    data = dataset.as_data()
    assert data.is_view() == (name != "ipc_float32.arrow")
    assert data.p_vec == series
    assert data.p_names == names == dataset.series_names()
    assert data.ndim == ndim
    narrow = dtwcpp.load(_CORPUS / name, dtype="float32").as_data()
    assert narrow.is_f32() and narrow.is_view() == (name == "ipc_float32.arrow")
    assert [narrow.series(i) for i in range(narrow.size)] == series


@pytest.mark.parametrize(
    ("name", "error", "says"),
    [
        ("feather_v1.feather", "IOError", "a Feather version 1 file (magic FEA1), which is not Arrow IPC"),
        ("ipc_scalar_data.arrow", "IOError",
         "the 'data' column must be a List or LargeList of Float32/Float64, got double."),
        ("ipc_int64_names.arrow", "IOError", "the 'name' column must be Utf8 or LargeUtf8, got int64."),
        ("ipc_ndim_2x.arrow", "IOError", "schema metadata 'ndim' must be a positive integer, got '2x'."),
        ("ipc_dictionary.arrow", "IOError", "Schema message field with DictionaryEncoding not supported"),
        ("ipc_null_series.arrow", "InvalidInput", "null series at row 1 (drop or fill nulls"),
        ("ipc_null_value.arrow", "InvalidInput", "null value inside series at row 1 (drop or fill nulls"),
    ],
)
def test_arrow_ipc_fixture_errors_as_cpp_and_matlab_raise_them(name, error, says):
    """The C++ reader's type and text for each bad fixture; an IOError names the file."""
    named = "load: failed to read .*" if error == "IOError" else ""
    with pytest.raises(getattr(dtwcpp, error), match=named + re.escape(says)):
        dtwcpp.load(_CORPUS / name).as_data()


def test_compressed_arrow_ipc_files_read_as_their_twins_with_pyarrow_imported_first():
    """LZ4 and ZSTD files, one batch and three, decoded by the module's own codecs in a process that imports pyarrow,
    which carries its copies of lz4 and zstd, before dtwcpp: the uncompressed twin's series and names, bit for bit, as
    tests/unit/io/test_arrow_ipc.cpp (C++) and test_tier1_route_parity.m (MATLAB) read them."""
    pytest.importorskip("pyarrow")
    twins = {"ipc_lz4.arrow": "ipc_no_name.arrow", "ipc_zstd.arrow": "ipc_no_name.arrow",
             "ipc_lz4_batches.arrow": "ipc_batches.arrow", "ipc_zstd_batches.arrow": "ipc_batches.arrow"}
    code = ("import json, sys\nimport pyarrow\nimport dtwcpp\n"
            "print(json.dumps([[d.p_vec, d.p_names] for d in (dtwcpp.load(f).as_data() for f in sys.argv[1:])]))\n")
    run = subprocess.run([sys.executable, "-c", code, *(str(_CORPUS / name) for name in twins)],
                         capture_output=True, text=True, check=True)
    for read, twin in zip(json.loads(run.stdout), twins.values()):
        plain = dtwcpp.load(_CORPUS / twin).as_data()
        assert read == [plain.p_vec, plain.p_names]


def test_an_arrow_ipc_view_refuses_a_write_and_clusters_as_its_series_in_memory():
    """A view's p_vec and p_names are the file's, read only; clustered, the view gives what the same series in
    memory give."""
    data = dtwcpp.load(_CORPUS / "ipc_batches.arrow").as_data()
    for field, value in (("p_vec", [[1.0]]), ("p_names", ["x"])):
        with pytest.raises(dtwcpp.InvalidInput, match=f"Data.{field}: .* cannot be written"):
            setattr(data, field, value)
    f32 = dtwcpp.Data.from_float32([[1.0, 2.0]], ["s0"])
    with pytest.raises(dtwcpp.InvalidInput, match="Data.p_vec: .* float32"):
        f32.p_vec = [[9.0, 10.0]]
    mapped = dtwcpp.cluster(_CORPUS / "ipc_batches.arrow", 2, method="pam")
    in_memory = dtwcpp.cluster([np.asarray(s) for s in data.p_vec], 2, method="pam")
    assert list(mapped.labels) == list(in_memory.labels)
    assert list(mapped.medoids) == list(in_memory.medoids)
    assert mapped.cost == in_memory.cost


@pytest.mark.parametrize("kind", ["Table", "RecordBatchReader", "ChunkedArray"])
def test_a_pyarrow_stream_reads_as_its_source_across_its_batches(kind):
    """What a user hands dtwcpp.load: a pyarrow Table, RecordBatchReader or ChunkedArray, each an Arrow C stream
    only, of two batches (three series, then one) of ragged lengths. The series, their lengths and their names
    are the source's; a bare list column has no names, so its series are series_<i>, numbered across the batches."""
    pa = pytest.importorskip("pyarrow")
    series = [[0.0, 0.5, 1.0], [2.5, 1.0], [9.0], [4.0, 4.0, 4.0, 4.0]]
    names = ["a", "b", "c", "d"]
    column = pa.list_(pa.float64())
    table = pa.concat_tables([pa.table({"name": names[:3], "data": pa.array(series[:3], column)}),
                              pa.table({"name": names[3:], "data": pa.array(series[3:], column)})])
    if kind == "Table":
        source = table
    elif kind == "RecordBatchReader":
        source = pa.RecordBatchReader.from_batches(table.schema, table.to_batches())
    else:
        source = pa.chunked_array([pa.array(series[:3], column), pa.array(series[3:], column)])
        names = [f"series_{i}" for i in range(len(series))]
    data = dtwcpp.load(source).as_data()
    assert data.p_vec == series
    assert data.p_names == names
    assert [data.series_length(i) for i in range(data.size)] == [3, 2, 1, 4]


# ---------------------------------------------------------------------------
# HDF5 (skip if h5py is not installed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_h5py, reason="h5py not installed")
class TestHDF5:
    def test_roundtrip_basic(self, tmp_path, sample_data, sample_names):
        p = tmp_path / "data.h5"
        save_dataset_hdf5(sample_data, p, names=sample_names)
        result = load_dataset_hdf5(p)
        np.testing.assert_allclose(result["series"], sample_data)
        assert result["names"] == sample_names
        assert result["distmat"] is None
        assert result["metadata"] == {}

    def test_roundtrip_with_metadata(self, tmp_path, sample_data):
        p = tmp_path / "data.h5"
        meta = {"band": 5, "variant": "dtw", "normalized": True}
        save_dataset_hdf5(sample_data, p, metadata=meta)
        result = load_dataset_hdf5(p)
        assert result["names"] is None
        assert result["metadata"]["band"] == 5
        assert result["metadata"]["variant"] == "dtw"
        assert result["metadata"]["normalized"] == True  # noqa: E712 — h5py returns np.bool_

    def test_full_roundtrip(self, tmp_path, sample_data, sample_names, sample_distmat):
        """All fields populated."""
        p = tmp_path / "full.h5"
        meta = {"k": 3, "method": "fastpam"}
        save_dataset_hdf5(
            sample_data, p,
            names=sample_names,
            distance_matrix=sample_distmat,
            metadata=meta,
        )
        result = load_dataset_hdf5(p)
        np.testing.assert_allclose(result["series"], sample_data)
        assert result["names"] == sample_names
        np.testing.assert_allclose(result["distmat"], sample_distmat)
        assert result["metadata"]["k"] == 3
        assert result["metadata"]["method"] == "fastpam"

    @pytest.mark.skipif(not _has_pyarrow, reason="pyarrow not installed")
    def test_convert_writes_float32_and_int64_series_as_their_values(self, tmp_path):
        """dtwc-convert reads an HDF5 'series' of another dtype, 2-D or ragged (h5py.vlen_dtype), as float64:
        the Arrow IPC file holds its values. A 3-D one, whose rows are not series, is refused."""
        import h5py
        from dtwcpp import convert
        rows, ragged = [[-11, 23, 36], [4, 5, 6]], np.array([np.array([-11, 23, 36]), np.array([4, 5])], dtype=object)
        for i, (values, dtype) in enumerate([(rows, np.float32), (rows, np.int64),
                                             (ragged, h5py.vlen_dtype(np.float64)), (ragged, h5py.vlen_dtype(np.int64))]):
            src, out = tmp_path / f"{i}.h5", tmp_path / f"{i}.arrow"
            with h5py.File(src, "w") as f:
                f.create_dataset("series", data=values, dtype=dtype)
            assert convert.main([str(src), "-o", str(out)]) == 0
            assert dtwcpp.load(out).as_data().p_vec == [[float(v) for v in row] for row in values]
        cube = tmp_path / "cube.h5"
        with h5py.File(cube, "w") as f:
            f.create_dataset("series", data=np.zeros((2, 3, 2)))
        with pytest.raises(ValueError, match=r"Expected 1D series, got shape \(3, 2\)"):
            convert.main([str(cube), "-o", str(tmp_path / "cube.arrow"), "--ndim", "2"])


# ---------------------------------------------------------------------------
# Parquet (skip if pyarrow is not installed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_pyarrow, reason="pyarrow not installed")
class TestParquet:
    def test_roundtrip_with_names(self, tmp_path, sample_data, sample_names):
        p = tmp_path / "data.parquet"
        save_dataset_parquet(sample_data, p, names=sample_names)
        loaded, names = load_dataset_parquet(p)
        np.testing.assert_allclose(loaded, sample_data, atol=1e-10)
        assert names == sample_names
        read = dtwcpp.load(p).as_data()  # the name column is names, not a time step
        assert list(read.p_names) == sample_names and read.series_length(0) == sample_data.shape[1]
        out = tmp_path / "data.arrow"
        from dtwcpp import convert
        assert convert.main([str(p), "-o", str(out)]) == 0
        assert list(dtwcpp.load(out).as_data().p_names) == sample_names

    def test_roundtrip_auto_names(self, tmp_path, sample_data):
        p = tmp_path / "data.parquet"
        save_dataset_parquet(sample_data, p)
        loaded, names = load_dataset_parquet(p)
        np.testing.assert_allclose(loaded, sample_data, atol=1e-10)
        assert names == [f"series_{i}" for i in range(len(sample_data))]

    def test_series_of_one_value_stay_separate_series(self, tmp_path):
        p = tmp_path / "one.parquet"
        save_dataset_parquet(np.array([[1.0], [2.0], [3.0]]), p, names=["a", "b", "c"])
        assert dtwcpp.load(p).as_data().size == 3
        series, names = load_dataset_parquet(p)
        assert [list(x) for x in series] == [[1.0], [2.0], [3.0]] and names == ["a", "b", "c"]

    def test_single_series(self, tmp_path):
        data = np.array([[1.0, 2.0, 3.0]])
        p = tmp_path / "single.parquet"
        save_dataset_parquet(data, p)
        loaded, _ = load_dataset_parquet(p)
        np.testing.assert_allclose(loaded, data, atol=1e-10)

    def test_integer_columns_load_as_float64(self, tmp_path):
        import pyarrow as pa
        import pyarrow.parquet as pq
        p = tmp_path / "ints.parquet"
        pq.write_table(pa.table({"a": pa.array([1, 2], type=pa.int32()), "b": pa.array([3, 4], type=pa.int32())}), str(p))
        loaded, _ = load_dataset_parquet(p)
        assert loaded.dtype == np.float64


@pytest.mark.skipif(not _has_pyarrow, reason="pyarrow not installed")
class TestParquetListColumn:
    """Polars writes time-series as a single ``large_list<float>`` column with
    metadata columns alongside. ``load_dataset_parquet`` must detect and load
    that layout instead of crashing on ``np.column_stack`` of ragged rows."""

    @staticmethod
    def _write_list_column_parquet(path, series, ride_numbers=None,
                                    list_type="large_list"):
        import pyarrow as pa
        import pyarrow.parquet as pq
        if list_type == "large_list":
            arr = pa.array(series, type=pa.large_list(pa.float64()))
        else:
            arr = pa.array(series, type=pa.list_(pa.float64()))
        cols = {"sequence": arr}
        if ride_numbers is not None:
            cols["ride_number"] = pa.array(ride_numbers, type=pa.uint32())
        pq.write_table(pa.table(cols), str(path), compression="snappy")

    def test_large_list_autodetect(self, tmp_path):
        p = tmp_path / "rides.parquet"
        rides = [[1.0, 2.0, 3.0], [4.0, 5.0], [6.0, 7.0, 8.0, 9.0]]
        self._write_list_column_parquet(p, rides)
        data, names = load_dataset_parquet(p)
        assert isinstance(data, list)
        assert len(data) == 3
        np.testing.assert_array_equal(data[0], [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(data[2], [6.0, 7.0, 8.0, 9.0])
        assert names == ["series_0", "series_1", "series_2"]

    def test_a_null_series_is_refused(self, tmp_path):
        import pyarrow as pa
        import pyarrow.parquet as pq
        p = tmp_path / "null.parquet"
        pq.write_table(pa.table({"sequence": pa.array([[1.0, 2.0], None], type=pa.large_list(pa.float64()))}), str(p))
        with pytest.raises(ValueError, match="NULL series"):
            load_dataset_parquet(p)

    def test_explicit_column_and_name_column(self, tmp_path):
        p = tmp_path / "rides.parquet"
        rides = [[10.0, 20.0], [30.0, 40.0, 50.0]]
        self._write_list_column_parquet(p, rides, ride_numbers=[7, 42])
        data, names = load_dataset_parquet(
            p, column="sequence", name_column="ride_number")
        assert names == ["7", "42"]
        np.testing.assert_array_equal(data[1], [30.0, 40.0, 50.0])

    def test_plain_list_type_supported(self, tmp_path):
        p = tmp_path / "rides.parquet"
        rides = [[1.0, 2.0], [3.0, 4.0, 5.0]]
        self._write_list_column_parquet(p, rides, list_type="list")
        data, names = load_dataset_parquet(p)
        assert isinstance(data, list)
        assert len(data) == 2

    def test_missing_column_raises(self, tmp_path):
        p = tmp_path / "rides.parquet"
        self._write_list_column_parquet(p, [[1.0, 2.0]])
        with pytest.raises(ValueError, match="not found"):
            load_dataset_parquet(p, column="nope")

    def test_wrong_column_type_raises(self, tmp_path):
        p = tmp_path / "rides.parquet"
        self._write_list_column_parquet(p, [[1.0]], ride_numbers=[1])
        with pytest.raises(ValueError, match="list / large_list"):
            load_dataset_parquet(p, column="ride_number")

    def test_variable_length_preserved(self, tmp_path):
        p = tmp_path / "rides.parquet"
        rides = [list(range(n)) for n in (3, 7, 5, 11)]
        self._write_list_column_parquet(p, rides)
        data, _ = load_dataset_parquet(p)
        assert [len(s) for s in data] == [3, 7, 5, 11]

    def test_save_dataset_parquet_accepts_ragged_list_and_names(self, tmp_path):
        p = tmp_path / "ragged.parquet"
        ragged = [[1.0, 2.0, 3.0], [4.0, 5.0]]
        save_dataset_parquet(ragged, p, names=["a", "b"])
        loaded, names = load_dataset_parquet(p, name_column="name")
        assert isinstance(loaded, list)
        assert names == ["a", "b"]
        np.testing.assert_allclose(loaded[0], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(loaded[1], [4.0, 5.0])
        ds = dtwcpp.load(p)
        assert ds.series_names() == ["a", "b"]
        assert ds.as_series() == ragged


def test_save_dataset_csv_ragged_and_non_truncating(tmp_path):
    p = tmp_path / "ragged.csv"
    ragged = [[1.0, 2.0, 3.0], [4.0, 5.0]]
    save_dataset_csv(ragged, p)
    assert dtwcpp.load(p).as_series() == ragged
    loaded, _ = load_dataset_csv(p)
    assert [row.tolist() for row in loaded] == ragged

    sentinel = tmp_path / "keep.csv"
    sentinel.write_text("1,2\n3,4\n", encoding="utf-8")
    with pytest.raises((TypeError, ValueError)):
        save_dataset_csv([[[1.0]]], sentinel)
    assert sentinel.read_text(encoding="utf-8") == "1,2\n3,4\n"


@pytest.mark.skipif(not _has_pyarrow, reason="pyarrow not installed")
def test_convert_ragged_csv_with_skip_flags_and_cli_error_format(tmp_path, capsys):
    from dtwcpp import convert

    src = tmp_path / "header_id_ragged.csv"
    src.write_text("h0;h1;h2;h3\n10;1;2;3\n20;4;5\n", encoding="utf-8")
    out = tmp_path / "out.arrow"
    rc = convert.main([
        str(src), "-o", str(out),
        "--skip-rows", "1", "--skip-cols", "1", "--delimiter", ";",
    ])
    assert rc == 0
    assert dtwcpp.load(out).as_series() == [[1.0, 2.0, 3.0], [4.0, 5.0]]

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("a,b\n1,2\n", encoding="utf-8")
    err_rc = convert._cli_main([str(bad_csv), "-o", str(tmp_path / "err.arrow")])
    captured = capsys.readouterr()
    assert err_rc == 1
    assert captured.err.startswith("Error:")
    assert "Traceback" not in captured.err

    numeric = tmp_path / "numeric.parquet"
    save_dataset_parquet([[1.0, 2.0], [3.0, 4.0]], numeric)
    for flag in ("--columns", "--name-column"):  # a name the file lacks is an error, not a traceback or a silent default
        assert convert._cli_main([str(numeric), "-o", str(tmp_path / "typo.arrow"), flag, "typo"]) == 1
        assert capsys.readouterr().err.startswith("Error:")


@pytest.mark.parametrize("save,suffix", [
    (save_dataset_csv, "csv"), (save_dataset_hdf5, "h5"), (save_dataset_parquet, "parquet")])
def test_every_writer_takes_one_name_per_series(tmp_path, save, suffix):
    pytest.importorskip({"h5": "h5py", "parquet": "pyarrow", "csv": "csv"}[suffix])
    for bad in (["only"], ["a", "b", "c", "d"]):
        with pytest.raises(ValueError, match="one name per series"):
            save(np.zeros((3, 4)), tmp_path / f"x.{suffix}", names=bad)
    with pytest.raises(TypeError, match="not one string"):  # not the three names e, c and g
        save(np.zeros((3, 4)), tmp_path / f"x.{suffix}", names="ecg")


@pytest.mark.parametrize("names", [
    ["101", "102", "103"], ["a,b", "c", "d"], ['q"x', "c", "d"], ["\u00e9", "\u4e2d", "z"], ["", "", ""],
    ["nan", "inf", "1"], [1, 2, 3], ["s0", "s1", "s2"]])
def test_csv_names_of_any_kind_stay_a_header(tmp_path, names):
    data = np.arange(12.0).reshape(3, 4)
    p = tmp_path / "names.csv"
    save_dataset_csv(data, p, names=names)
    loaded, got = load_dataset_csv(p)
    np.testing.assert_array_equal(loaded, data)
    assert got == [str(name) for name in names]
    np.testing.assert_array_equal(dtwcpp.load(p, skip_rows=1).as_data().p_vec, data)
    with pytest.raises(dtwcpp.IOError):  # loud, not one series more
        dtwcpp.load(p).as_data()


def test_csv_first_line(tmp_path):
    p = tmp_path / "q.csv"
    for line in ("1,NA,3", "1,,3", ",0,1"):
        p.write_text(line + "\n4,5,6\n", encoding="utf-8")
        with pytest.raises(ValueError, match="quote its fields"):
            load_dataset_csv(p)
    p.write_text("0,1,2\n4,5,6\n", encoding="utf-8")  # unquoted numeric column names are data
    assert load_dataset_csv(p)[1] == []
    p.write_text("NA,NA,NA\n4,5,6\n", encoding="utf-8")
    assert load_dataset_csv(p)[1] == ["NA", "NA", "NA"]
    p.write_text("1_0,1_1,1_2\n4,5,6\n", encoding="utf-8")  # numbers to float(), not to the C++ reader
    assert load_dataset_csv(p)[1] == ["1_0", "1_1", "1_2"]
    with pytest.raises(ValueError, match="line break"):
        save_dataset_csv(np.zeros((1, 2)), p, names=["a\nb"])


def test_parquet_string_columns_are_not_samples(tmp_path):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    from dtwcpp import convert
    p, out = tmp_path / "s.parquet", tmp_path / "s.arrow"
    pq.write_table(pa.table({"t0": [1.0, 2.0], "t1": [3.0, 4.0],
                             "name": pa.array(["a", "b"]).dictionary_encode()}), p)  # a pandas categorical
    assert load_dataset_parquet(p)[1] == ["a", "b"]
    assert convert.main([str(p), "-o", str(out)]) == 0
    assert list(dtwcpp.load(out).as_data().p_names) == ["a", "b"]
    pq.write_table(pa.table({"name": ["a", "b"], "tag": ["x", "y"]}), p)
    with pytest.raises(ValueError, match="holds samples"):
        load_dataset_parquet(p)


def test_parquet_rows_are_named_and_read_as_load_does(tmp_path):
    pytest.importorskip("pyarrow")
    pd = pytest.importorskip("pandas")
    from dtwcpp import convert
    p, out = tmp_path / "ids.parquet", tmp_path / "ids.arrow"
    for index in (pd.Index([101, 102]), pd.Index([0.5, 1.5], name="Capacity [Ah]"), pd.Index([5, 6], name="T (\u00b0C)")):
        pd.DataFrame({"id": ["cellA", None], "t0": [1.0, 2.0], "t1": [3.0, 4.0]}, index=index).to_parquet(p)
        data, names = load_dataset_parquet(p)  # neither the id nor the index is a time step
        assert names == ["cellA", "series_1"] and data.tolist() == [[1.0, 3.0], [2.0, 4.0]]
        assert convert.main([str(p), "-o", str(out)]) == 0
        for read in (dtwcpp.load(out).as_data(), dtwcpp.load(p).as_data()):
            assert list(read.p_names) == names and read.p_vec == data.tolist()


def test_parquet_an_integer_id_is_no_time_step(tmp_path):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    from dtwcpp import convert
    p, out = tmp_path / "ids.parquet", tmp_path / "ids.arrow"
    pq.write_table(pa.table({"cell": [7, 8], "t0": [1.0, 2.0], "t1": [3.0, 4.0]}), p)
    for read in (load_dataset_parquet, lambda path: convert.main([str(path), "-o", str(out)])):
        with pytest.raises(ValueError, match="'cell' is int64 among floating-point columns"):
            read(p)
    pq.write_table(pa.table({"t0": [1.0, 2.0], "t1": [3.0, 4.0], "cycles": [[7, 8], [9]]}), p)
    with pytest.raises(ValueError, match="'cycles' is list<.*int64> among floating-point columns"):
        load_dataset_parquet(p)
    pq.write_table(pa.table({"cell": [7, 8], "t0": [1.0, 2.0], "t1": [3.0, 4.0]}), p)
    assert load_dataset_parquet(p, name_column="cell")[1] == ["7", "8"]
    assert convert.main([str(p), "-o", str(out), "--name-column", "cell"]) == 0
    pq.write_table(pa.table({"weight": [0.5, 0.75], "series": [[1, 2, 3], [4, 5]]}), p)
    assert [list(row) for row in load_dataset_parquet(p)[0]] == [[1, 2, 3], [4, 5]]
    table = pa.table({"t0": [1.0, 2.0], "t1": [3.0, 4.0]})
    pq.write_table(table.replace_schema_metadata({"pandas": "{cut short"}), p)
    assert dtwcpp.load(p).as_data().p_vec == load_dataset_parquet(p)[0].tolist() == [[1.0, 3.0], [2.0, 4.0]]
    pq.write_table(pa.table({"t0": [1, 2], "t1": [3, 4]}), p)  # integer samples are samples
    assert load_dataset_parquet(p)[0].tolist() == [[1.0, 3.0], [2.0, 4.0]]
    pq.write_table(pa.table({"cell": [7, 8], "series": [[1.0, 2.0], [3.0]]}), p)  # the list column holds the series
    assert convert.main([str(p), "-o", str(out)]) == 0
    assert dtwcpp.load(out).as_data().p_vec == [[1.0, 2.0], [3.0]]


def test_a_ragged_hdf5_dataset_loads_as_a_list(tmp_path):
    pytest.importorskip("h5py")
    p = tmp_path / "ragged.h5"
    save_dataset_hdf5([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0, 5.0]], p)
    series = load_dataset_hdf5(p)["series"]
    assert isinstance(series, list) and dtwcpp.cluster(series, k=1).n_series == 2
    save_dataset_hdf5(series, tmp_path / "again.h5")


def test_a_writer_keeps_a_masked_entry_missing(tmp_path):
    data = np.ma.masked_array([[1.0, 1e6], [3.0, 4.0]], mask=[[False, True], [False, False]])
    for rows in (data, list(data)):
        p = tmp_path / "masked.csv"
        save_dataset_csv(rows, p)
        np.testing.assert_array_equal(load_dataset_csv(p)[0], [[1.0, np.nan], [3.0, 4.0]])
