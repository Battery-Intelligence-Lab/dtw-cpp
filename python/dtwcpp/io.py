"""
@file io.py
@brief Reading series, and saving/loading datasets.
@details
A path reads as dtwc_cl reads it: CSV/TSV text, folders of text files and Arrow
IPC through the bound C++ reader (dtwc::read_data; an Arrow IPC file read in
place), so a file reads to the same series in every language; Parquet through the
installed pyarrow, into the Arrow C stream the compiled-in nanoarrow reads. The
result files are C++'s too (Result.save, Problem.write_*).

Supported formats:
- CSV/TSV text, a folder of them, and Arrow IPC: always available
- Parquet: requires pyarrow (the ``parquet`` extra)
- HDF5: requires h5py (optional)

In every writer ``names`` holds one name per series.

HDF5 layout::

    /series     -- (N, L) float64 dataset, gzip-compressed
    /names      -- (N,) variable-length string dataset
    /distmat    -- (N, N) float64 dataset, gzip-compressed (optional)
    /metadata   -- HDF5 root attributes (band, variant, etc.)
@author Volkan Kumtepeli
@date 29 Mar 2026
"""

from __future__ import annotations

import csv
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from dtwcpp._api import _unmasked


# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------

def _import_h5py():
    """h5py, or an ImportError naming how to install it."""
    try:
        import h5py
    except ImportError:
        raise ImportError(
            'h5py is required for HDF5 I/O.  Install it with:  pip install "dtwcpp[hdf5]"'
        ) from None
    return h5py


def _import_pyarrow():
    """``(pyarrow, pyarrow.parquet)``, or an ImportError naming how to install pyarrow."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        raise ImportError(
            'pyarrow is required for Parquet I/O.  Install it with:  pip install "dtwcpp[parquet]"'
        ) from None
    return pa, pq


# ---------------------------------------------------------------------------
# Reading series (dtwcpp.load)
# ---------------------------------------------------------------------------

def _pandas_index(schema):
    """The columns pandas wrote a frame's index to: those its metadata lists (a RangeIndex, an object there, has
    none), and the unnamed one, whose column keeps its name where another tool dropped the metadata."""
    try:
        listed = (schema.pandas_metadata or {}).get("index_columns", [])
    except (ValueError, AttributeError):  # not the JSON pandas writes: as if there were none
        listed = []
    return {name for name in schema.names if name in listed or name.startswith("__index_level_")}


def _parquet_layout(schema, skip_cols):
    """Where a Parquet file's series are, by the C++ reader's rule
    (``resolve_parquet_layout``, dtwc/io/parquet_schema.hpp): ``"one"`` (its one
    Float32/Float64 column is one series), ``"list"`` (a series per row of a list
    column) or ``"rows"`` (each row a series of its values in the file's columns,
    string columns and a pandas index aside), the sample fields, and the first
    string field, which names the rows of the last two. ``skip_cols`` drops the
    leading columns."""
    import pyarrow as pa
    from dtwcpp import IOError as DtwcIOError

    def is_float(kind):
        return pa.types.is_float32(kind) or pa.types.is_float64(kind)

    def is_string(kind):
        return pa.types.is_string(kind) or pa.types.is_large_string(kind)

    def is_list(kind):
        return (pa.types.is_list(kind) or pa.types.is_large_list(kind)) and is_float(kind.value_type)

    index = _pandas_index(schema)
    fields = [field for field in list(schema)[skip_cols:] if is_string(field.type) or field.name not in index]
    label = next((field for field in fields if is_string(field.type)), None)
    first = next((field for field in fields if is_float(field.type) or is_list(field.type)), None)
    if first is None:
        after = f" after the {skip_cols} columns skip_cols drops" if skip_cols else ""
        raise DtwcIOError(f"No scalar/list Float32 or Float64 column found in Parquet schema{after}. "
                          "load() takes no column: read the one you want with "
                          "pyarrow.parquet.read_table(path, columns=[name]) and pass its values, as floats, "
                          "to load() or cluster().")
    if is_list(first.type):
        return "list", [first], label
    if sum(is_float(field.type) for field in fields) == 1:
        return "one", [first], None
    samples = [field for field in fields if not is_string(field.type)]
    for field in samples:
        if not is_float(field.type):
            raise DtwcIOError(
                f"Parquet column '{field.name}' is {field.type}, neither Float32/Float64 nor Utf8/LargeUtf8, "
                "so it cannot be a sample of the series each row holds; drop the leading columns with "
                "skip_cols, or read the column you want with pyarrow.parquet.read_table(path, "
                "columns=[name]) and pass its values to load() or cluster().")
    return "rows", samples, label


def _read_parquet(files, skip_cols, skip_rows, value):
    """Parquet files as one ``data``/``name`` table for nanoarrow, each file by
    the C++ reader's rule (:func:`_parquet_layout`), its values cast to ``value``
    (``pa.float64()`` or ``pa.float32()``): ``skip_rows`` drops its
    leading rows (of its one series, the leading values). One series is named by
    its file's stem; a row by the string field, a null or no field as
    ``series_<i>``, numbered on across the files."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from dtwcpp import InvalidInput
    chunks, names = [], []
    for file in files:
        kind, samples, label = _parquet_layout(pq.read_schema(os.fspath(file)), skip_cols)
        table = pq.read_table(os.fspath(file),
                              columns=[field.name for field in samples] + ([label.name] if label else []))
        drop = min(skip_rows, table.num_rows)
        if kind == "one":
            values = table.column(samples[0].name).combine_chunks().cast(value).slice(drop)
            chunks.append(pa.LargeListArray.from_arrays([0, len(values)], values))
            names.append(Path(file).stem)
            continue
        if kind == "list":  # chunk by chunk: combined, list<float> offsets overflow past 2**31 - 1 values
            chunks += table.column(samples[0].name).slice(drop).cast(pa.large_list(value)).chunks
        else:
            columns = [table.column(field.name).slice(drop) for field in samples]
            for field, column in zip(samples, columns):  # numpy would read a null as NaN; C++ refuses it
                if column.null_count:
                    raise InvalidInput(f"Parquet reader: column '{field.name}' contains {column.null_count} "
                                       "null(s) (drop or fill nulls before clustering).")
            rows = np.column_stack([column.to_numpy() for column in columns])
            flat = pa.array(rows.ravel())
            if flat.type != value:
                flat = flat.cast(value)
            chunks.append(pa.LargeListArray.from_arrays(np.arange(0, rows.size + 1, len(samples)), flat))
        first = len(names)
        labels = table.column(label.name).slice(drop).to_pylist() if label else [None] * (table.num_rows - drop)
        names += [f"series_{first + i}" if name is None else name for i, name in enumerate(labels)]
    return pa.table({"data": pa.chunked_array(chunks, pa.large_list(value)),
                     "name": pa.array(names, pa.string())})


def _read_parquet_data(path, parquet, skip_cols=0, skip_rows=0, dtype="float64"):
    """Parquet files, read by the C++ reader's rule (:func:`_read_parquet`)
    through the installed pyarrow, into the Arrow C stream the compiled-in
    nanoarrow reads, in the precision ``dtype`` names: pyarrow casts the values
    to it. pyarrow's failure is :class:`dtwcpp.IOError` naming the file, and
    memory it is refused (``pyarrow.ArrowMemoryError``) ``MemoryError`` naming
    it, as the C++ readers' refused memory is."""
    from dtwcpp import IOError as DtwcIOError, _dtwcpp_core
    try:
        import pyarrow as pa
        import pyarrow.parquet  # noqa: F401 - _read_parquet's, missing here named with the extra
    except ImportError:
        raise ImportError("Reading Parquet needs pyarrow: install \"dtwcpp[parquet]\".") from None
    try:
        table = _read_parquet(parquet, skip_cols, skip_rows,
                              pa.float32() if dtype == "float32" else pa.float64())
    except pa.ArrowMemoryError as error:  # memory the system refused, no fault of the file: as the C++ readers'
        raise MemoryError(f"load: failed to read '{os.fspath(path)}': {error}") from error
    except (OSError, pa.ArrowException) as error:
        raise DtwcIOError(f"load: failed to read '{os.fspath(path)}': {error}") from error
    return _dtwcpp_core.data_from_arrow_c_array(table, dtype)


def _read_data(source, skip_cols=0, skip_rows=0, delimiter=None, dtype="float64"):
    """Every series ``source`` names, read as dtwc::read_data reads it.

    A .parquet/.pq file, or a folder holding one, is Parquet, read through
    pyarrow; anything else is read by the C++ reader itself: an
    .arrow/.ipc/.feather file is Arrow IPC, read in place (the Data's series are
    views of the file, which it keeps open), and the rest CSV/TSV text, one file
    (a series per row) or a folder (a series per file). ``skip_cols`` drops
    leading fields and ``skip_rows`` leading lines of text, and a Parquet file's
    leading columns and rows; ``delimiter`` None infers it from the extension
    (tab for .tsv/.txt, else comma). ``dtype`` (``"float64"`` or ``"float32"``,
    any spelling the C++ table takes) is the precision the series are stored in.
    A read failure is :class:`dtwcpp.IOError` naming the file, an option the
    input cannot honour :class:`dtwcpp.InvalidInput`, both with the C++ reader's
    words; memory the system refuses is ``MemoryError``.
    """
    from dtwcpp import InvalidInput, _dtwcpp_core
    dtype = _dtwcpp_core._dtype(dtype)
    path = os.fspath(source)
    parquet = _dtwcpp_core._parquet_files(path)
    if parquet:
        if delimiter:
            raise InvalidInput("--delimiter (delimiter) splits CSV/TSV text into fields and cannot be "
                               "honoured for this input; drop it, or pass a text input.")
        return _read_parquet_data(path, parquet, skip_cols, skip_rows, dtype)
    return _dtwcpp_core._read_data(path, skip_cols, skip_rows, delimiter or "", dtype)


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def _normalize_series_input(
    data: np.ndarray | Sequence[Any],
) -> tuple[np.ndarray | list[np.ndarray], bool]:
    """Validate and normalize 2-D array or sequence-of-1-D-series input before opening any file.

    Returns
    -------
    tuple
        ``(normalized, is_ragged)`` where ``normalized`` is a float64 2-D
        ndarray when rectangular, or ``list[np.ndarray]`` when series lengths differ.
    """
    if isinstance(data, (str, bytes, bytearray, os.PathLike)):
        raise TypeError("data must be a 2-D array or a sequence of 1-D series, not a path or string.")

    data = _unmasked(data)
    if isinstance(data, np.ndarray):
        if data.ndim != 2:
            raise ValueError(f"Expected a 2-D array of series, got {data.ndim}-D shape {data.shape}.")
        if data.dtype.kind == "c":
            raise TypeError("Complex series are not supported.")
        return np.asarray(data, dtype=np.float64), False

    if isinstance(data, Sequence):
        rows: list[np.ndarray] = []
        for i, row in enumerate(data):
            if isinstance(row, (str, bytes, bytearray, os.PathLike)):
                raise TypeError(f"Series {i} must be numeric, not {type(row).__name__}.")
            arr = np.asarray(_unmasked(row))
            if arr.dtype.kind == "c":
                raise TypeError("Complex series are not supported.")
            if arr.ndim != 1:
                raise ValueError(f"Expected 1-D numeric sequence for series {i}, got {arr.ndim}-D shape {arr.shape}.")
            if arr.size == 0:
                raise ValueError(f"Series {i} is empty.")
            rows.append(np.asarray(arr, dtype=np.float64))
        if not rows:
            return np.empty((0, 0), dtype=np.float64), False
        lengths = {row.shape[0] for row in rows}
        if len(lengths) == 1:
            return np.vstack(rows), False
        return rows, True

    arr = np.asarray(data)
    if arr.dtype.kind == "c":
        raise TypeError("Complex series are not supported.")
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D array or a sequence of 1-D series, got {arr.ndim}-D shape {arr.shape}.")
    return np.asarray(arr, dtype=np.float64), False


def _series_names(names, n_series):
    """``names`` as a list of str, one per series (None: no names)."""
    if names is None:
        return None
    if isinstance(names, (str, bytes)):
        raise TypeError("names must be a sequence of series names, not one string.")
    names = [str(name) for name in names]
    if len(names) != n_series:
        raise ValueError(f"names must give one name per series: {n_series} series, {len(names)} names.")
    return names


def save_dataset_csv(
    data: np.ndarray | Sequence[Any],
    path: str | Path,
    names: list[str] | None = None,
) -> None:
    """Save a time-series dataset (rectangular or ragged) to CSV.

    Each row is one series, each column is one time step.

    Parameters
    ----------
    data : np.ndarray or sequence of 1-D sequences
        (N, L) array or sequence of N 1-D time series (equal or variable length).
    path : str or Path
        Destination file path.
    names : list[str], optional
        One name per series, written as a first row with every field quoted (a
        name holds no line break); the file has no name column. Without names
        the file holds the numbers only. :func:`load_dataset_csv` returns the
        row as ``names``; :func:`dtwcpp.load` and ``dtwc_cl`` reject it unless
        told to skip it (``skip_rows=1``, ``--skip-rows 1``), and then take
        no names from it. The file is UTF-8.

    Raises
    ------
    ValueError
        If *names* does not give one name per series, or a name holds a line break.
    """
    normalized, is_ragged = _normalize_series_input(data)
    names = _series_names(names, len(normalized))
    if names is not None and any("\n" in name or "\r" in name for name in names):
        raise ValueError("a series name in a CSV header cannot hold a line break.")
    with open(Path(path), "w", encoding="utf-8", newline="") as f:
        if names is not None:
            csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n").writerow(names)
        if not is_ragged:
            np.savetxt(f, normalized, delimiter=",")
            return
        for row in normalized:
            f.write(",".join(f"{float(v):.18e}" for v in row) + "\n")


def _is_number(field):
    try:
        float(field)
    except ValueError:
        return False
    return "_" not in field  # float() reads "1_0"; the C++ reader does not


def load_dataset_csv(path: str | Path) -> tuple[np.ndarray | list[np.ndarray], list[str]]:
    """Load a time-series dataset from a UTF-8 CSV file.

    Expects an optional header row followed by numeric rows. Line 1 is a header
    if it holds a double quote or no field of it is a number (``nan`` and
    ``inf`` are numbers), and data if every field is one; any other line 1,
    such as ``1,NA,3``, raises ``ValueError``. Numeric column names written
    without quotes therefore read as a series. Only the header detection is
    done here; the numeric rows are parsed by the C++ reader that dtwc_cl and
    :func:`dtwcpp.load` use.

    Returns
    -------
    data : np.ndarray or list of np.ndarray
        (N, L) float64 array; a list of N float64 arrays when the series differ in length.
    names : list[str]
        Series names from the header (empty list if no header).
    """
    path = Path(path)
    delim = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    # utf-8-sig drops a byte-order mark (Excel's "CSV UTF-8"), which otherwise
    # made the first data row look like a header and dropped the first series.
    with open(path, newline="", encoding="utf-8-sig") as f:
        line = f.readline()
    first_row = next(csv.reader([line], delimiter=delim), [])

    numbers = [_is_number(value) for value in first_row]
    if '"' in line or (first_row and not any(numbers)):
        names_out, skip_rows = first_row, 1
    elif all(numbers):
        names_out, skip_rows = [], 0
    else:
        raise ValueError(
            f"load_dataset_csv: line 1 of '{path}' mixes numbers and other text, so it is neither a header "
            "nor a series. If it is a header, quote its fields; if it is a series, correct its values "
            "(a missing value is written nan).")

    from dtwcpp import _dtwcpp_core
    data = _dtwcpp_core._read_data(str(path), 0, skip_rows, delim)
    rows = [row for row in map(data.series, range(data.size)) if row]
    if len({len(row) for row in rows}) > 1:
        return [np.asarray(row, dtype=np.float64) for row in rows], names_out
    return np.array(rows, dtype=np.float64), names_out


# ---------------------------------------------------------------------------
# HDF5
# ---------------------------------------------------------------------------

def save_dataset_hdf5(
    data: np.ndarray | Sequence[Any],
    path: str | Path,
    names: list[str] | None = None,
    distance_matrix: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save a time-series dataset (rectangular or ragged, and optional distance matrix) to HDF5.

    Parameters
    ----------
    data : np.ndarray or sequence of 1-D sequences
        (N, L) array or sequence of N 1-D series (stored with ``vlen_dtype`` when ragged).
    path : str or Path
        Destination ``.h5`` file.
    names : list[str], optional
        One name per series, stored in ``/names``.
    distance_matrix : np.ndarray, optional
        (N, N) pairwise distance matrix stored in ``/distmat``.
    metadata : dict, optional
        Scalar key/value pairs stored as HDF5 root attributes.

    Raises
    ------
    ImportError
        If *h5py* is not installed.
    ValueError
        If *names* does not give one name per series.
    """
    h5py = _import_h5py()
    normalized, is_ragged = _normalize_series_input(data)
    names = _series_names(names, len(normalized))
    distmat_arr = None if distance_matrix is None else np.asarray(distance_matrix, dtype=np.float64)

    path = Path(path)
    with h5py.File(path, "w") as f:
        if is_ragged:
            vlen = np.empty(len(normalized), dtype=object)
            for i, row in enumerate(normalized):
                vlen[i] = row
            f.create_dataset("series", data=vlen, dtype=h5py.vlen_dtype(np.float64))
        else:
            f.create_dataset("series", data=normalized, compression="gzip", compression_opts=4)
        if names is not None:
            dt = h5py.string_dtype()
            f.create_dataset("names", data=names, dtype=dt)
        if distmat_arr is not None:
            f.create_dataset(
                "distmat",
                data=distmat_arr,
                compression="gzip",
                compression_opts=4,
            )
        if metadata:
            for k, v in metadata.items():
                f.attrs[k] = v


def load_dataset_hdf5(path: str | Path) -> dict[str, Any]:
    """Load a time-series dataset from HDF5.

    Returns
    -------
    dict
        Keys: ``series`` (ndarray; a list of 1-D arrays when stored ragged),
        ``names`` (list[str] or None),
        ``distmat`` (ndarray or None), ``metadata`` (dict).

    Raises
    ------
    ImportError
        If *h5py* is not installed.
    """
    h5py = _import_h5py()

    path = Path(path)
    with h5py.File(path, "r") as f:
        series = f["series"][:]
        if series.dtype == object:  # ragged: an object array is no series input
            series = list(series)
        names = f["names"][:] if "names" in f else None
        return {
            "series": series,
            "names": None if names is None else [
                n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in names
            ],
            "distmat": f["distmat"][:] if "distmat" in f else None,
            "metadata": dict(f.attrs),
        }


# ---------------------------------------------------------------------------
# Parquet
# ---------------------------------------------------------------------------

def save_dataset_parquet(
    data: np.ndarray | Sequence[Any],
    path: str | Path,
    names: list[str] | None = None,
) -> None:
    """Save a time-series dataset (rectangular or ragged) to Parquet (Snappy-compressed).

    Rectangular inputs write one column per time step (``t0, t1, ...``). Ragged
    inputs, and series of one value (which one column per step would read back
    as a single series), write a ``sequence`` ``large_list<float64>`` column.
    *names* go in a ``name`` string column beside them.

    Parameters
    ----------
    data : np.ndarray or sequence of 1-D sequences
        (N, L) array or sequence of N 1-D series.
    path : str or Path
        Destination ``.parquet`` file.
    names : list[str], optional
        One name per series.

    Raises
    ------
    ImportError
        If *pyarrow* is not installed.
    ValueError
        If *names* does not give one name per series.
    """
    pa, pq = _import_pyarrow()
    normalized, is_ragged = _normalize_series_input(data)
    names = _series_names(names, len(normalized))

    if is_ragged or normalized.shape[1] == 1:
        columns: dict[str, Any] = {
            "sequence": pa.array([row.tolist() for row in normalized], type=pa.large_list(pa.float64()))
        }
    else:
        columns = {f"t{i}": normalized[:, i] for i in range(normalized.shape[1])}
    if names is not None:
        columns["name"] = pa.array(names, type=pa.string())
    pq.write_table(pa.table(columns), str(Path(path)), compression="snappy")


def _is_string(pa, kind):
    if pa.types.is_dictionary(kind):  # a pandas categorical
        kind = kind.value_type
    return pa.types.is_string(kind) or pa.types.is_large_string(kind)


def _is_list(pa, kind):
    return pa.types.is_list(kind) or pa.types.is_large_list(kind)


def _sample_columns(pa, schema, label):
    """The columns that hold a Parquet file's samples, by the rule of :func:`dtwcpp.load`: its first list column,
    its one floating-point column, or all but ``label``, the string columns and a pandas index, which must then
    all be floating-point, or an integer id would be read as a time step. Unlike there, a file without
    floating-point values gives its other numbers, and a list of integers comes before a single scalar column."""
    def floating(field):
        return pa.types.is_floating(field.type.value_type if _is_list(pa, field.type) else field.type)

    index = _pandas_index(schema)
    numbers = [f for f in schema if f.name != label and f.name not in index and not _is_string(pa, f.type)]
    samples = [f for f in numbers if floating(f)] or numbers
    if not samples:
        raise ValueError(f"no column holds samples; the file has {schema.names}.")
    lists = [f.name for f in (numbers if len(samples) == 1 else samples) if _is_list(pa, f.type)]
    if lists:
        return lists[:1]
    if 1 < len(samples) < len(numbers):
        other = next(f for f in numbers if not floating(f))
        raise ValueError(
            f"column '{other.name}' is {other.type} among floating-point columns, so it looks like a label, not a "
            "time step: name it as name_column (dtwc-convert: --name-column), or leave it out.")
    return [f.name for f in samples]


def _parquet_series(path, columns=None, name_column=None):
    """A Parquet file's series as float64, a null as NaN, and their names: the reader of
    :func:`load_dataset_parquet` and dtwc-convert. Without ``columns``, :func:`_sample_columns` finds the samples,
    and without ``name_column`` the first string column names the rows. One column of numbers is one series,
    named by the file, unless ``name_column`` names its rows."""
    pa, pq = _import_pyarrow()
    schema = pq.read_schema(os.fspath(path))
    missing = [name for name in [*(columns or []), name_column] if name and name not in schema.names]
    if missing:
        raise ValueError(f"column(s) {missing} not found in '{path}'; it has {schema.names}.")
    label = name_column or next((f.name for f in schema if _is_string(pa, f.type)), None)
    samples = columns or _sample_columns(pa, schema, label)
    table = pq.read_table(os.fspath(path), columns=list(dict.fromkeys([*samples, *([label] if label else [])])))
    kind = schema.field(samples[0]).type
    if len(samples) == 1 and not _is_list(pa, kind) and not name_column:
        return table.column(samples[0]).to_numpy().astype(np.float64)[None, :], [Path(path).stem]
    labels = table.column(label).to_pylist() if label else [None] * table.num_rows
    names = [f"series_{i}" if name is None else str(name) for i, name in enumerate(labels)]
    if not _is_list(pa, kind):
        return np.column_stack([table.column(name).to_numpy() for name in samples]).astype(np.float64, copy=False), names
    if pa.types.is_nested(kind.value_type):
        raise ValueError(f"column '{samples[0]}' is {kind}; each row must be one list of numbers.")
    if table.column(samples[0]).null_count:
        raise ValueError(f"column '{samples[0]}' holds a NULL series; fill or drop it.")
    series = []
    for chunk in table.column(samples[0]).chunks:
        values, ends = chunk.values.to_numpy(zero_copy_only=False), chunk.offsets.to_numpy()
        series += [np.array(values[a:b], dtype=np.float64) for a, b in zip(ends[:-1], ends[1:])]
    return series, names


def load_dataset_parquet(
    path: str | Path,
    column: str | None = None,
    name_column: str | None = None,
) -> tuple[np.ndarray | list[np.ndarray], list[str]]:
    """Load a time-series dataset from Parquet.

    Two layouts are supported:

    1. **Columnar (rectangular)** — each column is one time step, each row one
       series. Returns ``(ndarray of shape (N, L), list[str] series names)``. This
       is the format written by :func:`save_dataset_parquet`.
    2. **List-column (ragged)** — one column of type ``list<float>`` or
       ``large_list<float>`` holds one variable-length series per row. This is
       what Polars writes when you store a Series-of-arrays. Returns
       ``(list of ndarrays, list[str] series names)``.

    The columns are told apart as :func:`dtwcpp.load` does it. String columns and
    the index of a pandas frame are not samples. A file's only floating-point
    column is one series, a ``(1, L)`` array named by the file, whatever integer
    columns stand beside it; beside several, an integer column is refused. Unlike
    there, a file of integers is read too, and a null sample is NaN.

    Parameters
    ----------
    path :
        Path to the ``.parquet`` file.
    column :
        Name of the list column to extract for layout 2. If ``None``,
        auto-detected as the first list / large-list column in the schema.
        Ignored for layout 1.
    name_column :
        Name of the column that holds the series names (e.g. ``"id"`` or
        ``"ride_number"``). If ``None``, the file's first string column, as
        :func:`dtwcpp.load`; without one, and for a null name,
        ``series_0, series_1, ...``.

    Returns
    -------
    data : ndarray or list of ndarray
        Layout 1: ``(N, L)`` float64 array. Layout 2: list of N float64 arrays
        with potentially different lengths.
    names : list[str]
        Series names.

    Raises
    ------
    ImportError
        If *pyarrow* is not installed.
    ValueError
        If ``column`` is given but does not exist or is not a list type,
        ``name_column`` does not exist, or a column is neither a time step nor
        a name.
    """
    if column is not None:
        pa, pq = _import_pyarrow()
        schema = pq.read_schema(os.fspath(path))
        if column in schema.names and not _is_list(pa, schema.field(column).type):
            raise ValueError(
                f"Column '{column}' has type {schema.field(column).type}, expected list / large_list. "
                f"Drop the `column` argument to use the rectangular layout."
            )
    return _parquet_series(path, None if column is None else [column], name_column)
