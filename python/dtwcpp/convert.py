"""
@file convert.py
@brief CLI tool to convert time series data between formats.

Converts Parquet/CSV/HDF5 to Arrow IPC (.arrow).
The C++ reader (dtwc_cl, dtwc::read_data; every build and language) reads Arrow IPC files in place.

Usage::

    dtwc-convert input.parquet -o output.arrow
    dtwc-convert input.csv -o output.arrow
    dtwc-convert input.parquet -o output.arrow --name-column name
@author Volkan Kumtepeli
@date 08 Apr 2026
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from collections.abc import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_parquet(path: Path, columns: list[str] | None, name_col: str | None):
    """Load from Parquet. Returns (list[np.ndarray], list[str]).

    Handles two Parquet layouts:
      - Columnar: each column is a timestep, each row is a series
      - List column: a single column of type List<float64>, each cell is a series
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        raise ImportError(
            'pyarrow is required for Parquet input. Install: pip install "dtwcpp[parquet]"'
        ) from None

    pf = pq.ParquetFile(str(path))
    schema = pf.schema_arrow
    missing = [c for c in [*(columns or []), name_col] if c and c not in schema.names]
    if missing:
        raise ValueError(f"column(s) {missing} not in the file; it has {schema.names}")
    from dtwcpp.io import _names_and_samples
    name_col, samples = _names_and_samples(pa, schema, name_col)
    all_names: list[str] = []
    all_series: list[np.ndarray] = []

    # Determine feature columns once from schema
    feat_cols = samples if columns is None else columns

    # Detect if any feature column is a list type (variable-length series layout)
    is_list_layout = False
    if feat_cols:
        first_type = schema.field(feat_cols[0]).type
        is_list_layout = pa.types.is_list(first_type) or pa.types.is_large_list(first_type)

    for batch in pf.iter_batches(batch_size=10_000):
        tbl = batch.to_pydict()
        n_rows = batch.num_rows

        # Without a name column, and for a null name: series_<i>, as dtwcpp.load names them
        base = len(all_series)
        labels = [None] * n_rows if name_col is None else tbl[name_col]
        all_names.extend(f"series_{base + i}" if v is None else str(v) for i, v in enumerate(labels))

        if is_list_layout:
            # List column: each cell is already a full series
            col_name = feat_cols[0]
            for i in range(n_rows):
                val = tbl[col_name][i]
                if val is None:
                    raise ValueError(
                        f"NULL found in list column '{col_name}' at row {len(all_series)}. "
                        "Fill or drop NULLs before conversion.")
                series = np.array(val, dtype=np.float64)
                if np.any(~np.isfinite(series)):
                    raise ValueError(
                        f"NaN or non-finite value found in series at row {len(all_series)}. "
                        "Fill or drop non-finite values before conversion.")
                if series.ndim != 1:
                    raise ValueError(f"Expected 1D series, got shape {series.shape}")
                all_series.append(series)
        else:
            # Columnar layout: each column is a timestep, vectorize with numpy
            cols = [np.array(tbl[c], dtype=np.float64) for c in feat_cols]
            matrix = np.column_stack(cols)  # (n_rows, n_cols)
            # Check for NaN/NULL/inf (None becomes NaN in numpy)
            if np.any(~np.isfinite(matrix)):
                bad = int(np.flatnonzero((~np.isfinite(matrix)).any(axis=1))[0])
                raise ValueError(
                    f"NaN/NULL or non-finite value found in series at row {len(all_series) + bad}. "
                    "Fill or drop non-finite values before conversion.")
            all_series.extend(matrix)

    return all_series, all_names


def _load_csv(
    path: Path,
    *,
    skip_rows: int = 0,
    skip_cols: int = 0,
    delimiter: str = "",
):
    """Load CSV/TSV via the C++ text reader, supporting variable-length rows."""
    import dtwcpp

    data = dtwcpp.load(
        str(path),
        skip_rows=skip_rows,
        skip_cols=skip_cols,
        delimiter=delimiter or None,
    ).as_data()
    series = [np.asarray(data.series(i), dtype=np.float64) for i in range(data.size)]
    names = list(data.p_names) or [f"series_{i}" for i in range(len(series))]
    return series, names


def _load_hdf5(path: Path):
    """Load from HDF5. Returns (list[np.ndarray], list[str])."""
    from .io import load_dataset_hdf5

    result = load_dataset_hdf5(path)
    data = result["series"]  # (N, L) array, or N 1-D arrays when stored ragged (h5py.vlen_dtype)
    names = result["names"] or [f"series_{i}" for i in range(len(data))]
    series_list = []
    for row in map(np.asarray, data):
        if row.dtype.kind not in "biuf":
            raise ValueError(f"HDF5 'series' must hold real numbers, got dtype {row.dtype}.")
        if row.ndim != 1:
            raise ValueError(f"Expected 1D series, got shape {row.shape}")
        series_list.append(row.astype(np.float64, copy=False))  # the writer reads the bytes as native float64
    return series_list, names


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def _write_arrow_ipc(
    series_list: list[np.ndarray],
    names: list[str],
    output: Path,
    ndim: int = 1,
) -> None:
    """Write Arrow IPC file (Feather v2) with zero-copy-friendly layout.

    Schema:
      - "name": utf8 (series name)
      - "data": large_list<float64> (int64 offsets, safe for >2B elements)

    Metadata:
      - "ndim": str(ndim)

    Written uncompressed, so the C++ reader maps the buffers without decoding.
    """
    try:
        import pyarrow as pa
        import pyarrow.ipc as ipc
    except ImportError:
        raise ImportError(
            'pyarrow is required for Arrow IPC output. Install: pip install "dtwcpp[parquet]"'
        ) from None

    name_array = pa.array(names, type=pa.utf8())

    # LargeList<Float64> with int64 offsets — safe for >2B total elements
    flat_values = np.concatenate(series_list) if series_list else np.array([], dtype=np.float64)
    offsets = np.zeros(len(series_list) + 1, dtype=np.int64)
    for i, s in enumerate(series_list):
        offsets[i + 1] = offsets[i] + len(s)

    # Zero-copy: wrap numpy buffer directly instead of copying
    buf = pa.py_buffer(flat_values)
    values_array = pa.Array.from_buffers(pa.float64(), len(flat_values), [None, buf])
    offsets_array = pa.array(offsets, type=pa.int64())
    data_array = pa.LargeListArray.from_arrays(offsets_array, values_array)

    schema = pa.schema(
        [
            pa.field("name", pa.utf8()),
            pa.field("data", pa.large_list(pa.float64())),
        ],
        metadata={"ndim": str(ndim)},
    )

    # Write as single RecordBatch (ensures single chunk for C++ reader)
    batch = pa.record_batch({"name": name_array, "data": data_array}, schema=schema)
    with pa.OSFile(str(output), "wb") as sink, ipc.new_file(sink, schema) as writer:
        writer.write_batch(batch)

    print(f"Wrote {len(series_list)} series to {output} ({output.stat().st_size / 1e6:.1f} MB)")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dtwc-convert",
        description="Convert time series data between formats for DTWC++.",
    )
    parser.add_argument("input", type=Path, help="Input file (parquet, csv, tsv, h5)")
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="Output file (.arrow, .ipc, or .feather)")
    parser.add_argument("--ndim", type=int, default=1,
                        help="Number of feature dimensions per timestep (default: 1)")
    parser.add_argument("--skip-rows", type=int, default=0,
                        help="Leading lines to skip in CSV/TSV input (default: 0)")
    parser.add_argument("--skip-cols", type=int, default=0,
                        help="Leading columns to skip in CSV/TSV input (default: 0)")
    parser.add_argument("--delimiter", type=str, default="",
                        help="Single-character field delimiter for CSV/TSV input (default: auto)")
    parser.add_argument("--columns", nargs="+", default=None,
                        help="Feature columns to use (Parquet only)")
    parser.add_argument("--name-column", type=str, default=None,
                        help="Column containing series names (Parquet only; default: the first string column)")

    args = parser.parse_args(argv)

    inp: Path = args.input
    out: Path = args.output
    if args.ndim < 1:
        raise ValueError("--ndim must be at least 1.")

    if not inp.exists():
        print(f"Error: input file not found: {inp}", file=sys.stderr)
        return 1

    # Load based on input extension
    suffix = inp.suffix.lower()
    if suffix in (".parquet", ".pq"):
        series_list, names = _load_parquet(inp, args.columns, args.name_column)
    elif suffix in (".csv", ".tsv"):
        series_list, names = _load_csv(
            inp,
            skip_rows=args.skip_rows,
            skip_cols=args.skip_cols,
            delimiter=args.delimiter,
        )
    elif suffix in (".h5", ".hdf5"):
        series_list, names = _load_hdf5(inp)
    else:
        print(f"Error: unsupported input format: {suffix}", file=sys.stderr)
        return 1

    for i, s in enumerate(series_list):
        if len(s) % args.ndim != 0:
            raise ValueError(
                f"Series {i} length ({len(s)}) is not divisible by ndim ({args.ndim})."
            )

    print(f"Loaded {len(series_list)} series from {inp}")

    # Write based on output extension
    out_suffix = out.suffix.lower()
    if out_suffix in (".arrow", ".ipc", ".feather"):
        _write_arrow_ipc(series_list, names, out, ndim=args.ndim)
    else:
        print(f"Error: unsupported output format: {out_suffix}", file=sys.stderr)
        return 1

    return 0


def _cli_main(argv: Sequence[str] | None = None) -> int:
    """Console entry point printing user-friendly errors without tracebacks."""
    from . import DtwcError

    try:
        return main(argv)
    except (ImportError, OSError, DtwcError, ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(_cli_main())
