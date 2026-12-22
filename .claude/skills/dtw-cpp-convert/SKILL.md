---
name: dtw-cpp-convert
description: Convert time-series datasets between CSV/TSV, Parquet, HDF5, and zero-copy Arrow IPC (.arrow/.ipc/.feather) for DTWC++.
---

# DTWC++ Convert

Convert datasets into formats optimized for DTWC++ v2.0, especially Arrow IPC (memory-mapped in place by C++ in every build and language).

## Format characteristics

| Extension | Engine | Notes |
|---|---|---|
| `.arrow`, `.ipc`, `.feather` | Built-in `nanoarrow` | Zero-copy mmap by `dtwc_cl`, `dtwcpp`, and `+dtwc`; supports uncompressed, LZ4, ZSTD, `ndim > 1` schema metadata |
| `.parquet`, `.pq` | `pyarrow` / Arrow C++ (`-DDTWC_ENABLE_ARROW=ON`) / `parquetread` | Compressed columnar (`Float32`/`Float64` columns) or variable-length `List`/`LargeList`; native CLI/C++ streaming needs `-DDTWC_ENABLE_ARROW=ON` (default `OFF`), else convert to `.arrow` |
| `.csv`, `.tsv`, `.txt` | Core `fast_float` reader | Portable plain text (`skip_rows`, `skip_cols`, `delimiter`) |
| `.h5`, `.hdf5` | `h5py` (`dtwcpp.io`) | Hierarchical groups / metadata; note `h5py` is optional (`dtwcpp.load_dataset_hdf5`) |
| `.dtwm` | Core checkpoint mmap | Binary packed triangular **distance matrix** from `--checkpoint`, not raw time series |

## Recommended: `dtwc-convert` CLI (to Arrow IPC)

Installed automatically with the `dtwcpp` Python package; writing Arrow IPC needs `pip install "dtwcpp[parquet]"`:

```bash
dtwc-convert input.parquet -o output.arrow
dtwc-convert input.parquet -o output.arrow --ndim 2 --name-column series_id
dtwc-convert input.csv -o output.arrow --skip-rows 1 --skip-cols 1 --delimiter ";"
dtwc-convert input.h5 -o output.arrow
```

Options shown above: `ndim` (`1`), `skip-rows` (`0`), `skip-cols` (`0`), `delimiter` (auto), `columns` (feature columns for columnar Parquet), and `name-column` (Parquet series ID column; default: the first string column).

## Programmatic conversion in Python

```python
import dtwcpp as dc

ds = dc.load("input.csv", skip_rows=1, skip_cols=1)
series = ds.as_series()

# Save to Parquet (requires pyarrow); names=, here and for HDF5, is one name per series
dc.save_dataset_parquet(series, "output.parquet")

# Save to HDF5 (requires h5py)
dc.save_dataset_hdf5(series, "output.h5")

# Or load and stream Arrow array / DataFrame directly without intermediate files:
import pyarrow as pa
arr = pa.array(series)
res = dc.cluster(arr, k=3)
```

Note: DTWC++ reads variable-length Arrow IPC and Parquet list columns natively without padding series to uniform length.
