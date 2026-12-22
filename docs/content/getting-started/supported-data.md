---
title: Supported data formats
weight: 3
---


# Supported data formats

DTW-C++ reads univariate and multivariate time series from single files (one series per row, or columnar layouts below) or from folders (one series per file).

Series are stored as float64 unless you ask for float32, half the memory, where
they are loaded: `--dtype float32` for `dtwc_cl`, `dtype="float32"` in Python's
`dtwcpp.load` and `dtwcpp.cluster`, `'Dtype', 'float32'` in MATLAB's `dtwc.load`
and `dtwc.cluster`, `DataLoader::dtype(core::Precision::Float32)` or
`dtwc::load(..., dtype)` in C++. Every reader rounds the double it reads, so a
file gives the same float32 series in every language, and no double copy is held.
Series already in memory are stored as float64, whatever their own type, unless
`dtype` says otherwise.

## Reading data from disk

You can specify either a _file path_ or a _folder path_ for your data. The delimiter of a text file is inferred from its extension: `.csv` is comma-separated, `.tsv` and `.txt` tab-separated, and any other extension comma-separated; the files of a folder are read as comma-separated. `--delimiter` (`delimiter` in Python, `'Delimiter'` in MATLAB) names another one-character delimiter, for a file or a folder.

### Specifying a file path

A _file path_ points to a single file containing all of your data, represented in variable-length rows. The values might be separated by commas, tabs, or spaces (with the space delimiter, any run of spaces and tabs separates two values). In this scenario, time-series names are allocated sequentially from 1 to N, row by row.

A blank line is not a series: blank lines at the end of the file are ignored, and a blank line followed by more data is an error naming its row. Write a missing value as `nan`; an empty field is an error. Numbers are read the same way on every platform and in every locale: `.` is the decimal separator, a UTF-8 byte-order mark at the start of the file is skipped, and a Ctrl-Z byte is a non-numeric field like any other, not the end of the file. A line ends in LF or CRLF; a CR anywhere else is part of its field, so a file whose lines end in a bare CR is an error. `dtwc_cl`, C++ `dtwc::read_data`, Python `dtwcpp.load()` and MATLAB `dtwc.load()` read text with this one reader.

**Example:** A file with 5 time-series of varying lengths:

|       |       |       |       |       |       |       |       |       |
|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| 43.87 | 48.98 | 27.60 | 49.84 | 75.13 | 95.93 |       |       |       |
| 38.16 | 44.56 |       |       |       |       |       |       |       |
| 76.55 | 64.63 | 65.51 | 6.10  | 29.11 | 13.86 | 81.43 | 25.11 |       |
| 79.52 | 70.94 | 16.26 | 58.53 | 69.91 | 14.93 | 24.35 | 61.60 | 12.71 |
| 18.69 | 75.47 | 11.90 | 22.38 |       |       |       |       |       |

### Specifying a folder path

A _folder path_ can contain multiple individual files, each representing a _single_ time series. Each line of these files holds exactly one value, after the columns skipped with `--skip-cols`; a line with more fields is an error, not a line whose extra fields are dropped. The values may be separated by commas, tabs, or spaces. In this case, time-series names are derived from the individual file names. Hidden files (names starting with `.`, such as `.DS_Store` or `.gitkeep`) are not series and are skipped. Blank lines follow the single-file rule above: ignored at the end, an error before more data.

**Example:** A `file.csv` is available, with two columns separated by a comma; the first column is just an index, and the second column is the actual data. The index column must be skipped; read without doing so, the file is rejected. Files written by pandas start with a `,0` header row. To read the data points in such files, pass `--skip-rows 1 --skip-cols 1` to `dtwc_cl` (`start_row(1).start_column(1)` on a C++ `DataLoader`, `skip_rows=1, skip_cols=1` in Python, `'SkipRows', 1, 'SkipCols', 1` in MATLAB's `dtwc.load`).

|   | , | 0     |
|---|---|-------|
| 0 | , | 43.87 |
| 1 | , | 48.98 |
| 2 | , | 27.60 |
| 3 | , | 49.84 |
| 4 | , | 75.13 |
| 5 | , | 95.93 |

## Parquet

Parquet provides columnar, compressed storage. `dtwc_cl` and the C++ library read
it in a build with `-DDTWC_ENABLE_ARROW=ON` (which pulls in Apache Arrow), Python
with the installed pyarrow (the `dtwcpp[parquet]` extra; the wheel links no Arrow
C++, and without pyarrow reading raises `ImportError` naming the extra), and
MATLAB with its own `parquetread` (R2019a or later; the MEX links no Arrow C++).
The three read a file by one rule, so a file gives the same series and names in
every language (one with a named pandas index aside, see below); the eager and the
row-group (streaming) readers share it.

### Which columns are series

`--column NAME` reads that column: a List/LargeList Float32/Float64 column is one
series per row, a scalar Float32/Float64 column one series. Without it, the first
top-level column that is Float32/Float64, or a list of them, decides:

- **A list column** (list-per-row): each list cell is one variable-length series.
- **A scalar column, with other scalar Float32/Float64 columns** (one row per
  series): each row is a series of its values in the file's columns, in file
  order, as a CSV row is read; string columns are not values, nor is the index of
  a pandas frame. Any other column among them (an integer id, say) is an error
  naming it: drop it with `--skip-cols`, or read one column with `--column`.
  MATLAB's reader does not see which named column is an index and leaves out only
  an unnamed one, so for MATLAB write the frame with `to_parquet(path, index=False)`.
  `dtwcpp.io.save_dataset_parquet` writes this layout (a column per time step, and
  the series names in a `name` column); ragged series, and series of one value, it
  writes as a list column.
- **The file's only Float32/Float64 column** (scalar): all its rows form one
  time series, named by the file. The rows are not independent clustering
  points; a folder of such files holds one series per file.

The rows of a list column and of the row layout are named by the file's first
string column (a null as `series_<i>`); without one they are `series_0`,
`series_1`, ..., numbered on across the files of a folder, so its files never
repeat a `series_<i>` name.

`--skip-cols N` drops a file's first N columns and `--skip-rows N` its first N
rows (of a one-column series, its first N values), as they drop a CSV row's
leading fields and a CSV file's leading lines (`skip_cols`, `skip_rows` in
Python, `'SkipCols'`, `'SkipRows'` in MATLAB): a dropped column is neither read
nor a name, and the rows are numbered after the dropped ones. `--column` names one
of the columns `--skip-cols` leaves; `--delimiter` is for text only.

CLI:

```bash
dtwc_cl -i rows.parquet -k 5                          # rows of the float columns
dtwc_cl -i rows.parquet --skip-cols 1 -k 5            # the first column is an integer id
dtwc_cl -i data.parquet --column series -k 5          # one list column
dtwc_cl -i /path/to/parquet_folder/ --column Voltage -k 5
```

C++:

```cpp
problem.set_data(dtwc::io::read_arrow("data.parquet", "Voltage")); // io/read_arrow.hpp
```

Python and MATLAB:

```python
data = dtwcpp.load("rows.parquet", skip_cols=1).as_data()
```

```matlab
data = dtwc.load('rows.parquet', 'SkipCols', 1);
[series, names] = data.as_series();
```

A folder reads each of its `.parquet`/`.pq` files by the rule, in the order a
folder of CSV files is read (sorted, hidden files skipped). A null series or
value in the rows read (the rows `--skip-rows` drops are not read) is refused by
the C++ reader and Python; MATLAB's `parquetread` refuses a null series and reads
a null value as NaN, which DTWC++ takes as a missing value, and a column of nulls
as a Float64 column.

### Metadata-first RAM-limited streaming

`--ram-limit` is the run's soft memory budget, a plan rather than a cap (0, the default: 90 % of
the memory available; [the memory limit](../cli/#the-memory-limit)). For Parquet it plans the run from the schema and row-group metadata
before the selected payload is materialised. When the conservative decode/materialisation
estimate exceeds the data cap (the limit less the threads' reserve), the CLI can stream only a single file of one series
per row (a list column, or the row layout) through non-full FastCLARA:

```bash
dtwc_cl -i data.parquet --column series -k 5 --method clara \
  --sample-size 500 --ram-limit 2GiB
```

Under an explicit `--ram-limit`, a one-column file (one series), directories, non-CLARA methods, and a sample resolving to all
N series stop with an `InvalidInput` while over budget. The automatic
limit (0) never fails a run: it streams only where FastCLARA can, for a sample smaller
than N and without `--checkpoint` or `--dist-matrix`, and elsewhere the series load as
they would without a limit. Parquet
row groups are indivisible; rewrite the file with smaller row groups if one
cannot fit beside retained sample/medoid data. Float32 streaming remains
Float32 through sample, medoid, and assignment payloads. The cap governs series
decoding/materialisation rather than total process RSS.

The streamed route keeps a settings-only `Problem` and does not build a parent
distance matrix. It writes the labels and medoids; dense distance-matrix and
silhouette CSVs are omitted. For the same seed and settings, those two files are
byte-identical to the resident route's.

---

## Arrow IPC (Feather v2)

Arrow IPC (`.arrow` / `.ipc` / `.feather`) is **read in place**, in every build and language, by the C++ reader (the vendored nanoarrow; no Arrow C++ or pyarrow): the file is memory-mapped (in a build without llfio, read once into memory), and each series is a view of its bytes, never copied. A record batch whose buffers cannot be viewed in place is decoded instead, the batches in parallel, into memory the reader holds: compressed (LZ4 or ZSTD; `pyarrow.feather.write_feather` and pandas' `to_feather` compress with LZ4 unless given `compression="uncompressed"`), big-endian, or with a buffer not aligned to its values. A compressed file decodes one batch per core, so it reads fastest written in many batches; an uncompressed one is not decoded at all. A file whose batches declare more decoded bytes than the memory available is refused before any is decoded. `dtwc_cl -v` and the run report name which of these holds a file's series (`mapped`, `read into memory (no llfio)`, `decoded (lz4, 8 record batches)`, or `a copy as float32` for the other `--dtype`). Series that would be held in RAM (decoded, read without llfio, or copied to the other `--dtype`) and do not fit the `--ram-limit` data cap are streamed by non-full FastCLARA, a record batch at a time; a mapped file's series are views, which are not streamed ([Data formats and conversion](../../guides/data-formats/)). Preferred for repeated clustering runs on the same dataset.

CLI:

```bash
dtwc_cl -i data.arrow -k 10
```

C++:

```cpp
problem.set_data(dtwc::read_data("data.arrow"));
```

Python and MATLAB read it with the same C++ reader, the same columns and names:

```python
data = dtwcpp.load("data.arrow").as_data()
```

```matlab
ds = dtwc.load('data.arrow');
[series, names] = ds.as_series();
```

**Schema:** a `data` column of `List` or `LargeList` (more than 2 billion values) of `Float32`/`Float64` holds one series per row, across every record batch; an optional `name` column of `Utf8` or `LargeUtf8` (Polars' default) names the series (without one, or for a null name, a series is `series_<i>`), and a `name` column of any other type is an error. The schema metadata `ndim` gives the features per time step (default 1). A null series or value is an error, and so is a dictionary-encoded column. A Feather version 1 file is not Arrow IPC. Create Arrow IPC files with the `dtwc-convert` tool — see [Data formats and conversion](../../guides/data-formats/).

---

## Reading data directly

Series you have already read, with numpy, pandas, pyarrow or plain Python, go in
as they are. `dtwcpp.cluster`, `dtwcpp.DTWClustering` (`fit`, `predict`,
`transform`, `score`), `dtwcpp.load`, `dtwcpp.compute_distance_matrix` and
`Problem.set_data` take a 2-D array (one series per row), a list of 1-D arrays or
lists (series of any lengths), a pandas DataFrame (one series per row, named by
its index) and an Arrow array or stream (pyarrow, polars: one series per list
element, named as the Arrow reader names them); other inputs are named by their
ordinals. A masked entry of a NumPy masked array is read as NaN, that is, as a
missing value. Complex values are an error, never cast to their real part:

```python
import numpy as np
import dtwcpp

X = np.loadtxt("series.csv", delimiter=",")              # 2-D: one series per row
result = dtwcpp.cluster(X, k=3)
ragged = [np.array([0.0, 1.0, 2.0]), np.array([5.0, 6.0])]  # lengths may differ
labels = dtwcpp.DTWClustering(n_clusters=2).fit(ragged).labels_
# a pandas DataFrame: dtwcpp.cluster(df, k=3), series named by df.index

prob = dtwcpp.Problem("mine")
prob.set_data(X)                                           # names "0", "1", ...
```

MATLAB's `dtwc.cluster`, `dtwc.DTWClustering` (`fit`, `predict`, `transform`,
`score`), `dtwc.load`, `dtwc.compute_distance_matrix` and `Problem.set_data` take
a numeric matrix (one series per row) or a cell of numeric vectors (series of any
lengths), named by their ordinals; any other element is an error naming it:

```matlab
X = readmatrix('series.csv');                    % one series per row
result = dtwc.cluster(X, 3);
labels = dtwc.DTWClustering('NClusters', 2).fit_predict({[0 1 2], [5 6]});
```

If you are using DTW-C++ directly (e.g., as a library within your software), you might prefer to read data independently or use pre-generated data. DTW-C++ employs the `Data` class to encapsulate a `std::vector<std::vector<data_t>>` data object and `std::vector<std::string>` for their corresponding names. The following example code snippet demonstrates how to input data into a Problem object.

```cpp
// Your data generation routine:
std::vector<std::vector<double>> myData = generate_some_data();
std::vector<std::string> myNames = generate_some_names();
//-------------------------------

// Create a Problem object:
dtwc::Problem myProblem{"problem_name"};
auto myDataObject = dtwc::Data(std::move(myData), std::move(myNames));
myProblem.set_data(myDataObject);
/* Other settings */
```
