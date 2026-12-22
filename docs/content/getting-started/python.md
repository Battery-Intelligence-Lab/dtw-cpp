---
title: Python API
weight: 6
---

# Python API

The `dtwcpp` package provides fast DTW distance computation and time-series clustering from Python, backed by the C++ core library.

## Installation

Requires Python 3.9 or newer (`numpy >= 1.26`, `highspy >= 1.8`). Published wheels support Python 3.9–3.15+ using the `cp312-abi3` stable ABI for 3.12+ (and per-version wheels for 3.9–3.11).

```bash
pip install dtwcpp
```

Or using [uv](https://docs.astral.sh/uv/):

```bash
uv pip install dtwcpp
```

Exact MIP clustering (`method="mip"`) solves with highspy, which dtwcpp requires, so it is
installed with it (the wheel links no MIP solver; a highspy that cannot be imported makes
`method="mip"` raise `SolverError`, saying to reinstall dtwcpp).

For GPU support, build from source with CUDA enabled (there is no `cuda` extra; see [CUDA Setup](cuda-setup.md)):

```bash
pip install . --config-settings=cmake.define.DTWC_ENABLE_CUDA=ON
```

## Quick start

### Cluster a set of series

```python
import numpy as np
import dtwcpp

rng = np.random.default_rng(0)
series = [np.sin(np.linspace(0, 6, 100)) + 0.1 * rng.standard_normal(100) for _ in range(10)]
series += [np.linspace(0, 1, 100) + 0.1 * rng.standard_normal(100) for _ in range(10)]

result = dtwcpp.cluster(dtwcpp.load(series), k=2)
print(result.labels)               # cluster of each series, 0-based
print(result.medoids)              # index of each cluster's representative series, 0-based
print(result.score("silhouette"))
result.save("results")             # labels, medoids and the other result files
result.plot()                      # needs matplotlib: pip install "dtwcpp[plot]"
```

The default `method="auto"` suits most runs: FasterPAM up to 5,000 series on the CPU, FastCLARA above.
Choose `onebatch` or `clara` for large N, and `lrcore` or `mip` for a proven optimum on small N.

### DTW distance between two series

```python
import dtwcpp

x = [1.0, 2.0, 3.0, 4.0, 5.0]
y = [2.0, 4.0, 6.0, 3.0, 1.0]

d = dtwcpp.distance.dtw(x, y)
print(f"DTW distance: {d}")

# Banded DTW (Sakoe-Chiba constraint)
d_banded = dtwcpp.distance.dtw(x, y, band=2)
print(f"DTW distance (band=2): {d_banded}")

# Any variant, by the names dtwc_cl takes
d_soft = dtwcpp.distance.dtw(x, y, variant="softdtw", sdtw_gamma=1.0)
print(f"Soft-DTW distance: {d_soft}")
```

Both plain Python lists and NumPy arrays are accepted. Lists are automatically converted to `float64` arrays.

### Distance matrix

Compute the full pairwise DTW distance matrix for a collection of series:

```python
import numpy as np
import dtwcpp

series = [np.sin(np.linspace(0, 2 * np.pi, 100) + phase)
          for phase in np.linspace(0, np.pi, 20)]

D = dtwcpp.compute_distance_matrix(series, band=10)
print(f"Distance matrix shape: {D.shape}")  # (20, 20)
```

Parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `series` | `Dataset`, `Data`, 2-D/3-D array, list of 1-D arrays, DataFrame or Arrow array | required | Input time series |
| `band` | int | `-1` | Sakoe-Chiba band width (`-1` = full DTW) |
| `metric` | str | `"l1"` | `"l1"`, `"euclidean"` or `"squared_euclidean"` |
| `device` | str | `None` | `"cpu"`, `"gpu"`, `"gpu:N"` (`"cuda"` / `"cuda:N"` are aliases), `"cpu+gpu"`, `"cpu+gpu:N"` (CUDA only); `None` uses `dtwcpp.device()` |
| `matrix_dtype` | str | `"float64"` | `"float64"` or `"float32"`: the matrix's value type and the array's dtype; `"float32"` takes half the memory, each distance rounded to a float |
| `ndim` | int | `None` | Channels per timestep of multivariate series (`None`: a `Dataset`/`Data`'s own `ndim`, else 1) |
| `dtype` | str | `None` | The series' storage precision, `"float64"` or `"float32"` (`None`: a `Dataset`/`Data`'s own, else `"float64"`) |
| `fallback` | bool | `False` | A GPU `device` that cannot be honoured computes on the CPU, saying so on stderr, instead of raising `DeviceError` |

### Cross-collection distance matrix (`cdist`)

Compute the rectangular `(len(X), len(Y))` cross-collection matrix (omitting `Y` or passing `Y=None` computes `cdist(X, X)`):

```python
D_xy = dtwcpp.cdist(X, Y, band=10, metric="l1", matrix_dtype="float64", fallback=True)
```

Accepts all DTW variants (`variant`, `wdtw_g`, `adtw_penalty`, `sdtw_gamma`, `msm_c`, `twe_nu`, `twe_lambda`), missing-data strategies, `mv_mode`, `ndim`, `dtype`, `matrix_dtype`, `device`, `gpu_precision`, `gpu_share`, and `fallback`.

### Multivariate arrays and `Data`

For multivariate series (`ndim > 1`), `dtwcpp.load`, `Problem.set_data`, `dtwcpp.cdist`, and `dtwcpp.Data.from_numpy_3d` accept 3-D NumPy arrays of shape `(n_series, n_timesteps, ndim)` alongside interleaved 2-D arrays or ragged lists:

A 3-D array needs `ndim`, its last axis (`dtwcpp.load(X, ndim=X.shape[2])`); one with a
single channel needs none. A masked entry of a NumPy masked array is a missing value (NaN),
for `missing_strategy` to judge; only the `Data.from_numpy_*` constructors take the values
as they are and ignore a mask.

```python
X_3d = np.random.default_rng(0).normal(size=(10, 20, 3))
data = dtwcpp.Data.from_numpy_3d(X_3d, [f"s{i}" for i in range(10)], dtype="float64")
res = dtwcpp.cluster(dtwcpp.load(X_3d, ndim=3), k=2)

prob = dtwcpp.Problem("mv")
prob.set_data(X_3d, ndim=3, dtype="float64")
```

## DTWClustering class

`DTWClustering` provides an sklearn-compatible interface for k-medoids clustering with DTW distance. Its fit sets up
one `Problem` as `dtwcpp.cluster` does and clusters it in RAM, by `method="auto"` unless told otherwise
(FastPAM, Schubert & Rousseeuw, 2021, on a GPU and for up to 5,000 series on the CPU; FastCLARA above). `pam` and `kmedoids` make `n_init` seeded restarts on one distance matrix; the other methods run once.

```python
import numpy as np
import dtwcpp

rng = np.random.RandomState(42)
group_a = rng.randn(10, 50)
group_b = rng.randn(10, 50) + 5
group_c = rng.randn(10, 50) + 10
X = np.vstack([group_a, group_b, group_c])

clf = dtwcpp.DTWClustering(n_clusters=3, band=10)
labels = clf.fit_predict(X)

print(f"Labels:         {labels}")
print(f"Inertia:        {clf.inertia_:.2f}")
print(f"Medoid indices: {clf.medoid_indices_}")
print(f"Iterations:     {clf.n_iter_}")
```

### Constructor parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_clusters` | int | `3` | Number of clusters |
| `method` | str | `"auto"` | Any `dtwcpp.cluster` method; with `metric="precomputed"`, `auto` (which then runs `pam`) or one that reads the matrix (`pam`, `kmedoids`, `mip`, `lrcore`, `hierarchical`). A method's own settings, such as `dc`, `linkage` or `sample_size`, stay at their defaults here; `cluster()` takes them |
| `variant` | str | `"standard"` | DTW variant: `"standard"`, `"ddtw"`, `"wdtw"`, `"adtw"`, `"softdtw"` (gamma 1), `"msm"`, `"twe"` |
| `band` | int | `-1` | Sakoe-Chiba band width (`-1` = full DTW) |
| `max_iter` | int | `100` | Maximum iterations of the method (at least 1) |
| `n_init` | int | `1` | Seeded restarts `random_state + i` of `pam` and `kmedoids`, the best kept (at least 1); other methods run once |
| `wdtw_g` | float | `0.05` | WDTW logistic weight steepness (only for `variant="wdtw"`) |
| `adtw_penalty` | float | `1.0` | ADTW non-diagonal step penalty (only for `variant="adtw"`) |
| `sdtw_gamma` | float | `1.0` | Soft-DTW smoothing parameter (only for `variant="softdtw"`) |
| `msm_c` | float | `1.0` | MSM split/merge cost (only for `variant="msm"`) |
| `twe_nu` | float | `0.001` | TWE stiffness (only for `variant="twe"`) |
| `twe_lambda` | float | `1.0` | TWE edit penalty (only for `variant="twe"`) |
| `mv_mode` | str | `"dependent"` | Multivariate mode: `"dependent"` or `"independent"` |
| `missing_strategy` | str | `"error"` | NaN handling: `"error"`, `"zero_cost"`, `"arow"`, `"interpolate"` |
| `metric` | str | `"l1"` | Pointwise metric: `"l1"`, `"euclidean"` or `"squared_euclidean"`; `"precomputed"`: `X` is an N x N distance matrix for `fit`, M x N for `predict`/`transform`/`score` |
| `batch_size` | int | `-1` | OneBatchPAM's batch size (`-1`: automatic) |
| `random_state` | int | `None` | The seed; `None` is `dtwcpp.DEFAULT_RANDOM_SEED` (42) |
| `device` | str | `None` | Local `"cpu"`/`"gpu"`/`"cuda:N"`/`"cpu+gpu"`, or whole-job `"hpc"` offload |
| `fallback` | bool | `False` | A GPU `device` that cannot be honoured computes on the CPU, saying so on stderr, instead of raising `DeviceError` (`InvalidInput` with `"hpc"`) |
| `dtype` | str | `None` | The series' storage precision: `"float64"` or `"float32"` (`None`: a `Dataset`/`Data`'s own, else `"float64"`) |
| `matrix_dtype` | str | `"float64"` | The distance matrix's storage precision: `"float64"` or `"float32"` |

The estimator validates the complete distance contract before computing.
Euclidean and squared Euclidean costs are available for Standard DTW and DDTW, and the
missing-data strategies and independent mode honour the metric; WDTW, ADTW,
Soft-DTW, MSM and TWE compute an L1 cost and refuse another metric. Non-error
missing handling requires Standard DTW, and independent multivariate mode
requires Standard DTW with `missing_strategy="error"`. Local CUDA and
Metal execution support univariate Standard DTW with `missing_strategy="error"`
and any of the three metrics. `fit()` and `predict()` use the same validated recurrence and parameters.

### Methods

- **`fit(X)`** -- Fit clustering on `X`: a 2-D array, a list of 1-D arrays (any lengths), a pandas DataFrame or an Arrow array, one series per row, or a `Dataset` or `Data` (the way to give `ndim` > 1). Returns `self`.
- **`predict(X)`** -- Assign each series in `X` to the nearest medoid.
- **`transform(X)`** -- Distances from each series in `X` to each medoid.
- **`fit_predict(X)`** -- Fit and return cluster labels.
- **`score(X)`** -- Negative total distance of `X` to its nearest medoids (for sklearn grid search); nothing is refitted.

### Attributes (set after `fit`)

- `labels_` -- cluster labels (ndarray of shape `(n_samples,)`)
- `medoid_indices_` -- indices of medoid series
- `cluster_centers_` -- list of medoid time-series arrays
- `inertia_` -- total within-cluster cost
- `n_iter_` -- number of iterations of the method (FastPAM's SWAP iterations under `pam`)

### Predict on new data

```python
new_series = rng.randn(3, 50) + 5  # should match group_b
predicted = clf.predict(new_series)
print(f"Predicted labels: {predicted}")
```

## DTW functions

`dtwcpp.distance.dtw(x, y, ...)` computes every variant. Its settings are named as
the `dtwc_cl` keys, and C++ reads and checks them: an unknown variant, metric or
strategy name, a parameter outside its domain or a combination no kernel implements
raises `InvalidInput`; a keyword that is no setting is Python's `TypeError`.
Lists and NumPy arrays are accepted.

```python
d = dtwcpp.distance.dtw(x, y, band=-1, metric="l1")                   # Standard DTW
d = dtwcpp.distance.dtw(x, y, variant="ddtw")                         # Derivative DTW
d = dtwcpp.distance.dtw(x, y, variant="wdtw", wdtw_g=0.05)            # Weighted DTW
d = dtwcpp.distance.dtw(x, y, variant="adtw", adtw_penalty=1.0)       # Amerced DTW
d = dtwcpp.distance.dtw(x, y, variant="softdtw", sdtw_gamma=1.0)      # Soft-DTW
d = dtwcpp.distance.dtw(x, y, variant="msm", msm_c=1.0)               # Move-Split-Merge
d = dtwcpp.distance.dtw(x, y, variant="twe", twe_nu=0.001, twe_lambda=1.0)  # Time Warp Edit
```

`metric` is `"l1"`, `"euclidean"` or `"squared_euclidean"` for Standard DTW and DDTW; the other
variants compute an L1 cost and refuse another metric. To differentiate Soft-DTW with respect to the first series, call `dtwcpp.soft_dtw_gradient(x, y, gamma=1.0)`:

```python
grad = dtwcpp.soft_dtw_gradient(x, y, gamma=1.0)
```

### DTW with missing data

Under a missing-data strategy (Standard DTW) NaN is a missing value:

```python
x_missing = [1.0, float('nan'), 3.0, 4.0, 5.0]
d = dtwcpp.distance.dtw(x_missing, y, missing_strategy="zero_cost")    # NaN pairs cost 0
d = dtwcpp.distance.dtw(x_missing, y, missing_strategy="arow")         # DTW-AROW: a gap is not stretched
d = dtwcpp.distance.dtw(x_missing, y, missing_strategy="interpolate")  # gaps filled linearly
```

## Clustering functions

### FastPAM

```python
import dtwcpp

prob = dtwcpp.Problem("my_clustering")
prob.set_data(series)
prob.band = 10
prob.set_n_clusters(3)

result = dtwcpp.fast_pam(prob, n_clusters=3, max_iter=100)
print(result.labels, result.medoid_indices, result.total_cost)
```

### FastCLARA

Scalable subsampling-based clustering:

```python
from dtwcpp import fast_clara

result = fast_clara(prob, n_clusters=3, sample_size=-1, n_samples=5, seed=42)
```

### OneBatchPAM, LR-core, and TADPole

```python
# O(Nm) fixed-batch k-medoids (batch_size=-1 chooses logarithmic batch size)
res_obp = dtwcpp.one_batch_pam(prob, n_clusters=3, batch_size=-1, max_iter=100, seed=42)

# Exact y-space branch-and-bound without MIP solver dependencies
prob.set_n_clusters(3)
prob.set_method(dtwcpp.Method.LRCore)
res_lr = prob.cluster()

# Admissible LB_Kim / LB_Keogh density-peaks clustering via Tier 1
# (dc, the cutoff distance, is automatic; a value of your own is in the units of the distances)
res_tad = dtwcpp.cluster(series, 3, method="tadpole")
```

### DTW barycentres and barycentre k-means

Compute sequence-valued average shapes (Standard, unbanded squared-L2 DTW) or cluster using barycentric centroids (`BarycenterMethod.SSG`, `DBA`, or `SoftDTW`):

```python
prob.band = -1  # barycentres are unbanded
bopts = dtwcpp.BarycenterOptions()
bopts.method = dtwcpp.BarycenterMethod.SSG
bary = dtwcpp.dtw_barycenter(prob, [0, 1, 2], target_length=len(series[0]), options=bopts)

kopts = dtwcpp.BarycenterClusteringOptions()
kopts.n_clusters = 3
kopts.barycenter.max_iter = 20
bres = dtwcpp.barycenter_kmeans(prob, kopts)
```

### Hierarchical clustering

Build a dendrogram, then cut it at the desired number of clusters:

```python
from dtwcpp import build_dendrogram, cut_dendrogram, HierarchicalOptions, Linkage

hier_opts = HierarchicalOptions()
hier_opts.linkage = Linkage.Average  # Single, Complete, or Average

dend = build_dendrogram(prob, hier_opts)
result = cut_dendrogram(dend, prob, k=3)
```

## Threading

A `Problem` instance must not be used concurrently from multiple Python
threads. The GIL is released during C++ work so that other threads can run, but
two threads calling methods on the same `Problem` race on its lazily-filled
distance cache. Use one `Problem` per thread, or call `fill_distance_matrix()`
first and only read afterwards.

`OMP_NUM_THREADS` sets the number of threads a computation uses. Ctrl-C takes effect only when a computation ends.
With a method that builds the distance matrix (`pam`, `kmedoids`, `hierarchical`, `mip`, `lrcore`, and `auto` where it
runs `pam`), give a long run `checkpoint=` and `checkpoint_interval=`: if you have to stop the process, the same call
resumes the matrix from its last save ([Checkpointing](../checkpointing/)).

## Quality scores

Scoring functions operate on a `Problem` object that has been clustered. `davies_bouldin(prob)` and `inertia(prob)` run **matrix-free** when no full distance matrix is stored; `silhouette(prob)`, `dunn(prob)`, and `calinski_harabasz(prob)` fill the distance matrix on demand.

```python
from dtwcpp import (
    silhouette,
    davies_bouldin,
    dunn,
    inertia,
    calinski_harabasz,
    adjusted_rand,
    normalized_mutual_info,
)

sil = silhouette(prob)                   # per-point silhouette values
dbi = davies_bouldin(prob)               # lower is better
di  = dunn(prob)                         # higher is better
ine = inertia(prob)                      # total within-cluster cost
chi = calinski_harabasz(prob)            # higher is better

# External validation (requires ground-truth labels)
ari = adjusted_rand(labels_true, labels_pred)
nmi = normalized_mutual_info(labels_true, labels_pred)
```

## GPU acceleration

If DTWC++ was built with a GPU backend (CUDA on NVIDIA, Metal on macOS), GPU-accelerated
distance matrix computation is available.

### Check availability

```python
print(dtwcpp.gpu_available())  # True if this build's backend finds a GPU
print(dtwcpp.gpu_info())       # e.g. "CUDA: <device name and properties>", or why there is none
```

`dtwcpp.test.gpu()` runs a small distance matrix on the GPU and checks it against the CPU. It
returns a dict with `available`, `backend`, `device_name`, `validated`, `pass` and
`reason`, and `hybrid` and `hybrid_reason`: whether device `"cpu+gpu"` can run here (a CUDA
build with a device) and, if not, why.

### Use GPU for distance matrix

Pass `device="cuda"` to `compute_distance_matrix` or `DTWClustering`:

```python
# Direct distance matrix computation on GPU
D = dtwcpp.compute_distance_matrix(series, band=10, device="cuda")

# Multi-GPU: select a specific device
D = dtwcpp.compute_distance_matrix(series, band=10, device="cuda:1")

# Clustering with GPU-accelerated distance matrix
clf = dtwcpp.DTWClustering(n_clusters=3, band=10, device="cuda")
labels = clf.fit_predict(X)
```

`cuda` / `cuda:N` are aliases of `gpu` / `gpu:N` (selecting CUDA where built, else Metal on macOS); if no GPU is available, `dtwcpp.DeviceError` is raised, and the request is not run on the CPU unless the call says `fallback=True`. GPU execution supports univariate Standard DTW with `missing_strategy="error"` (`l1`, `euclidean` or `squared_euclidean`); other variants and missing-data recurrences require CPU computation.

`fallback=True` (in `cluster`, `cdist`, `DTWClustering` and `Problem`) makes the device a wish: a GPU request that cannot be honoured
(no GPU backend or device, a variant, missing-data strategy, precision or number of features the kernels lack, a method with
no GPU path) computes on the CPU instead of raising `DeviceError`, with one line on stderr (`[dtwc] <device> requested: <reason>;
running on cpu (fallback)`, the device asked for) and the run report saying why, and `Result.device` is `"cpu"`. It belongs to the call, not to
`dtwcpp.device(...)`; a failure once the GPU has begun is a `DeviceError` either way, and `device="hpc"` with it is `InvalidInput`.
`prob.set_device("gpu", fallback=True)` or `Problem("p", device="gpu", fallback=True)` keeps the request and settles it where
each fill or method starts ([Devices](../../guides/devices/)):

```python
res = dtwcpp.cluster(series, 3, device="gpu", fallback=True)      # the GPU where there is one, else the CPU
print(res.device)                                                   # "gpu" or "cpu"
```

`device="cpu+gpu"` (a CUDA build) uses the CPU's threads and the GPU together: it fills the
distance matrix of `pam`, `kmedoids`, `mip`, `lrcore`, `hierarchical` and of `clara` on a
sample of every series on both, and splits FastCLARA's assignment pass between them.
`dtwcpp.device("cpu+gpu")`, `Problem(device="cpu+gpu")` and `cluster(..., device="cpu+gpu")`
raise `dtwcpp.DeviceError`, in C++'s words, on a build without CUDA; `onebatch`, `tadpole` and
a run that streams its series raise it too. `gpu_share` splits the work (`-1`, the default,
measures the share; a value in [0, 1] forces it so a run repeats; the run report,
`Result.report`, prints the share a run used; anything else, or a forced share on another
device, raises `dtwcpp.InvalidInput`; [Devices](../../guides/devices/) gives the rule):

```python
res = dtwcpp.cluster(series, 3, method="pam", device="cpu+gpu", gpu_share=0.5, verbose=True)
prob = dtwcpp.Problem("mine", device="cpu+gpu")
prob.set_gpu_share(0.5)            # beside prob.set_gpu_precision(...)
```

A `Problem` takes the device once and does not follow the process-wide
`dtwcpp.device()`; it reads the name with the same C++ grammar as `dtwcpp.device()`
and the per-call `device=` arguments above. `hpc` is a `cluster()` / `DTWClustering`
option, not a `Problem` device (`DeviceError`):

```python
prob = dtwcpp.Problem("my_clustering", device="gpu")   # CUDA, else Metal
prob.set_data(series)
prob.fill_distance_matrix()        # on the GPU
prob.set_device("cpu")             # back to the CPU
```

Unsupported settings on a GPU `Problem` (e.g. `prob.set_variant(dtwcpp.DTWVariant.WDTW)`) raise `dtwcpp.DeviceError` naming the setting when distances are computed; they run on the CPU instead only on a `Problem` given `fallback=True`.

## I/O utilities

The `dtwcpp.io` module provides functions for saving and loading time-series datasets.

### CSV (always available)

```python
from dtwcpp import save_dataset_csv, load_dataset_csv

# Save: each row is one series, columns are time steps
values = np.random.default_rng(0).normal(size=(3, 50))
save_dataset_csv(values, "timeseries.csv", names=["s0", "s1", "s2"])

# Load: returns (data, names)
values, names = load_dataset_csv("timeseries.csv")
```

In all three writers `names` holds one name per series.

With `names`, the first line is a header with every field quoted, which `load_dataset_csv` reads back as the names;
`dtwcpp.load` and `dtwc_cl` read such a file only with `skip_rows=1` (`--skip-rows 1`), and then number the series
instead of naming them. `load_dataset_csv` takes line 1 for a header if it holds a double quote or no number, and
for a series if every field is a number; it refuses a mixed line. Numeric column names that another tool wrote
without quotes therefore read as a series. The files are UTF-8.

### HDF5 (requires h5py)

HDF5 provides gzip-compressed storage and can also store the distance matrix and metadata.

```python
from dtwcpp import save_dataset_hdf5, load_dataset_hdf5

save_dataset_hdf5(
    values, "timeseries.h5",
    names=["s0", "s1", "s2"],
    distance_matrix=dtwcpp.compute_distance_matrix(values),
    metadata={"band": 10, "variant": "standard"},
)

result = load_dataset_hdf5("timeseries.h5")
# result["series"], result["names"], result["distmat"], result["metadata"]
```

Install the dependency: `pip install "dtwcpp[hdf5]"`

### Parquet (requires pyarrow)

Parquet provides Snappy-compressed columnar storage:

```python
from dtwcpp import save_dataset_parquet, load_dataset_parquet

save_dataset_parquet(values, "timeseries.parquet", names=["s0", "s1", "s2"])
values, names = load_dataset_parquet("timeseries.parquet")
```

The names go in a `name` string column beside `t0, t1, ...` (ragged series, and series of one value, go in a
`sequence` list column), so `dtwcpp.load` reads them too.

Install the dependency: `pip install "dtwcpp[parquet]"`

## Checkpointing

For long-running computations, save and resume distance-matrix state:

```python
from dtwcpp import save_checkpoint, load_checkpoint, CheckpointOptions

# Save current state
save_checkpoint(prob, "./checkpoints")

# Resume later
loaded = load_checkpoint(prob, "./checkpoints")
if loaded:
    print("Resumed from checkpoint")
```

See [Checkpointing](../checkpointing/) for full details. Note that `method="onebatch"` is matrix-free and never populates the pairwise distance matrix, so `checkpoint=...` does not write a `.dtwm` file for `onebatch`.

## Converting datasets (`dtwc-convert`)

The package installs `dtwc-convert` to convert Parquet, CSV/TSV (including variable-length rows), or HDF5 inputs into zero-copy Arrow IPC. Writing Arrow IPC needs pyarrow
(`pip install "dtwcpp[parquet]"`):

```bash
dtwc-convert input.csv -o output.arrow --skip-rows 1 --skip-cols 1 --delimiter ";"
dtwc-convert input.parquet -o output.arrow --ndim 2 --name-column series_id
```

## Utility functions

```python
# Derivative transform and z-normalization expect one 1-D series at a time
transformed = [dtwcpp.derivative_transform(s) for s in series]
normalized = [dtwcpp.z_normalize(s) for s in series]
```

