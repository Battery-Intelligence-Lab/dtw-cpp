---
name: dtw-cpp-cluster
description: Cluster time series end to end with DTWC++ v2.0 (Python dtwcpp or dtwc_cl CLI) including backend checks, method selection, scoring, and result export.
---

# DTWC++ Cluster

Drive end-to-end time-series clustering on the frozen v2.0 API (`dtwcpp` Tier-1 `device -> load -> cluster -> Result`, or `dtwc_cl` CLI). Treat `$ARGUMENTS` as input path/options.

## Step 1: Probe runtime capabilities

Before recommending GPU or exact MIP routes, check the active environment:

```python
import importlib.util, dtwcpp
print("OpenMP max_threads:", dtwcpp.openmp_max_threads(), dtwcpp.test.parallelisation())
print("HiGHS linked:", dtwcpp.HIGHS_AVAILABLE, "highspy:", importlib.util.find_spec("highspy") is not None)
print("GPU:", dtwcpp.gpu_available(), dtwcpp.gpu_info(), dtwcpp.test.gpu())
```

- `fallback=False` by default: requesting `gpu` or `cpu+gpu` without hardware raises `DeviceError` unless `fallback=True` (or `--fallback` in `dtwc_cl`) is explicitly set.
- `method="mip"` in wheels uses `highspy`; if missing, install/reinstall `dtwcpp` (which requires `highspy>=1.8`), or use `method="lrcore"` for an exact branch-and-bound optimum in C++.

## Step 2: Inspect data and pick method

1. Inspect shape, length distribution, NaN count, and `ndim`:
   - `dtwcpp.load(path, skip_rows=..., skip_cols=..., delimiter=..., dtype=..., ndim=...)`
   - CSV, TSV, TXT, folders, and Arrow IPC (`.arrow`, `.ipc`, `.feather`) are read by the C++ reader; Parquet uses `pyarrow`; HDF5 is supported via `dtwcpp.load_dataset_hdf5` (`h5py`).
   - If NaNs are present, choose `missing_strategy` (`"zero_cost"`, `"arow"`, or `"interpolate"`). Note non-Standard variants require `missing_strategy="error"`.
2. Choose `method` (default `"auto"` picks `pam` up to 5,000 series on CPU or any size on GPU/`cpu+gpu`, and `clara` above 5,000 or when the distance matrix exceeds `--ram-limit`):
   - `pam`: FasterPAM on full distance matrix.
   - `clara`: FastCLARA subsample PAM + single assignment pass; streams Arrow IPC (any build) under `ram_limit`; Parquet streams only in `dtwc_cl` or C++ built with `-DDTWC_ENABLE_ARROW=ON`.
   - `onebatch`: OneBatchPAM matrix-free batch objective.
   - `kmedoids`: Lloyd's $k$-medoids.
   - `mip` / `lrcore`: exact $p$-median solvers.
   - `tadpole`: density-peak pruning with upper/lower bounds.
   - `hierarchical`: agglomerative clustering (`linkage`: `"single"`, `"complete"`, `"average"`).
   - For centroid-averaging $k$-means instead of medoids, use `dtwcpp.barycenter_kmeans(prob, options)` via Tier-2 `Problem`.

## Step 3: Execute via Tier-1 Python API

```python
import dtwcpp as dc

data = dc.load("INPUT_PATH")
res = dc.cluster(
    data,
    k=K,
    method="auto",
    variant="standard",
    band=-1,
    metric="l1",
    missing_strategy="error",
    device="cpu",
    output="OUTPUT_DIR",
    seed=42,
    # no_report=True,  # pass to cluster() to suppress <name>_report.txt and Result.report
)
print(res.summary())
# Scores raise InvalidInput on an hpc or streamed result (silhouette / res.distance_matrix
# materialize an O(N^2) matrix on matrix-free methods: onebatch/clara/tadpole);
# davies_bouldin and silhouette are undefined for K = 1.
if res.device != "hpc":
    try:
        print("inertia:", res.score("inertia"))
        if K > 1:
            print("davies_bouldin:", res.score("davies_bouldin"))
            print("silhouette:", res.score("silhouette"))
    except dc.InvalidInput:
        pass
```

- `res.save("OUTPUT_DIR")` writes `<name>_labels.csv`, `<name>_medoids.csv`, `<name>_distance_matrix.csv` and `<name>_silhouettes.csv` (where matrix is filled / materialized and $k > 1$), and `<name>_report.txt` (unless `cluster(..., no_report=True)` was set).
- For huge out-of-core fills that need resume support, pass `checkpoint="CKPT_DIR"` and `checkpoint_interval=4096` (saves `<name>.dtwm`).
- For memory reduction, use `dtype="float32"` (series storage) and/or `matrix_dtype="float32"` (distance matrix).

## CLI alternative (`dtwc_cl`)

```bash
dtwc_cl -i INPUT_PATH -k K --method auto --variant standard --band -1 -o OUTPUT_DIR -v
```

For repeatable batch jobs, dump config with `--print-config` and run via `--config job.toml`. Never invent metrics or labels—execute and report observed values from stdout or `<name>_report.txt`.
