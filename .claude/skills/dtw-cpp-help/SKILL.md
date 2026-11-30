---
name: dtw-cpp-help
description: Concise reference for DTWC++ v2.0 DTW variants, clustering methods, barycentres, missing-data strategies, precision options, and devices.
---

# DTWC++ Reference

Read-only quick reference for DTWC++ v2.0 (`dtwcpp` in Python, `+dtwc` in MATLAB, `dtwc::` in C++20, and `dtwc_cl`).

## 1. DTW Variants (`--variant` / `variant=`)

| Variant | Key Parameters | Band? | Local Metrics |
|---|---|---|---|
| `standard` | `band` (`-1`) | Yes | `l1`, `euclidean`, `squared_euclidean` |
| `ddtw` | `band` (`-1`) | Yes | `l1`, `euclidean`, `squared_euclidean` |
| `wdtw` | `band` (`-1`), `wdtw_g` (`0.05`) | Yes | `l1` |
| `adtw` | `band` (`-1`), `adtw_penalty` (`1.0`) | Yes | `l1` |
| `softdtw` | `sdtw_gamma` (`1.0`) | No (ignored) | `l1` (clusters use Soft-DTW divergence) |
| `msm` | `msm_c` (`1.0`) | No (ignored) | `l1` |
| `twe` | `twe_nu` (`0.001`), `twe_lambda` (`1.0`) | No (ignored) | `l1` |

## 2. Clustering Methods (`--method` / `method=`) & Barycentres

| Method | Matrix Built? | Notes |
|---|---|---|
| `auto` | Depends | `pam` for $N \le 5000$ (CPU) or any $N$ on GPU/`cpu+gpu`, `clara` above 5000 or when matrix exceeds `--ram-limit` |
| `pam` | Yes | FasterPAM eager-swap $k$-medoids |
| `clara` | Samples only | FastCLARA subsamples + single parallel/GPU assignment pass; streams Arrow IPC (any build) under `--ram-limit`; Parquet streams only in `dtwc_cl` or C++ built with `-DDTWC_ENABLE_ARROW=ON` |
| `onebatch` | No | OneBatchPAM fixed-batch $k$-medoids (CPU) |
| `kmedoids` | Yes | Lloyd's alternating $k$-medoids |
| `mip` | Yes | Exact $p$-median MIP via HiGHS (`highspy` in wheels) or Gurobi (`-DDTWC_ENABLE_GUROBI=ON`) |
| `lrcore` | Yes | Exact Lagrangian branch-and-bound $p$-median (no external solver required) |
| `tadpole` | Sparse cache | Admissible pruning; requires complete matrix if `--dist-matrix` is supplied (no `--checkpoint`) |
| `hierarchical` | Yes | Agglomerative (`--linkage`: `single`, `complete`, `average`) |
| Barycentres (Tier-2) | No | `dtw_barycenter` & `barycenter_kmeans` (`SSG`, `DBA`, `SoftDTW`) |

## 3. Missing Data, Multivariate, Precision & Devices

- **Missing data (`--missing-strategy`):** `error` (rejects NaN), `zero_cost`, `arow`, `interpolate` (Standard DTW only). All strategies reject $\pm\infty$.
- **Multivariate (`ndim > 1`, `--mv-mode`):** `dependent` (aligned channels across one path) or `independent` (sum of per-channel DTWs).
- **Precision:** `--dtype float32` (storage/recurrence in FP32) and `--matrix-dtype float32` (halves distance matrix bytes with double-precision accumulations).
- **Devices (`--device`):** `cpu`, `gpu` / `cuda` (CUDA sm $\ge 8.0$ or Apple Metal), `cpu+gpu` (CUDA hybrid matrix fill & CLARA pass, `--gpu-share`), and Python `hpc` / `hpc:gpu` (SLURM `job.toml`). Pass `--fallback` (`fallback=True`) to fall back explicitly to CPU with a warning.

See [Tier-1 API](../../../docs/content/api/tier-1.md), [Tier-2 API](../../../docs/content/api/tier-2.md), [CLI reference](../../../docs/content/getting-started/cli.md), and [Migration from v1.0.0](../../../docs/content/guides/migration.md).
