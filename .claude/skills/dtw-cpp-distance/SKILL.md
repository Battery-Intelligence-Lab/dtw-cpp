---
name: dtw-cpp-distance
description: Compute single-pair DTW distances, rectangular cdist matrices, N x N distance matrices, and Soft-DTW gradients using DTWC++ v2.0.
---

# DTWC++ Distance

Compute DTW distances and cross-collection matrices with the v2.0 `dtwcpp` Python API.

## Conventions (always state when comparing libraries)

- Default local cost is **L1** ($|x_i - y_j|$); Euclidean ($L_2$) and squared Euclidean ($\text{L2}^2$, without a final square root) are selected via `metric="euclidean"` or `metric="squared_euclidean"`.
- **Band rule:** integer half-width $|i - j| \le \text{band}$ (`-1` = unconstrained). If $0 \le \text{band} < |n - m|$, no warping path exists (`cdist` / `Problem` raise `InvalidInput`; `distance.dtw` returns `sys.float_info.max`).
- `dtaidistance`, `tslearn`, and `aeon` differ on local cost defaults, square-rooting, or diagonal-relative bands; convert conventions before comparing raw numbers.

## 1. Two-series distance (`dtwcpp.distance.dtw`)

```python
import dtwcpp as dc

d_std = dc.distance.dtw(x, y, variant="standard", band=-1, metric="l1")
d_wdtw = dc.distance.dtw(x, y, variant="wdtw", wdtw_g=0.05)
d_soft = dc.distance.dtw(x, y, variant="softdtw", sdtw_gamma=1.0)
d_miss = dc.distance.dtw(x, y, missing_strategy="arow")
```

Valid variants and parameters:
- `"standard"`, `"ddtw"`: `band`, `metric` (`"l1"`, `"euclidean"`, `"squared_euclidean"`).
- `"wdtw"`: `band`, `wdtw_g >= 0` (`0.05`).
- `"adtw"`: `band`, `adtw_penalty >= 0` (`1.0`).
- `"softdtw"`: `sdtw_gamma > 0` (`1.0`, band ignored).
- `"msm"`: `msm_c > 0` (`1.0`, band ignored).
- `"twe"`: `twe_nu > 0` (`0.001`), `twe_lambda > 0` (`1.0`, band ignored).
- `missing_strategy`: `"error"` (all variants), `"zero_cost"`, `"arow"`, `"interpolate"` (Standard DTW only).
- **Infeasible band:** When `0 <= band < |len(x) - len(y)|`, `dtwcpp.distance.dtw` returns `sys.float_info.max` (`DBL_MAX` / `realmax`), while `cdist` and `compute_distance_matrix` raise `InvalidInput`.

## 2. Rectangular `M x N` matrix (`dtwcpp.cdist`)

```python
D = dc.cdist(
    X,
    Y,  # omit or None for cdist(X, X)
    variant="standard",
    band=-1,
    metric="l1",
    matrix_dtype="float64",  # or "float32"
    device=None,             # "cpu", "gpu", "cpu+gpu", or default device()
    fallback=False,
)
```

Accepts `Dataset`, `Data`, file paths, 2-D arrays, lists of variable-length 1-D series, 3-D `(N, L, ndim)` arrays (pass `ndim=X.shape[2]`, e.g. `dc.cdist(X_3d, Y_3d, ndim=3)`), DataFrames, or Arrow arrays.

## 3. Symmetric `N x N` matrix (`dtwcpp.compute_distance_matrix`)

```python
D_sym = dc.compute_distance_matrix(X, band=-1, metric="l1", device="cpu", matrix_dtype="float64")
```

## 4. Differentiable Soft-DTW gradient

```python
G = dc.soft_dtw_gradient(x, y, gamma=1.0)  # d(Soft-DTW) / dx, same shape as x
```
