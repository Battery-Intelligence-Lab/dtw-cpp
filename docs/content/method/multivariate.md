---
title: Multivariate Time Series
weight: 8
---

# Multivariate Time Series

DTW-C++ supports multi-dimensional (multivariate) time series, where each timestep has $D$ features. This is common in sensor fusion, motion capture, multi-channel physiological signals, and other domains where multiple measurements are recorded simultaneously.

## Data Layout

Multivariate series use an **interleaved** (row-major) memory layout. For a series with $n$ timesteps and $D$ dimensions, the flat buffer contains $n \times D$ elements:

```
[x1_dim1, x1_dim2, ..., x1_dimD, x2_dim1, x2_dim2, ..., x2_dimD, ...]
```

The value at timestep $t$ and dimension $d$ is at index $t \times D + d$.

### Data struct

The `Data` struct stores multivariate series via its `ndim` field:

```cpp
dtwc::Data data;
data.ndim = 3;  // 3-dimensional time series

// Each series in p_vec has flat_size = n_timesteps * ndim elements
data.p_vec.push_back({1.0, 2.0, 3.0,   // timestep 0: [1, 2, 3]
                      4.0, 5.0, 6.0,   // timestep 1: [4, 5, 6]
                      7.0, 8.0, 9.0}); // timestep 2: [7, 8, 9]
data.p_names.push_back("series_0");

data.validate_ndim();  // ensures all series sizes are divisible by ndim
```

The `series_length(i)` method returns the number of timesteps (not the flat size):

```cpp
size_t n_steps = data.series_length(0);  // 3 (not 9)
```

---

## Modes and implemented routes

`DTWVariantParams::mv_mode` selects one of two meanings ([Shokoohi-Yekta et al., 2017](https://doi.org/10.1007/s10618-016-0455-0)):

- `MVMode::Dependent` (the default) uses one warping path shared by all
  channels. Each cell combines the channel costs.
- `MVMode::Independent` computes a separate univariate DTW for each channel
  and sums the results. The `Problem` route supports this mode only for
  Standard DTW with `MissingStrategy::Error`.

For the same band, $\mathrm{DTW_I} \le \mathrm{DTW_D}$ follows for additive
L1 and squared-L2 channel costs because each independent channel can choose its
own path. That ordering does not extend to Euclidean `MetricType::L2`, whose
square root couples the channel costs. Independent mode runs a univariate DTW on
each channel, where `MetricType::L2` is L1, so under it L2 and L1 give the same
distance.

The current channel-aware routes are:

| Configuration | Implemented route |
|---------------|-------------------|
| Standard, dependent | `dtwBanded_mv` |
| Standard, independent | `dtw_independent_mv` |
| DDTW, dependent | per-channel derivative transform followed by Standard multivariate DTW |
| WDTW, dependent | `wdtwBanded_mv` |
| ADTW, dependent | `adtwBanded_mv` |
| ZeroCost missing data, dependent | `dtwMissing_banded_mv` |
| AROW missing data, dependent | the multivariate AROW cost in the `Problem` resolver |

MSM, TWE, Soft-DTW and the Interpolate missing strategy have no channel-aware
multivariate route and raise `InvalidInput` for `ndim > 1`, as does AROW with the
Euclidean `MetricType::L2`.

### Direct C++ calls

The direct functions take interleaved pointers plus explicit timestep counts:

```cpp
#include <warping.hpp>
#include <warping_adtw.hpp>
#include <warping_missing.hpp>
#include <warping_wdtw.hpp>

double standard = dtwc::dtwBanded_mv(
    x_ptr, nx_steps, y_ptr, ny_steps, ndim, band);
double weighted = dtwc::wdtwBanded_mv(
    x_ptr, nx_steps, y_ptr, ny_steps, ndim, band, /*g=*/0.05);
double amerced = dtwc::adtwBanded_mv(
    x_ptr, nx_steps, y_ptr, ny_steps, ndim, band, /*penalty=*/0.1);
double zero_cost_missing = dtwc::dtwMissing_banded_mv(
    x_ptr, nx_steps, y_ptr, ny_steps, ndim, band);
```

DDTW applies `derivative_transform_mv_inplace` to the interleaved series and
then calls Standard multivariate DTW. When `ndim == 1`, the `_mv` wrappers
delegate to their scalar implementations.

## Multivariate point costs

The Standard wrappers select these cost functors from `core/dtw_cost.hpp`:

| Functor | Pointwise formula |
|---------|-------------------|
| `core::SpanMVL1Cost` | $\sum_d \lvert a_d-b_d\rvert$ |
| `core::SpanMVSquaredL2Cost` | $\sum_d (a_d-b_d)^2$ |
| `core::SpanMVL2Cost` | $\sqrt{\sum_d (a_d-b_d)^2}$ |

The Euclidean implementation (`MetricType::L2`, `--metric euclidean`) is
`SpanMVL2Cost`.
The missing-data wrappers use `SpanMVNanAwareL1Cost`,
`SpanMVNanAwareSquaredL2Cost`, and `SpanMVNanAwareL2Cost`, which skip the
channels where either value is NaN.

## `Problem` dispatch

`Problem` validates `Data::ndim` and routes supported combinations:

```cpp
// Named, so that the Float64 constructor is chosen over the Float32 one.
std::vector<std::vector<double>> series{
    {1.0, 2.0, 3.0, 4.0, 5.0, 6.0},
    {1.1, 2.1, 3.1, 4.1, 5.1, 6.1},
    {8.0, 7.0, 6.0, 5.0, 4.0, 3.0},
    {8.2, 7.1, 6.2, 5.1, 4.2, 3.1}};
dtwc::Data data(std::move(series), {"a", "b", "c", "d"}, 3);

dtwc::Problem prob("multivariate");
prob.set_data(std::move(data));
prob.set_n_clusters(2);
prob.cluster();
```

To request independent mode, copy `prob.variant_params()`, set its `mv_mode` to
`MVMode::Independent`, and pass it to `prob.set_variant(...)`.

### Tier-1 C++ (`dtwc::load` + `dtwc::cluster`)

```cpp
#include <api.hpp>

dtwc::Dataset::series_type series{
    {1.0, 2.0, 3.0, 4.0, 5.0, 6.0},
    {1.1, 2.1, 3.1, 4.1, 5.1, 6.1},
    {8.0, 7.0, 6.0, 5.0, 4.0, 3.0},
    {8.2, 7.1, 6.2, 5.1, 4.2, 3.1}};
auto ds = dtwc::load(std::move(series), /*skip_cols=*/0, /*skip_rows=*/0,
                     /*delimiter=*/0, /*name=*/"mv",
                     dtwc::core::Precision::Float64, /*ndim=*/3);
auto res = dtwc::cluster(std::move(ds), /*k=*/2);
```

## Python API

In Tier 1 (`dtwcpp.load` + `dtwcpp.cluster`), pass `ndim=3` with either an interleaved 2-D array / list of 1-D series or a 3-D `(N, L, ndim)` NumPy array:

```python
import numpy as np
import dtwcpp

# 3-D NumPy array (N=4, L=6 timesteps, ndim=3 channels)
X_3d = np.random.default_rng(42).normal(size=(4, 6, 3))
ds = dtwcpp.load(X_3d, ndim=3)
res = dtwcpp.cluster(ds, k=2)
```

For Tier 2 (`Problem`), `Data` carries `ndim`; passing raw vectors to `Problem.set_data(series, names)` reads them with `ndim=1` unless `ndim` is given, and a `Data` or `Dataset` (from `load`) keeps its own `ndim`: `prob.set_data(data)`.

```python
import dtwcpp

series = [
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [1.1, 2.1, 3.1, 4.1, 5.1, 6.1],
    [8.0, 7.0, 6.0, 5.0, 4.0, 3.0],
    [8.2, 7.1, 6.2, 5.1, 4.2, 3.1],
]
data = dtwcpp.Data(series, ["a", "b", "c", "d"], 3)
data.validate_ndim()

prob = dtwcpp.Problem("multivariate")
prob.set_data(data)
prob.set_n_clusters(2)
result = dtwcpp.fast_pam(prob, n_clusters=2)

n_steps = data.series_length(0)  # 2, because each timestep has 3 channels
```

## MATLAB API

```matlab
% Interleaved N x (L * 3) matrix or cell array of interleaved vectors
ds = dtwc.load(X, 'Ndim', 3);
res = dtwc.cluster(ds, 2);
```
