---
title: Missing Data
weight: 7
---

# Missing Data

DTW-C++ supports time series with missing values, represented as NaN. Missing data is common in real-world sensor recordings, medical time series, and IoT data streams. The library provides multiple strategies for handling NaN values during DTW computation.

## Missing Strategy

The handling of NaN values is controlled by the `MissingStrategy` enum (defined in `core/dtw_options.hpp`):

| Strategy | Behavior | Use case |
|----------|----------|----------|
| `Error` | Throws a `std::runtime_error` if NaN is encountered (default); the distance functions throw its subclass `InvalidInput`, naming the series and position | Strict mode; data should be clean |
| `ZeroCost` | NaN pairs contribute zero cost to the warping path | Tolerant alignment through gaps |
| `AROW` | DTW-AROW: a gap is matched one to one, and the distance is scaled up for the missing samples | Gaps that must not be stretched for free |
| `Interpolate` | Linear interpolation preprocessing, then standard DTW | Smooth gap filling before comparison |

NaN is the only missing-value marker; ±inf never is. A matrix, a clustering and `cdist` refuse a series with no observed value (every value NaN; for `AROW`, a NaN in every time step) under every strategy, naming it: it has no distance to any other. The checked entry points — `dtwc::distance::*` (including `distance::missing` and `distance::arow`), Python's `dtwcpp.distance.dtw` and MATLAB's `dtwc.distance.dtw` — reject ±inf under every strategy, raising `InvalidInput` naming the series and the 0-based position, for example `distance::missing: x[2] is +inf`. The `dtwMissing_*` and `dtwAROW_*` wrappers below are the unchecked per-pair layer (see [DTW](../dtw/)): pass them finite values and NaN only.

## ZeroCost DTW

**Reference:** Yurtman, Soenen, Meert & Blockeel, "Estimating Dynamic Time Warping Distance Between Time Series with Missing Data," *ECML PKDD 2023*, LNCS 14173, 221–237 ([DOI](https://doi.org/10.1007/978-3-031-43424-2_14)).

When either $x[i]$ or $y[j]$ is NaN, the pointwise cost is set to zero. The warping path can pass through missing regions without penalty, so a series with long gaps looks close to everything; the paper gives this scheme as the one that underestimates distances, and DTW-AROW below as its remedy. The recurrence is identical to standard DTW:

$$C(i,j) = \text{cost}(x[i], y[j]) + \min\big(C(i-1,j-1),\; C(i-1,j),\; C(i,j-1)\big)$$

where:

$$\text{cost}(a, b) = \begin{cases} 0 & \text{if } a \text{ or } b \text{ is NaN} \\ d(a, b) & \text{otherwise} \end{cases}$$

### C++ API

```cpp
#include <cmath>
#include <distance.hpp>

std::vector<double> x = {1.0, NAN, 3.0, 4.0};
std::vector<double> y = {1.0, 2.0, 3.0, 4.0};

// Checked: ±inf raises InvalidInput (dtwc/distance.hpp)
double dist_checked = dtwc::distance::missing(x, y, /*band=*/-1);

// Unbanded (band -1, the default; O(min(m,n)) memory)
double dist = dtwc::dtwMissing_banded(x, y);

// With early abandon threshold
double dist_ea = dtwc::dtwMissing_banded(x, y, /*band=*/-1, /*early_abandon=*/5.0);

// Banded
double dist_b = dtwc::dtwMissing_banded(x, y, /*band=*/3);

// With squared-L2 metric
double dist_sq = dtwc::dtwMissing_banded(x, y, -1, -1.0, dtwc::core::MetricType::SquaredL2);
```

### Pointer + length

The series are any contiguous range of float or double (`std::vector`,
`std::span`, `std::array`, a C array); a pointer and a length pass as a span:

```cpp
double dist = dtwc::dtwMissing_banded(std::span<const double>(x_ptr, nx), std::span<const double>(y_ptr, ny));
double dist_b = dtwc::dtwMissing_banded(std::span<const double>(x_ptr, nx), std::span<const double>(y_ptr, ny), /*band=*/5);
```

---

## DTW-AROW

**Reference:** Yurtman, Soenen, Meert & Blockeel, *ECML PKDD 2023*, LNCS 14173, 221–237 ([DOI](https://doi.org/10.1007/978-3-031-43424-2_14); same paper as ZeroCost).

DTW-AROW (Additional Restrictions On Warping) keeps the path from using a gap to stretch for free. A step that **starts or ends at a missing sample must be diagonal**, so a gap is matched with as many samples of the other series:

$$C(i,j) = c(i,j) + \min\begin{cases} C(i-1,j-1) \\ C(i-1,j) & \text{if none of } x[i-1],\, x[i],\, y[j] \text{ is missing} \\ C(i,j-1) & \text{if none of } x[i],\, y[j-1],\, y[j] \text{ is missing} \end{cases}$$

with $C(0,0) = c(0,0)$ and $c(i,j) = 0$ where $x[i]$ or $y[j]$ is missing. The first row and column follow the same rule. The missing samples add no cost, so the path sum is scaled up by the share of samples observed:

$$d(x, y) = C(n-1, m-1) \cdot \frac{n + m}{n_\text{observed} + m_\text{observed}}$$

These are Eqs. (2) and (5) to (7) of the paper, except that DTWC++ returns the sum, as for every DTW distance, where the paper takes its square root. Without missing values the distance is standard DTW.

**Pairs without a path.** Series of equal length always have one, the diagonal. Series of different lengths need some non-diagonal steps, and scattered gaps can leave no place for them. The pairwise functions then return the largest finite value (`DBL_MAX`), as for a band narrower than the length difference; a distance matrix, a clustering and `cdist` raise `InvalidInput`. FastCLARA and OneBatchPAM compute only some of the pairs, so they may finish where the full matrix is refused. Use `interpolate` or `zero_cost` for such data.

**What the distance cannot see.** It rests on the samples that both series have. The scaling is at most a factor of two against a complete series, so a series with only a few observed samples is still close to everything and makes a tempting medoid; two series that are never observed together are 0 apart. Drop or interpolate such series before clustering.

### C++ API

```cpp
#include <cmath>
#include <distance.hpp>

std::vector<double> x = {1.0, NAN, NAN, 4.0, 5.0};
std::vector<double> y = {1.0, 2.0, 3.0, 4.0, 5.0};

// Checked: ±inf raises InvalidInput (dtwc/distance.hpp)
double dist_checked = dtwc::distance::arow(x, y, /*band=*/-1);

// Unbanded (band -1, the default; O(min(m,n)) memory)
double dist = dtwc::dtwAROW_banded(x, y);

// Banded
double dist_b = dtwc::dtwAROW_banded(x, y, /*band=*/3);

// With squared-L2 metric
double dist_sq = dtwc::dtwAROW_banded(x, y, -1, dtwc::core::MetricType::SquaredL2);
```

---

## Interpolation

The `interpolate_linear_into()` function fills NaN gaps before DTW computation, into a buffer the caller keeps; a
series without NaN comes back as itself, without a copy:

- **Interior NaN:** linearly interpolated between the nearest observed neighbors on each side.
- **Leading NaN:** filled with the first observed value (Next Observation Carried Backward, NOCB).
- **Trailing NaN:** filled with the last observed value (Last Observation Carried Forward, LOCF).
- **All-NaN input:** throws `dtwc::InvalidInput` (Python `dtwcpp.InvalidInput`, a `ValueError`).

```cpp
#include <base/missing_utils.hpp>

std::vector<double> v = {NAN, 1.0, NAN, NAN, 4.0, NAN};
std::vector<double> buffer;
std::span<const double> filled = dtwc::interpolate_linear_into(v, buffer);
// filled views buffer: {1.0, 1.0, 2.0, 3.0, 4.0, 4.0}
```

When `MissingStrategy::Interpolate` is set on a `Problem`, interpolation is applied automatically as a preprocessing step before standard DTW.

---

## NaN Check

The `is_missing()` function is `std::isnan()` under a name for missing-data code. NaN marks a missing value, so `dtwc.hpp` refuses to compile under `-ffinite-math-only` (implied by `-ffast-math`), under which the compiler may fold NaN tests away; its own build flags omit it.

```cpp
#include <base/missing_utils.hpp>

double val = NAN;
bool m = dtwc::is_missing(val);  // true
bool s = std::isnan(val);         // true, the same test
```

Additional utility:

```cpp
bool any_nan = dtwc::has_missing(series);      // true if any NaN present
```

---

## Multivariate Missing Data

`ZeroCost` handles NaN per channel: if channel $d$ at timestep $i$ is NaN, only that channel is skipped, and the other channels of the timestep still contribute. `AROW` takes a timestep with a NaN in any channel as missing, as the authors' code does.

```cpp
#include <warping_missing.hpp>

// Interleaved layout: [x1_ch1, x1_ch2, x2_ch1, x2_ch2, ...]
double dist = dtwc::dtwMissing_banded_mv(x_ptr, nx_steps, y_ptr, ny_steps, /*ndim=*/3);
double dist_b = dtwc::dtwMissing_banded_mv(x_ptr, nx_steps, y_ptr, ny_steps, /*ndim=*/3, /*band=*/5);
```

When `ndim == 1`, the multivariate functions dispatch to the faster scalar implementations. Through a `Problem`, univariate `ZeroCost` and `Interpolate` run on the CPU's SIMD lanes, several pairs at a time; `AROW` runs pair by pair.

Through a `Problem`, `ZeroCost` and `AROW` take multivariate series; `Interpolate` is univariate only
and raises `InvalidInput` for `ndim > 1`.

---

## Python API

```python
import numpy as np
import dtwcpp

x = np.array([1.0, np.nan, 3.0, 4.0])
y = np.array([1.0, 2.0, 3.0, 4.0])

# ZeroCost DTW
dist = dtwcpp.distance.dtw(x, y, missing_strategy="zero_cost")

# DTW-AROW
dist_arow = dtwcpp.distance.dtw(x, y, missing_strategy="arow")

# With squared Euclidean metric
dist_sq = dtwcpp.distance.dtw(x, y, missing_strategy="zero_cost", metric="squared_euclidean")

# Via Problem (for clustering with missing data)
prob = dtwcpp.Problem()
prob.set_data(series_with_nans, names)
prob.missing_strategy = dtwcpp.MissingStrategy.ZeroCost  # or AROW, Interpolate
```

## MATLAB API

```matlab
x = [1.0, NaN, 3.0, 4.0];
y = [1.0, 2.0, 3.0, 4.0];

d_zero = dtwc.distance.dtw(x, y, 'MissingStrategy', 'zero_cost');
d_arow = dtwc.distance.dtw(x, y, 'MissingStrategy', 'arow');
d_interp = dtwc.distance.dtw(x, y, 'MissingStrategy', 'interpolate');
```

## CLI

```bash
dtwc_cl --input data.tsv --n-clusters 3 \
  --missing-strategy zero_cost --variant standard
```

Accepted values are `error` (default), `zero_cost`, `arow`, and `interpolate`.
The same `missing-strategy` key is available in TOML configuration.
Non-error missing handling cannot be combined with a non-standard DTW variant,
because that combination would otherwise substitute the missing-data recurrence
for the requested variant.

