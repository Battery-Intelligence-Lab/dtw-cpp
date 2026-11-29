---
title: Dynamic Time Warping
weight: 1
---

# Dynamic time warping

Dynamic time warping (DTW; [Sakoe & Chiba, 1978](https://doi.org/10.1109/TASSP.1978.1163055)) is a technique for manipulating time series data to enable comparisons between datasets, using local warping (stretching or compressing along the time axis) of the elements within each time series to find an optimal alignment between series. Unlike traditional distance measures such as Euclidean distances, the local warping in DTW can capture similarities that linear alignment methods might miss. By emphasising _shape_ similarity rather than strict temporal alignment, DTW is particularly useful in scenarios where the exact timing of occurrences is less important for the analysis.

## The DTW algorithm

Consider a time series to be a vector of some arbitrary length. Consider that we have $p$ such vectors in total, each possibly differing in length. To find a subset of $k$ clusters from within the total set of $p$ vectors, where each cluster contains similar vectors, we must first make ${p \choose 2} = \frac{p(p-1)}{2}$ pairwise comparisons between all vectors within the total set and find the similarity between each pair. In this case, the similarity is defined as the DTW distance between a pair of vectors. Consider two time series $x$ and $y$ of differing lengths $n$ and $m$ respectively,

$$
x=(x_1, x_2, ..., x_n)
$$

$$
y=(y_1, y_2, ..., y_m).
$$

The DTW distance is the sum of the pointwise distance between each point and its matched point(s) in the other vector. In DTW-C++, the default pointwise metric is the absolute difference (L1 metric), i.e., $|x_i - y_j|$. The following constraints must be met:

1. The first and last elements of each series must be matched.
2. Only unidirectional forward movement through relative time is allowed, i.e., if $x_1$ is mapped to $y_2$ then $x_2$ may not be mapped to
    $y_1$ (this ensures monotonicity). 
3. Each point is mapped to at least one other point, i.e., there are no jumps in time (this ensures continuity).

Finding the optimal warping arrangement is an optimisation problem that can be solved using dynamic programming, which splits the problem into easier sub-problems and solves each of them recursively, storing intermediate solutions until the final solution is reached. To understand the memory-efficient method used in DTW-C++, it is useful to first examine the full-cost matrix solution. Using one-based series indices and a padded boundary, define

$$
C_{0,0}=0,\qquad
C_{i,0}=+\infty\ (i>0),\qquad
C_{0,j}=+\infty\ (j>0).
$$

For $1\le i\le n$ and $1\le j\le m$, each element is the minimum cumulative cost of a path ending at the pair $x_i,y_j$:

$$
C_{i,j} = |x_i-y_j|+\min \begin{cases}
    C_{i-1,j-1}\\
    C_{i-1,j}\\
    C_{i,j-1}.
    \end{cases}
$$

The three predecessors correspond to a diagonal match, advancing only in $x$, or advancing only in $y$. Every admissible path reaches $(i,j)$ through exactly one of them, so an optimal path must contain an optimal predecessor path; otherwise replacing its prefix would lower the total cost.

> **Cost convention:** The formula above uses the absolute difference (L1 local cost), which is the default in DTW-C++. The alternative squared-L2 local cost is $(x_i-y_j)^2$. If amplitudes have unit $U$, the accumulated results have units $U$ and $U^2$ respectively; DTWC++ does not take a final square root. Warping means that both accumulated forms are dissimilarities, not a metric: distinct repeated-value sequences can have zero cost, and the triangle inequality can fail.

> **Input values:** the recurrence is defined on finite values. NaN or ±inf passed to `dtwc::distance::*`, `soft_dtw_gradient`, Python's `dtwcpp.distance.dtw` and `compute_distance_matrix`, or MATLAB's `dtwc.distance.dtw` raises `InvalidInput` (Python `dtwcpp.InvalidInput`, a `ValueError`; MATLAB error id `dtwc:invalidArgument`) naming the series and the 0-based position, for example `distance::dtw: y[3] is NaN`. NaN is accepted only as a missing value, by the [missing-data](../missing-data/) distances; ±inf never is. The C++ per-pair wrappers in `warping*.hpp` (`dtwBanded` and the like) do not check: they, and the lane kernel below, are what the matrix fill calls once it has checked the data, so their caller must pass finite values (and NaN only to the missing-data wrappers). Scale the series so that every cost stays finite: values so large that a cost or a transform overflows give undefined results; `z_normalize`, `dtw_barycenter` (with every method: SSG, DBA and Soft-DTW) and `barycenter_kmeans` raise `InvalidInput` on such an overflow, and the hierarchical clustering (`build_dendrogram`) when no finite linkage distance remains.

The final element $C_{n,m}$ is the DTW dissimilarity between the two series. Below is an example of the cost matrix $C$ and the warping path through it.

As an example, below are two time series with DTW pairwise alignment between elements. On the right is the cost matrix $C$ for the two time series, showing the warping path and final DTW cost at element $C_{14,13}$.

<figure>
<img src="../dtw_image.png" alt="Two time series with DTW pairwise alignment between each element, showing one-to-many mapping properties of DTW (left). Cost matrix C for the two time series, showing the warping path and final DTW cost at C_{14,13} (right).">
<figcaption>Two time series with DTW pairwise alignment between each element, showing one-to-many mapping properties of DTW (left). Cost matrix $C$ for the two time series, showing the warping path and final DTW cost at $C_{14,13}$ (right).</figcaption>
</figure>

For the clustering problem, only the final cost for each pairwise comparison is required; the actual warping path (or mapping of each point in one time series to the other) is superfluous for clustering. The memory complexity of the cost matrix $C$ is $O(nm)$, so as the length of the time series increases, the memory required increases greatly. Therefore, significant reductions in memory can be made by not storing the entire $C$ matrix. When the warping path is not required, only a vector containing the previous row for the current step of the dynamic programming sub-problem is required (i.e., the previous three values $c_{i-1,j-1}$, $c_{i-1,j}$, $c_{i,j-1}$).

In DTW-C++, the DTW distance $C_{n,m}$ is found for each pairwise comparison and stored in a symmetric matrix $D^{p\times p}$, where $p$ is the total number of time series and $d_{i,j}$ is the distance between series $i$ and $j$. For univariate Standard DTW (L1 or squared-L2 cost, under `Error`, `Interpolate`, `ZeroCost`, or `AROW`), DDTW, ADTW, and equal-length WDTW, the CPU path evaluates one series against $W = 16$ others at once in `float64` (`32` in `float32`) on AArch64 and x86-64 builds with Clang or GCC, and $W = 8$ (`16` in `float32`) on MSVC x64, WebAssembly SIMD128, and other processors (`core::dtw_kernel_lanes_packed`). Matrix fills, `cdist`, and `one_batch_pam` pre-pack column slabs into reusable `PackedLanesPanel` blocks up to 64 MiB per slab, and unbanded sweeps register-block 4 columns on AVX-512 (2 elsewhere). The series may have any lengths, with or without a band, each lane stopping at its own (except un-packed non-x86/AArch64 targets and WDTW, where unequal-length lanes fall back to the per-pair kernel). Each lane repeats the one-pair arithmetic, so every $d_{i,j}$ matches the one-pair kernel bit for bit unless FMA contraction differs between kernels. FastCLARA and `one_batch_pam` medoid assignment use the same packed lane kernels.

## Z-Normalization

Before computing DTW distances, it is often beneficial to **z-normalize** each time series to have zero mean and unit standard deviation:

$$
\hat{x}_i = \frac{x_i - \mu_x}{\sigma_x}
$$

where $\mu_x = \frac{1}{n}\sum_{i=1}^{n} x_i$ and $\sigma_x = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(x_i - \mu_x)^2}$.

### Why z-normalize?

Z-normalization provides **amplitude invariance**: two time series with the same shape but different scales or offsets will have a small DTW distance after normalization. Without normalization, a constant vertical shift or scaling difference between series can dominate the DTW cost, masking genuine shape similarity.

For example, consider two temperature sensor readings that follow the same daily pattern but are offset by a calibration difference. Without z-normalization, DTW would report a large distance driven by the offset. After z-normalization, the distance reflects only the shape difference.

### When to use z-normalization

* **Recommended** when comparing time series from different sources, sensors, or scales where amplitude differences are not meaningful.
* **Recommended** for the UCR time series benchmark ([Dau et al., 2019](https://doi.org/10.1109/JAS.2019.1911747)) and most classification/clustering tasks in the literature.
* **Not recommended** when absolute amplitude carries important information (e.g., comparing actual energy consumption values where magnitude matters).

### Interaction with DTW

Z-normalization is applied as a **preprocessing step** before DTW computation. The normalization does not affect the DTW algorithm itself -- it only transforms the input data. The warping path found by DTW on z-normalized data may differ from the path on raw data, as the pointwise distances change.

The C++ core (`dtwc::core`) provides two functions for z-normalization:

* `z_normalize(series, n)` -- normalizes the series in place
* `z_normalized(series, n)` -- returns a new normalized copy, leaving the original unchanged

Python's `dtwcpp.z_normalize(series)` and MATLAB's `dtwc.z_normalize(x)` return a normalized copy and leave the input unchanged.

Each returns a zero series for a constant or near-constant series ($\sigma_x \le 10^{-10}$) and raises `InvalidInput` for one that holds NaN or ±inf.

## Warping Window

For longer time series it is possible to reduce the calculation domain by using a fixed Sakoe–Chiba warping window. On DTWC++'s CPU routes, a cell is admissible exactly when

$$|i-j| \le w$$

for a non-negative integer half-width $w$. For example, with two length-100 series and $w=10$, $x_1$ may be matched only to $y_1,\ldots,y_{11}$. Setting $w=0$ forces strictly diagonal alignment for equal-length series, while $w=1$ permits a shift of one position.

For non-empty series, because the terminal cell is $(n,m)$, an endpoint-preserving path exists if and only if

$$w \ge |n-m|.$$

Below this threshold the CPU routes return the finite no-path sentinel `numeric_limits<T>::max()`. The unchecked per-pair kernels (`dtwBanded` and the like) return the same value for empty input and for an exceeded early-abandon cutoff, so a mere `isfinite(result)` check does not prove that a path was evaluated; pairwise `distance::*`, Python `dtwcpp.distance.dtw`, and MATLAB `dtwc.distance.dtw` refuse empty series and reject `band < -1` (`InvalidInput`) and return `DBL_MAX` / `sys.float_info.max` / `realmax` (`1.79769e+308`) when `0 <= band < |n - m|`, whereas collection APIs (`cdist`, `compute_distance_matrix`, `cluster`, and every `Problem` fill) reject a band narrower than a pair's length difference with `InvalidInput`. A band of `-1` requests unconstrained DTW; only the unchecked low-level wrappers in `warping*.hpp` treat any negative band as unconstrained.

Widening the window only adds admissible paths. Therefore the exact banded value is non-increasing in $w$ and is always at least the full-DTW value. A narrower band can reduce work, but it can also increase the dissimilarity or eliminate every path; choose it from the timing variation allowed by the application. The fixed-window definition and endpoint conditions come from [Sakoe and Chiba (1978)](https://doi.org/10.1109/TASSP.1978.1163055).

CUDA and Metal implement the same fixed geometry and public no-path sentinel.
Their real-device tests (on CUDA the pairwise kernel families, infeasible
windows and `INT_MAX`; on Metal every value against the independent oracle and
the CPU kernel on the same inputs) make the contract above executable evidence
for CPU, CUDA, and Metal.
