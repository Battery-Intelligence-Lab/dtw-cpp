---
title: Cluster Quality Scores
weight: 9
---

# Cluster Quality Scores

DTW-C++ exposes internal metrics for an already-clustered `Problem` and
external metrics for two label vectors. The canonical C++ functions are in
`dtwc::scores` in `scores.hpp`; Python exports the same snake_case names from
`dtwcpp`, and MATLAB from the `dtwc` package.

## Internal metrics

Internal metrics read the assignments and medoids stored in the `Problem`. `davies_bouldin` and `inertia` (and `Result::score("davies_bouldin")` / `Result::score("inertia")`) are **matrix-free** when no distance matrix has been populated: they evaluate only the $O(N + k^2)$ or $O(N)$ point-to-medoid and medoid-to-medoid distances via `pair_distance` (reading a filled matrix if one already exists). `silhouette`, `dunn`, and `calinski_harabasz` require all pairwise distances and call `prob.fill_distance_matrix()` if the $N \times N$ matrix is not yet filled.

### Silhouette

```cpp
std::vector<double> dtwc::scores::silhouette(Problem &prob);
```

For point $i$,

$$s(i) = \frac{b(i)-a(i)}{\max(a(i),b(i))},$$

where $a(i)$ is the mean dissimilarity to the other members of its cluster
and $b(i)$ is the smallest mean dissimilarity to another non-empty cluster.
Ordinary finite results lie in $[-1,1]$.

The function returns one value per series. An unclustered problem raises
`InvalidInput`, and so does one with fewer than two non-empty clusters (as its
subclass `UndefinedScore`), because $b(i)$ needs another cluster. A singleton cluster
member receives `0`. If a non-singleton point has both means equal to zero,
the `0/0` case is also `0` (Rousseeuw's convention), so the vector is finite.

### Davies-Bouldin

```cpp
double dtwc::scores::davies_bouldin(Problem &prob);
```

For cluster medoids $c_i$ and mean within-cluster scatter $S_i$,

$$\mathrm{DBI} = \frac{1}{k}\sum_i
  \max_{j\ne i}\frac{S_i+S_j}{d(c_i,c_j)}.$$

Requires at least two non-empty clusters (`UndefinedScore` otherwise). A pair with
zero medoid separation is not skipped: its ratio is infinity when the two
clusters have any scatter and `0` when both have none,
so the index is infinite when two medoids coincide with spread. Lower finite
values indicate smaller within-cluster scatter relative to medoid separation.

### Dunn

```cpp
double dtwc::scores::dunn(Problem &prob);
```

The implementation uses all pairwise series dissimilarities:

$$\mathrm{Dunn} =
  \frac{\min\{d(x_i,x_j): \ell_i\ne\ell_j\}}
       {\max\{d(x_i,x_j): \ell_i=\ell_j,\ i<j\}}.$$

Requires at least two non-empty clusters (`UndefinedScore` otherwise). If the maximum intra-cluster diameter is
zero, it returns positive infinity when the clusters are separated and `0` when the minimum inter-cluster distance is zero
too ($0/0$, as for Davies-Bouldin and the silhouette). Higher finite values indicate greater
separation relative to cluster diameter.

### Inertia

```cpp
double dtwc::scores::inertia(Problem &prob);
```

Inertia is the sum of the stored, unsquared dissimilarities from each series
to its assigned medoid:

$$\mathrm{Inertia} = \sum_i d(x_i,c_{\ell_i}).$$

Every stored dissimilarity is nonnegative (Soft-DTW's is its divergence), so
the result is too. Lower values mean a smaller total medoid-assignment cost for the
same dissimilarity contract.

### Calinski-Harabasz

```cpp
double dtwc::scores::calinski_harabasz(Problem &prob);
```

The medoid-adapted calculation uses squared stored distances. Let $c^\star = \arg\min_{0 \le i < N} \sum_{j=0}^{N-1} d(x_i, x_j)$ be the overall medoid (smallest index on tie). Over the $k_{\mathrm{real}}$ non-empty clusters ($|C_r| > 0$), the within-cluster and between-cluster squared scatters are:

$$W = \sum_{i=0}^{N-1} d(x_i, c_{\ell_i})^2, \qquad B = \sum_{r:\,|C_r| > 0} |C_r|\, d(c_r, c^\star)^2,$$

$$\mathrm{CH} = \frac{B/(k_{\mathrm{real}}-1)}{W/(N-k_{\mathrm{real}})}.$$

It requires $k_{\mathrm{real}}>1$ (`UndefinedScore` otherwise) and $N>k_{\mathrm{real}}$ (`InvalidInput`). If the within term $W$ is zero, the function returns positive infinity when the clusters are distinct and `0` when the between term $B$ is zero too (every cluster coincides, $0/0$, as for Davies-Bouldin and the silhouette).

## External metrics

Both external functions require label vectors of equal length.

### Adjusted Rand

```cpp
double dtwc::scores::adjusted_rand(
    const std::vector<dtwc::index_t> &labels_true,
    const std::vector<dtwc::index_t> &labels_pred);
```

Let $n_{ij}$ be the contingency count of items in ground-truth cluster $i$ and predicted cluster $j$, with row sums $a_i = \sum_j n_{ij}$ and column sums $b_j = \sum_i n_{ij}$ over $N$ items. Defining $\binom{x}{2} = x(x-1)/2$:

$$E = \frac{\sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2}}{\binom{N}{2}}, \qquad M = \frac{1}{2}\!\left(\sum_i \binom{a_i}{2} + \sum_j \binom{b_j}{2}\right),$$

$$\mathrm{ARI} = \frac{\sum_{i,j} \binom{n_{ij}}{2} - E}{M - E}.$$

Identical non-degenerate partitions return `1`; if $M - E = 0$, the function also returns `1`.

### Normalized mutual information

```cpp
double dtwc::scores::normalized_mutual_info(
    const std::vector<dtwc::index_t> &labels_true,
    const std::vector<dtwc::index_t> &labels_pred);
```

The implemented arithmetic-mean normalization is

$$\mathrm{NMI}(U,V)=\frac{2I(U;V)}{H(U)+H(V)}.$$

An empty input returns `0`. For a non-empty input whose two marginal entropies
sum to zero, the function returns `1`.

## C++ example

```cpp
#include <Problem.hpp>
#include <scores.hpp>

dtwc::Problem prob;
prob.set_data(std::move(data));
prob.set_n_clusters(3);
prob.cluster();

auto sil = dtwc::scores::silhouette(prob);
double dbi = dtwc::scores::davies_bouldin(prob);
double di = dtwc::scores::dunn(prob);
double ine = dtwc::scores::inertia(prob);
double ch = dtwc::scores::calinski_harabasz(prob);

std::vector<dtwc::index_t> true_labels{0, 0, 1, 1, 2, 2};
const auto &pred_labels = prob.labels();
double ari = dtwc::scores::adjusted_rand(true_labels, pred_labels);
double nmi = dtwc::scores::normalized_mutual_info(true_labels, pred_labels);
```

## Python example

```python
import dtwcpp

prob = dtwcpp.Problem("scores")
prob.set_data(series, names)
prob.set_n_clusters(3)
result = dtwcpp.fast_pam(prob, n_clusters=3)

sil = dtwcpp.silhouette(prob)
dbi = dtwcpp.davies_bouldin(prob)
di = dtwcpp.dunn(prob)
ine = dtwcpp.inertia(prob)
ch = dtwcpp.calinski_harabasz(prob)

true_labels = [0, 0, 1, 1, 2, 2]
pred_labels = list(result.labels)
ari = dtwcpp.adjusted_rand(true_labels, pred_labels)
nmi = dtwcpp.normalized_mutual_info(true_labels, pred_labels)
```


## References

- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7
- Davies, D. L., & Bouldin, D. W. (1979). A Cluster Separation Measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-1(2), 224–227. https://doi.org/10.1109/TPAMI.1979.4766909
- Dunn, J. C. (1974). Well-Separated Clusters and Optimal Fuzzy Partitions. *Journal of Cybernetics*, 4(1), 95–104. https://doi.org/10.1080/01969727408546059
- Kaufman, L., & Rousseeuw, P. J. (1990). *Finding Groups in Data: An Introduction to Cluster Analysis*. Wiley.
- Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. *Communications in Statistics*, 3(1), 1–27. https://doi.org/10.1080/03610927408827101
- Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193–218. https://doi.org/10.1007/BF01908075
- Vinh, N. X., Epps, J., & Bailey, J. (2010). Information Theoretic Measures for Clusterings Comparison: Variants, Properties, Normalization and Correction for Chance. *Journal of Machine Learning Research*, 11, 2837–2854. http://jmlr.org/papers/v11/vinh10a.html
