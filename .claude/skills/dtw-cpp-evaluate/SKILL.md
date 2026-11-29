---
name: dtw-cpp-evaluate
description: Evaluate time-series clustering quality in DTWC++ (silhouette, Davies-Bouldin, Dunn, Calinski-Harabasz, inertia, ARI, NMI) and sweep cluster counts k.
---

# DTWC++ Evaluate

Score a `dtwcpp.Result` or `dtwcpp.Problem`, compare against ground-truth labels, and sweep `k`.

## Available metrics

| Metric | Range / Goal | Matrix-free? | Call |
|---|---|---|---|
| Silhouette | $[-1, 1]$, higher better | No (fills matrix) | `res.score("silhouette")` / `dtwcpp.silhouette(prob)` |
| Davies–Bouldin | $[0, \infty)$, lower better | Yes | `res.score("davies_bouldin")` / `dtwcpp.davies_bouldin(prob)` |
| Dunn index | $(0, \infty)$, higher better | No (fills matrix) | `res.score("dunn")` / `dtwcpp.dunn(prob)` |
| Calinski–Harabasz | $(0, \infty)$, higher better | No (fills matrix) | `res.score("calinski_harabasz")` / `dtwcpp.calinski_harabasz(prob)` |
| Inertia | $[0, \infty)$, lower better | Yes | `res.score("inertia")` / `dtwcpp.inertia(prob)` |
| Adjusted Rand Index | $[-0.5, 1]$, higher better | Label-only | `dtwcpp.adjusted_rand(pred, truth)` |
| Normalized Mutual Info | $[0, 1]$, higher better | Label-only | `dtwcpp.normalized_mutual_info(pred, truth)` |

Rules:
- Fewer than 2 non-empty clusters raises `dtwcpp.UndefinedScore` for silhouette, Dunn, Davies–Bouldin, and Calinski–Harabasz.
- Streamed runs (`ram_limit` forcing out-of-core CLARA) or remote `device="hpc"` runs hold no local series/matrix; `res.score(...)` raises `InvalidInput`.

## Evaluate saved CSV labels against data

```python
import csv
import numpy as np
import dtwcpp as dc

data = dc.load("DATA_PATH").as_data()
with open("NAME_labels.csv", encoding="utf-8") as f:
    labels = [int(row["cluster"]) for row in csv.DictReader(f)]
with open("NAME_medoids.csv", encoding="utf-8") as f:
    medoids = [int(row["medoid_index"]) for row in csv.DictReader(f)]

prob = dc.Problem("evaluate")
prob.set_data(data)
prob.set_band(BAND)
prob.set_n_clusters(len(medoids))
r = dc.ClusteringResult()
r.labels = labels
r.medoid_indices = medoids
r.converged = True
prob.set_result(r)

print("DB:", dc.davies_bouldin(prob), "Inertia:", dc.inertia(prob))
print("Silhouette:", float(np.mean(dc.silhouette(prob))))
```

## Reproducible `k` sweep sharing one distance matrix

Use Tier-2 `Problem` so the pairwise matrix is computed once across all candidate `k`:

```python
import numpy as np, dtwcpp as dc

prob = dc.Problem("k_sweep")
prob.set_data(dc.load("DATA_PATH").as_data())
prob.set_band(BAND)
prob.fill_distance_matrix()  # compute once

for k in range(2, 11):
    dc.fast_pam(prob, k, seed=42)
    sil = float(np.mean(dc.silhouette(prob)))
    db = dc.davies_bouldin(prob)
    print(f"k={k}: cost={prob.find_total_cost():.4f} sil={sil:.4f} db={db:.4f}")
```
