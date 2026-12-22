---
name: dtw-cpp-visualize
description: Plot DTWC++ clustering results using Result.plot() (2D MDS) plus cluster time-series overlays, silhouettes, distance heatmaps, dendrograms, and k-sweep curves.
---

# DTWC++ Visualize

Create plots for DTWC++ clusterings using the built-in `Result.plot()` method or `matplotlib`.

## 1. Built-in 2D MDS scatter (`Result.plot`)

```python
import dtwcpp as dc

data = dc.load("DATA_PATH")
res = dc.cluster(data, k=4)
ax = res.plot(png="clusters_2d.png")   # returns the matplotlib Axes; writes a file only with png=
```

Needs matplotlib (`pip install "dtwcpp[plot]"`). `ax=` draws on your own Axes. Requires a materialized distance matrix (CPU/GPU local runs; on `hpc`, prints cluster sizes and returns `None`; raises `InvalidInput` on streamed Arrow IPC runs).

## 2. Cluster time-series overlays with medoids

```python
import matplotlib.pyplot as plt
import dtwcpp as dc

series = dc.load("DATA_PATH").as_series()
res = dc.cluster(series, k=4)
labels = res.labels
medoids = res.medoids
k = len(medoids)

fig, axes = plt.subplots(k, 1, figsize=(10, 2.2 * k), sharex=True)
if k == 1:
    axes = [axes]
for c in range(k):
    ax = axes[c]
    members = [series[i] for i in range(len(series)) if labels[i] == c]
    for s in members[:100]:
        ax.plot(s, color="C0", alpha=0.2, linewidth=0.8)
    ax.plot(series[medoids[c]], color="black", linewidth=2.0, label=f"medoid {medoids[c]}")
    ax.set_ylabel(f"C{c} (n={len(members)})")
    ax.legend(loc="upper right")
axes[-1].set_xlabel("Time step")
fig.tight_layout()
fig.savefig("clusters_series.png", dpi=150)
```

## 3. Sorted per-series silhouette plot

```python
import numpy as np
import matplotlib.pyplot as plt
import dtwcpp as dc

ds = dc.load("DATA_PATH")
prob = dc.Problem("viz")
prob.set_data(ds.as_data())
prob.set_n_clusters(4)
prob.cluster()

sil = np.asarray(dc.silhouette(prob))
labels = prob.labels
fig, ax = plt.subplots(figsize=(8, 5))
y0 = 0
for c in range(int(labels.max()) + 1):
    vals = np.sort(sil[labels == c])
    ax.barh(np.arange(y0, y0 + len(vals)), vals, height=1.0, label=f"Cluster {c}")
    y0 += len(vals) + 2
ax.axvline(float(sil.mean()), color="black", linestyle="--", label=f"mean={sil.mean():.3f}")
ax.set_xlabel("Silhouette coefficient")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig("silhouette.png", dpi=150)
```

## 4. Reordered distance heatmap & hierarchical dendrogram

```python
import numpy as np
import matplotlib.pyplot as plt
import dtwcpp as dc

res = dc.cluster(dc.load("DATA_PATH"), k=4)
# Note: accessing res.distance_matrix computes the N x N matrix on demand for
# matrix-free methods (onebatch/clara/tadpole) and raises InvalidInput if streamed.
D = res.distance_matrix
order = np.argsort(res.labels, kind="stable")
plt.figure(figsize=(6, 5))
plt.imshow(D[np.ix_(order, order)], cmap="viridis")
plt.colorbar(label="DTW distance")
plt.title("Cluster-ordered pairwise DTW distances")
plt.tight_layout()
plt.savefig("distance_heatmap.png", dpi=150)
```

For dendrograms (`N <= 2000`), use `dend = dc.build_dendrogram(prob, dc.HierarchicalOptions())` and inspect `dend.merges` (`step.cluster_a`, `step.cluster_b`, `step.distance`, `step.new_size`), or cut via `dc.cut_dendrogram(dend, prob, k)`.
