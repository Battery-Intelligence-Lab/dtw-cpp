---
title: "Agent Skills"
weight: 10
description: "User-facing /dtw-cpp-* skills in .claude/skills/ for driving DTWC++ v2.0."
---

# Agent Skills

DTWC++ ships a set of user-facing skills in `.claude/skills/` that AI coding assistants (such as Claude Code when launched from the repository root) discover automatically.

## Available skills

| Skill | Purpose |
|---|---|
| `/dtw-cpp-cluster` | End-to-end clustering: inspect input, select method/variant/device, run via `dtwcpp` or `dtwc_cl`, compute scores, and save outputs |
| `/dtw-cpp-distance` | Pairwise DTW (`dtwcpp.distance.dtw`), cross-collection `cdist`, full matrices, and Soft-DTW gradients (`soft_dtw_gradient`) |
| `/dtw-cpp-evaluate` | Evaluate clustering quality (`silhouette`, `davies_bouldin`, `dunn`, `calinski_harabasz`, `inertia`, `adjusted_rand`, `normalized_mutual_info`) and run seeded $k$-sweeps |
| `/dtw-cpp-convert` | Convert CSV/TSV, Parquet, and HDF5 datasets to zero-copy Arrow IPC via `dtwc-convert` or `pyarrow` |
| `/dtw-cpp-visualize` | Render built-in classical-MDS `Result.plot()`, cluster series overlays, sorted silhouettes, distance heatmaps, dendrograms, and elbow curves |
| `/dtw-cpp-troubleshoot` | Diagnose installation, OpenMP runtime conflicts, GPU capability/CUDA/Metal errors, memory plans (`--ram-limit`), and `dtwcpp-v1` checkout |
| `/dtw-cpp-help` | Concise reference for the 7 DTW variants, 8 clustering methods, DTW barycentres, missing-data strategies, precision modes, and devices |

## Examples

```text
/dtw-cpp-cluster data/ecg.csv -k 5 --variant wdtw
/dtw-cpp-distance pairs.parquet --variant softdtw --sdtw-gamma 0.5
/dtw-cpp-evaluate data/ecg.arrow results/ecg_labels.csv
/dtw-cpp-convert data/ecg.parquet -o data/ecg.arrow
/dtw-cpp-visualize results/ecg_labels.csv clusters
/dtw-cpp-troubleshoot device='gpu' raises DeviceError on CUDA
/dtw-cpp-help difference between FastPAM, OneBatchPAM, and FastCLARA
```

Each skill validates live backend capabilities (`dtwcpp.test.parallelisation()`, `dtwcpp.test.gpu()`, `dtwcpp.HIGHS_AVAILABLE`, `highspy`) before recommending a route and keeps all conventions consistent with DTWC++ (L1 local cost, integer band width $|i - j| \le \text{band}$, no final square root, and typed errors without silent fallbacks).
