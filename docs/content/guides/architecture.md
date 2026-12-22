---
title: "Architecture"
weight: 40
---

# Architecture

The language surfaces converge on one C++ core. Device and method validation
happen before expensive work; algorithms write their result back into `Problem`,
so Tier-1 results and Tier-2 scores observe the same state. `dtwc_cl`, C++
`dtwc::cluster`, Python `dtwcpp.cluster` and MATLAB `dtwc.cluster` are one C++
function, `dtwc::run`: the same checks, memory plan, loading decision, dispatch
and run report, whichever language calls it.

```mermaid
flowchart TB
    CPP[C++ Tier 1 / Tier 2]
    PY[Python nanobind + Python orchestration]
    MAT[MATLAB classes + MEX gateway]
    CLI[dtwc_cl CLI]
    ENV[device: cpu / gpu / cpu+gpu, fallback]
    LOAD[Lazy Dataset / DataLoader / Arrow IPC & Parquet]
    PROB[Problem: data, DistanceConfig, storage, result state]
    MATRIX[Distance fills & cdist: CPU SIMD lanes / CUDA warptile / Metal SeriesAt / .dtwm mmap]
    FREE[No parent matrix: OneBatchPAM / non-full CLARA / TADPole sparse cache / barycentres]
    ALG[Matrix consumers: FastPAM / Lloyd / Day-Edelsbrunner hierarchy]
    SOLVE[Exact routes: HiGHS 1.16 / Gurobi / LR-core PackedMatrixView]
    OUT[Result, matrix-free & matrix scores, checkpoints, reports]

    CPP --> ENV
    PY --> ENV
    MAT --> ENV
    CLI --> ENV
    CPP --> LOAD
    PY --> LOAD
    MAT --> LOAD
    CLI --> LOAD
    ENV --> PROB
    LOAD --> PROB
    PROB --> MATRIX
    PROB --> FREE
    MATRIX --> ALG
    MATRIX --> SOLVE
    FREE --> OUT
    ALG --> OUT
    SOLVE --> OUT
```

The important scaling decision is the branch after `Problem`: changing file
format (such as memory-mapped Arrow IPC) reduces ingestion cost, while choosing an algorithm that holds no full $N \times N$ distance matrix (OneBatchPAM, non-full FastCLARA, or `barycenter_kmeans`, plus matrix-free `davies_bouldin` / `inertia` scoring) avoids quadratic distance storage altogether.

## CPU SIMD lanes

For univariate Standard DTW (L1 or squared-L2 cost, under `Error`, `Interpolate` or `ZeroCost`), DDTW, ADTW and equal-length WDTW, the CPU computes one series against $W$ others at once (`core::dtw_kernel_lanes_packed`). $W$ is 16 in `float64` and 32 in `float32` on AArch64 and on x86-64 built with Clang or GCC, and half that with MSVC on x64, on WebAssembly SIMD128 and on other processors. `AROW`, multivariate series, Soft-DTW, MSM and TWE run pair by pair.

- Matrix fills, `cdist` and `one_batch_pam` pack the series that go into the lanes once, into `PackedLanesPanel` blocks of at most 64 MiB (per slab in a fill). Larger or memory-mapped collections are packed on the fly, as are a fill and a `one_batch_pam` run under a memory limit.
- Unbanded sweeps take four columns at a time on AVX-512 and two elsewhere.
- Series may have any lengths, with or without a band, each lane stopping at its own. The exceptions are WDTW, and builds for processors other than x86-64, AArch64 and WebAssembly SIMD128, where lanes of unequal length fall back to the one-pair kernel.
- Each lane repeats the one-pair arithmetic, so a distance matches the one-pair kernel bit for bit unless the compiler contracts the two differently (fused multiply-add).
- FastCLARA's and `one_batch_pam`'s medoid assignment use the same lane kernels.
