# Changelog

This changelog contains a non-exhaustive list of new features and notable bug-fixes (not all bug-fixes will be listed).


<br/><br/>
# DTWC++ v2.0.0 (YYYY-MM-DD)

Since v1.0.0, in short:
- A Python package (`pip install dtwcpp`) and a MATLAB interface, beside the C++ library and `dtwc_cl`.
- Seven distances (DTW, DDTW, WDTW, ADTW, Soft-DTW, MSM, TWE), multivariate series and missing data.
- New methods: FasterPAM, FastCLARA, OneBatchPAM, hierarchical, TADPole, LR-core; `auto` (FasterPAM or FastCLARA).
- GPU support: CUDA (build from source) and Metal (macOS).
- Large data: memory-mapped matrices, checkpoints, `--ram-limit`, Arrow and Parquet input.
- Breaking: `dtwc_cl` needs `-i` and `-k`, and its output files have new names.
- Breaking: the C++ API is renamed, and C++20 and OpenMP are required.

For upgrading v1.0.0 code and CLI scripts, see the [migration guide](docs/content/guides/migration.md). Users requiring exact v1.0.0 API/CLI compatibility can stay on the `dtwcpp-v1` branch (`git checkout dtwcpp-v1`) or the `v1.0.0` tag. The full development history stays in git (`git log v1.0.0..`).

## New features

- **Core C++20, Build & Portability:** Upgraded to C++20 and CMake 3.26+ with an INTERFACE `dtwc++` target (`dtwc_core` + `dtwc_cli`, plus optional `dtwc_io`), required OpenMP (`-DDTWC_ALLOW_SEQUENTIAL=ON` opt-out), `index_t` (`std::int64_t`) indices, move-only `Problem`, and typed exceptions (`dtwc::InvalidInput`, `UndefinedScore`, `SolverError`, `DeviceError`, `IOError`). Added WebAssembly (`wasm-simd128`), MinGW, Apple Clang + `libomp` presets, Windows Clang/`clang-cl` + MSVC CUDA builds, SHA-pinned dependencies (`check_pins.py`), and `DTWC_DEV_MODE` warning/clang-tidy gates.
- **DTW Variants, Metrics, Multivariate & Lower Bounds:** Expanded from basic DTW to **7 elastic distances** (`standard`, `ddtw`, `wdtw`, `adtw`, `softdtw` + differentiable `soft_dtw_gradient`, `msm`, `twe`), `l1` / `euclidean` / `squared_euclidean` pointwise metrics, multivariate series (`--mv-mode dependent|independent`, `ndim > 1`), NaN missing-data strategies (`error`, `zero_cost`, `arow`, `interpolate`), cross-collection `cdist` / `cdist_f32` ($M \times N$), $O(1)$ `LB_Kim` + cascading `LB_Keogh` lower bounds, reproducible PRNG seeding (`--seed`), and opt-in FP32 series (`--dtype float32`) and matrix (`--matrix-dtype float32`) modes.
- **Clustering Algorithms, Barycentres & Scoring:** Added `auto` method selection, FasterPAM (`pam`), FastCLARA (`clara`, single-pass + streamed out-of-core assignment), OneBatchPAM (`onebatch`), exact MIP (`mip` via HiGHS `1.16.0` or optional Gurobi with FastPAM warm-starts and scaled costs), exact `lrcore` (Lagrangian branch-and-bound), `tadpole` (admissible pruning), and `hierarchical` (Day–Edelsbrunner dendrograms) beside Lloyd's `kmedoids`, plus `dtw_barycenter` and `barycenter_kmeans` (`SSG`, `DBA`, `SoftDTW`). Added matrix-free `davies_bouldin` and `inertia` alongside `silhouette`, `dunn`, `calinski_harabasz`, `adjusted_rand`, and `normalized_mutual_info`.
- **SIMD & GPU Backends:** Added packed CPU SIMD lanes (`PackedLanesPanel` for equal-length and ragged unbanded fills, FastCLARA assignment, and OneBatchPAM), cache-blocked/slab fills, NVIDIA CUDA ($\ge$ sm 8.0, `FP64`/`FP32` multi-pass `dtw_warptile_kernel`, pipelined FastCLARA assignment, zero-copy view staging) and Apple Metal GPU backends, hybrid `cpu+gpu` work-sharing (`--gpu-share`), and explicit `--fallback` (`fallback=True`).
- **I/O, Memory Planning & Run Reporting:** Added zero-copy memory-mapped Arrow IPC (`.arrow`/`.ipc`/`.feather` via vendored `nanoarrow` + LZ4/ZSTD decode), Arrow Parquet streaming (`-DDTWC_ENABLE_ARROW=ON` / `pyarrow` / `parquetread`), locale-independent `fast_float` / `std::to_chars` CSV/TSV I/O, resumable `.dtwm` memory-mapped checkpoints (`--checkpoint`, `--checkpoint-interval`), cgroup-v2-aware `--ram-limit` memory planning, TOML/YAML `--config` / `--print-config`, and structured `<name>_report.txt` run reports (`--no-report`).
- **Python, MATLAB, Docs & Agent Skills:** Added `dtwcpp` Python package (Python 3.9–3.15+ `cp312-abi3` wheels, scikit-learn `DTWClustering`, `highspy`-backed MIP, `dtwc-convert`, SLURM `device="hpc"` / `"hpc:gpu"` beta) and `+dtwc` MATLAB MEX gateway sharing Tier-1 (`device -> load -> cluster -> Result`) and Tier-2 (`Problem`) semantics, rebuilt the Hugo documentation site, and added user-facing `/dtw-cpp-*` Agent Skills under `.claude/skills/`.

## Performance

Recorded, workload-specific numbers live in the [UCR benchmark ledger](benchmarks/ucr_benchmark_results.md). Key optimizations in v2.0.0:

- **SIMD & Linear-Space Recurrences:** Register-blocked packed lanes (`PackedLanesPanel`, 128-byte lanes on x86-64 and AArch64; 64-byte under MSVC x64 and WebAssembly SIMD128) vectorize equal-length and ragged unbanded Standard DTW, DDTW, `Interpolate`, FastCLARA assignment, and OneBatchPAM without inner-loop library calls or per-pair heap allocations; Soft-DTW keeps one rolling column, $O(\min(m,n))$ memory; Windows release wheels and `dtwc_cl.exe` ship compiled with `clang-cl` + LLVM `libomp`.
- **Cache-Blocked, Slab & Matrix-Free Execution:** Tile-row/slab matrix fills read ahead mapped `.dtwm` slabs without NaN-prefill overhead, FastPAM swap evaluates candidates in cache-line blocks with `dtwc::run` using all available OpenMP threads by default, `lrcore` parallelizes dual ascent across OpenMP threads, and `davies_bouldin`/`inertia`/`clara` avoid full $O(N^2)$ distance matrices.
- **GPU & Zero-Copy Ingest:** CUDA packed-triangle fills, band-clipped wavefronts, and 3-stream FastCLARA overlap eliminate redundant host/device staging; Arrow IPC views (`set_view_data`) and direct C-contiguous 2-D/3-D NumPy buffer `memcpy` avoid list boxing; CUDA/CPU FP64 `L1` results match bit for bit.

## Breaking changes

- C++20 and CMake 3.26+ required; OpenMP required unless configured with `-DDTWC_ALLOW_SEQUENTIAL=ON`; `dtwc++` is now an INTERFACE target over static libraries.
- Series/cluster counts and indices changed from `int` to `dtwc::index_t` (`std::int64_t`); `Problem` is move-only, uses snake_case getters/setters (`set_n_clusters`, `fill_distance_matrix`, `dist_by_ind`, ...), and returns `ClusteringResult` from `cluster()`.
- Legacy `[[deprecated]]` v1.0.0 `Problem`/`DataLoader` aliases, `Problem` result-file writers (`cluster_and_process`, `writeClusters`, ...), and forwarding headers (`dtwc/{settings,parallelisation,timing}.hpp` $\to$ `dtwc/base/`) are removed; `load_folder`/`load_batch_file` take `LoadOptions`, and `init::random`/`Kmeanspp` require an explicit seed.
- `dtwBanded` deduces the element type from `vector`/`span`/`array` arguments (replacing `dtwFull`/`dtwFull_L`); headers reject `-ffinite-math-only` (`-fno-finite-math-only` required with `-ffast-math`).
- Stricter domain checks and typed `dtwc::Error` exceptions across `Problem`, `cdist`, `distance::`, and `dtwc_cl`: Sakoe-Chiba band enforces $|i - j| \le \text{band}$ across unequal series lengths (`band < -1` rejected; `0 <= band < |n - m|` raises `InvalidInput` on `Problem`/`cdist`/`cluster` and returns `DBL_MAX`/`sys.float_info.max`/`realmax` on pairwise `distance::dtw`), NaN/$\pm\infty$/empty series fail loudly before distance computation, and negative distance-matrix CSV entries require `--not-computed negative` (`NotComputed::Negative`).
- `dtwc_cl` requires `-i` and `-k`, rejects `i..j` cluster ranges, defaults to `-m auto` and `-o ./results`, writes `<name>_{labels,medoids,distance_matrix,silhouettes}.csv` plus `<name>_report.txt`, treats `.txt` as TSV by default, is built for x86-64-v3 in release archives and wheels (a source build targets the build machine, `DTWC_ARCH_LEVEL=native`) with the `fast` floating-point model (`DTWC_FP_MODEL`), links Gurobi only with `-DDTWC_ENABLE_GUROBI=ON`, and warns on deprecated v1 flag/CMake spellings.

## Notable bug-fixes

- Preserved distinct clusters for duplicate series (zero distance to another medoid) instead of assigning them to an earlier tied medoid; fixed `"Medoid initialisation"` log wording and `scores::silhouette`/`find_total_cost()` checks on unclustered or degenerate clusterings.
- Fixed `load_batch_file(..., start_row >= 1)` skipping series, `Ndata=0` reading entire folders, sorted regular-file folder traversal (skipping dotfiles), and silent partial reads/trailing non-numeric tokens on text files.
- Switched text I/O to binary reads with `fast_float` / `std::to_chars` (fixing Windows `Ctrl-Z` early EOF, bare `\r`, locale dependence, and UTF-8 paths) and invalidated cached matrices when `band` changes.

## Removed

- Removed Armadillo (`writeMatrix`/`readMatrix`, `Problem::distMat_t`), `Problem::resize()`, global folder/debug macros (`settings::root_folder`, `dtwc_folder`, `resultsPath`, `dataPath`, `settings::isDebug`, `settings::DEFAULT_BAND_LENGTH`), undocumented helpers (`dtwc::Range`, `Index`, `randGenerator`, public `dtwc::solver` helpers, `dtwc/types/element_types.hpp`), the `dtwc_main` demo binary (`examples/cpp/MIP_single.cpp` replaces it), and v1.0.0's unpublished `pybind11` binding (`python/py_main.cpp`, `setup.py`).

<br/><br/>
# DTWC v1.0.0

## New features
* HiGHS solver is added for open-source alternative to Gurobi (which is now not necessary for compilation and can be enabled by necessary flags). 
* Command line interface is added. 
* Documentation is improved (Doxygen website).

## Notable Bug-fixes
* Sakoe-Chiba band implementation is now more accurate. 

## API changes
* Replaced `VecMatrix<data_t>` class with `arma::Mat<data_t>`. 

## Dependency updates:
* Required C++ standard is reduced from C++20 to C++17 as it was causing `call to consteval function 'std::chrono::hh_mm_ss::_S_fractional_width' is not a constant expression` error for clang versions older than clang-15.
* `OpenMP` for parallelisation is adopted as `Apple-clang` does not support `std::execution`. 

## Developer updates: 
* The software is now being tested via Catch2 library. 
* Dependabot is added. 
* `CURRENT_ROOT_FOLDER` and `DTWC_ROOT_FOLDER` are seperated as DTW-C++ library can be included by other libraries. 

<br/><br/>
# DTWC v0.3.0

## New features
* UCR_test_2018 data integration for benchmarking. 

## Notable Bug-fixes
* N/A

## API changes
* DataLoader class is added for data reading. 
* `settings::resultsPath` is changed with `out_folder` member variable to have more flexibility. 
* `get_name` function added to remove `settings::writeAsFileNames` repetition)
* `std::filesystem::path operator+` was unnecessary and removed. 

<br/><br/>
# DTWC v0.2.0

A user interface is created for other people's use. 

## New features / updates
- Scores file with silhouette score is added. 
- `dtwFull_L` (L = light) is added for reducing memory requirements substantially.  

## API changes
- Problem class for a better interface. 
- `mip.hpp` and `mip.cpp` files are created to contain MIP functions.

## Notable Bug-fixes
* Gurobi better path finding in macOS. 
* TBB could not be used in macOS so it is now option with alternative thread-based parallelisation. 
* Time was showing wrong on macOS with std::clock. Therefore, moved to chrono library.

## Formatting: 
- Include a clang-format file. 

## Dependency updates
  * Required C++ standard is upgraded from C++17 to C++20. 

<br/><br/>
# DTWC v0.1.0

This is the initial release of DTWC. 

## Features
- Iterative algortihms for K-means and K-medoids 
- Mixed-integer programming solution support via YALMIP/MATLAB. 
- Support for `*.csv` files generated by Pandas.  

## Dependencies
  * A compiler with C++17 support. 
  * We require at least CMake 3.16.
