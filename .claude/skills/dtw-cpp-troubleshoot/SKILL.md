---
name: dtw-cpp-troubleshoot
description: Diagnose and fix DTWC++ v2.0 build, runtime, OpenMP, GPU (CUDA/Metal), memory-plan, and v1-migration issues.
---

# DTWC++ Troubleshoot

Run a live capability probe first rather than guessing configuration state.

## Step 1: System diagnostic

```python
import importlib.util, dtwcpp
print("version:", dtwcpp.__version__)
print("parallel:", dtwcpp.test.parallelisation())
print("gpu:", dtwcpp.gpu_available(), dtwcpp.gpu_info(), dtwcpp.test.gpu())
print("HIGHS_AVAILABLE:", dtwcpp.HIGHS_AVAILABLE, "highspy:", importlib.util.find_spec("highspy") is not None)
```

For C++/CLI check: `dtwc_cl --version` and `dtwc_cl -i <file> -k 2 -v`.

## Step 2: Common failures and fixes

- **`Illegal instruction` (SIGILL) on x86-64:** Prebuilt wheels and CLI archives require **x86-64-v3 (AVX2 + FMA)** (Intel Haswell 2013+, AMD Excavator 2015+). Rebuild from source targeting the host CPU or wait for matching ISA.
- **OpenMP conflict (`OMP: Error #15: libomp vs libiomp5`):** Python wheels bundle LLVM `libomp`. Importing PyTorch/MKL with Intel `libiomp5` in the same process can abort—run DTWC++ in a subprocess or separate environment.
- **macOS `clang-macos` OpenMP / libc++ mismatch:** Install `brew install libomp` and configure with `cmake --preset clang-macos` (avoids Homebrew LLVM libc++ ABI conflicts).
- **Windows MATLAB MEX hang on C++ exceptions:** When building with MATLAB R2025b (which preloads VS 2022 `vcruntime140_1.dll` 14.40), build `dtwc_mex` with Clang (`-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++`) rather than VS 2026 (`14.50`), so MEX emits `__CxxFrameHandler3` and links MATLAB's `libiomp5md.lib`.
- **`DeviceError` on GPU request:**
  - CUDA requires compute capability **>= 8.0** (Ampere A30/A100/RTX 30+); Metal runs on Apple Silicon macOS.
  - GPU kernels support Standard DTW on univariate `error`-strategy series (not `onebatch` or `tadpole`; `cpu+gpu` is CUDA-only). Pass `fallback=True` (`--fallback`) to run unsupported GPU requests on CPU with an explicit notice.
- **`InvalidInput` on band:** `band < -1` is rejected everywhere. For `0 <= band < |n - m|` (length difference), collection APIs (`cluster`, `cdist`, `compute_distance_matrix`, `Problem::fill_distance_matrix`) raise `InvalidInput`, whereas pairwise `dtw` returns the sentinel `sys.float_info.max` / `DBL_MAX` / `realmax`. Increase `band` or use `-1`.
- **Memory limit exceeded / `bad_alloc`:** Lower `--ram-limit` or use `--method clara`, `--dtype float32`, and/or `--matrix-dtype float32`. Arrow IPC streams through `clara` automatically in every build; native Parquet streaming in C++ / `dtwc_cl` requires configuring with `-DDTWC_ENABLE_ARROW=ON` (default `OFF`), or convert first via `dtwc-convert`.
- **`SolverError` in Python `method="mip"`:** Reinstall `dtwcpp` so `highspy>=1.8` is present, or use `method="lrcore"` (`--method lrcore`).
- **v1.0.0 API/CLI code stops compiling/running:** v2.0 removed deprecated C++ names (`set_numberOfClusters`, `dtwFull`, Armadillo `distMat`) and requires `-k`/`-i`. Either migrate via [Migration Guide](../../../docs/content/guides/migration.md) or check out the legacy `dtwcpp-v1` branch (`git checkout dtwcpp-v1`).
