# DTWC++ Benchmarks

Performance measurements on a laptop with:

- **CPU**: Intel Core i7-12800H (10 cores / 20 threads, 2.8 GHz base)
- **GPU**: NVIDIA GeForce RTX 3070 Laptop (5120 CUDA cores, 8 GB VRAM, CC 8.6)
- **OS**: Windows 11, MSVC 19.40, CUDA 12.2

## Final GPU Performance (FP32 Auto-Precision), historical: April 2026, pre-v2.0 prototype kernels

| N | L | GPU (ms) | CPU (ms) | **Speedup** | Kernel Used |
|---|---|---|---|---|---|
| 100 | 100 | **0.80** | 12.3 | **15x** | Register-tiled (TILE_W=4) |
| 50 | 500 | **5.68** | 89.7 | **16x** | Wavefront (persistent) |
| 100 | 500 | **20.3** | 320 | **16x** | Wavefront (persistent) |
| 200 | 500 | **80.0** | 1297 | **16x** | Wavefront (persistent) |
| 50 | 1000 | **20.8** | 356 | **17x** | Wavefront (persistent) |
| 100 | 1000 | **80.6** | 1330 | **17x** | Wavefront (persistent) |

## GPU Kernel Throughput by Series Length

*(Measured on the pre-v2.0 prototype kernels, now unified under `dtw_warptile_kernel` and `dtw_wavefront_fallback_kernel` in `dtwc/cuda/cuda_dtw.cu`.)*

| L | Gcells/sec | Historical Kernel | Key Technique |
|---|---|---|---|
| 100 | ~70 | Register-tiled `TILE_W=4` | Register tiling, `__shfl_sync` |
| 250 | ~75 | Register-tiled `TILE_W=8` | Register tiling, `__shfl_sync` |
| 500 | ~60 | Shared-mem wavefront | 3-buffer, persistent, preload |
| 1000 | ~63 | Shared-mem wavefront | 3-buffer, persistent |
| 2000 | ~68 | Wavefront (double-buffer) | Double-buffer, persistent |
| 4000 | ~74 | Wavefront (double-buffer) | Double-buffer, persistent |

Peak: **75 Gcells/sec** at L=250. Sustained >60 Gcells/sec across all lengths.

## Current CUDA Kernel Variants (`dtwc/cuda/`)

| Workload | Kernel Path | Kernel Function | Technique |
|---|---|---|---|
| L <= 32 | `warptile_w1` | `dtw_warptile_kernel<T, 1>` | Warp-shuffle DP, 8 warps/block |
| 32 < L <= 128 (or FP64 L > 32) | `warptile_w4` | `dtw_warptile_kernel<T, 4>` | Multi-pass border buffer + register tiling (`__shfl_sync`) |
| FP32, L > 128 | `warptile_w8` | `dtw_warptile_kernel<T, 8>` | 8-column warp register tiling + border buffer |
| Low pair parallelism (`L > 1024`) or border cap | `wavefront` / `wavefront_global` | `dtw_wavefront_fallback_kernel` | Anti-diagonal 3-buffer wavefront in shared or global memory |

## Running Benchmarks

```bash
# Build with CUDA + benchmarks
cmake -S . -B build \
  -DDTWC_BUILD_BENCHMARK=ON \
  -DDTWC_ENABLE_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j

# GPU vs CPU distance matrix
./build/bin/bench_cuda_dtw

# CPU DTW microbenchmarks
./build/bin/bench_dtw_baseline

# Python GPU benchmark
uv run python benchmarks/bench_cuda_python.py

# JSON output for plotting
./build/bin/bench_cuda_dtw --benchmark_format=json --benchmark_out=results/cuda.json
```

## Optimization History

| Date | Change | Throughput | vs CPU |
|---|---|---|---|
| Apr 01 | Baseline (1 thread/block) | 0.9 Gcells/s | 4x slower |
| Apr 01 | Anti-diagonal wavefront | 22 Gcells/s | 5-7x faster |
| Apr 02 | FP32 auto-precision | 50 Gcells/s | 15x faster |
| Apr 02 | Register-tiled kernel (L<=256) | 75 Gcells/s | 16x faster |
| Apr 02 | Persistent kernel + double-buffer | 74 Gcells/s (L=4000) | 17x faster |
| Apr 02 | On-device pairs + GPU matrix write | 70 Gcells/s (+36% small L) | 15-17x faster |

**85x kernel speedup** from baseline to final (0.9 -> 75 Gcells/s).
