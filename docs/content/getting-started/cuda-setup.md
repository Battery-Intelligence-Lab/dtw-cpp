---
title: CUDA Setup
weight: 4
---

# CUDA Setup

DTWC++ supports an optional CUDA backend for GPU acceleration. It is **optional** -- the core library builds and runs without it. This guide covers installation and CMake configuration.

## Requirements

| Feature | Minimum Version | Notes |
|---------|----------------|-------|
| CUDA | 12.0+ | The CUDA Toolkit that builds the backend |
| GPU | NVIDIA compute capability 8.0 or newer (Ampere, 2020: A30/A100/RTX 30 and later) | An older GPU is refused with `DeviceError` |

---

## CUDA Installation

### Windows

1. Download the CUDA Toolkit from [https://developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads).
   - Select: Windows > x86_64 > your Windows version > exe (local).
2. Run the installer with default options. This installs the `nvcc` compiler, cuBLAS, and other CUDA libraries.
3. Add CUDA to your system `PATH` if the installer did not do so automatically:
   ```
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin
   ```
   Replace `v12.x` with your installed version.
4. Verify:
   ```
   nvcc --version
   ```
   This should print the CUDA compilation tools version.
5. Verify that your GPU driver is installed and the GPU is detected:
   ```
   nvidia-smi
   ```

CMake finds CUDA via `enable_language(CUDA)` or `find_package(CUDAToolkit)`.

### Linux (Ubuntu / Debian)

**Option 1: NVIDIA repository (recommended -- provides the latest version)**

```bash
# For Ubuntu 22.04 (adjust URL for your version)
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y cuda-toolkit-12-6
```

**Option 2: Ubuntu packages (older version, simpler setup)**

```bash
sudo apt install -y nvidia-cuda-toolkit
```

This package is CUDA 12.0 on Ubuntu 24.04, which meets the 12.0 minimum above; Ubuntu 22.04 ships CUDA 11.5, which does not, so use Option 1 there.

After installation, ensure CUDA is on your `PATH`:

```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

Add these lines to your `~/.bashrc` to make them permanent.

> **Tip:** If `nvcc` is not on your PATH, set the `CUDA_PATH` environment variable:
> `export CUDA_PATH=/usr/local/cuda`
> CMake will use this to locate `nvcc` automatically.

Verify:
```bash
nvcc --version
nvidia-smi
```

### Linux (RHEL / CentOS / Fedora)

Follow the [NVIDIA CUDA installation guide for RHEL](https://developer.nvidia.com/cuda-downloads) to add the NVIDIA repository, then:

```bash
sudo dnf install -y cuda-toolkit-12-6
```

Set up `PATH` and `LD_LIBRARY_PATH` as described in the Ubuntu section above.

### macOS

CUDA is **not supported** on macOS. Apple dropped NVIDIA driver support starting with macOS 10.14 (Mojave). There is no workaround for CUDA: on a Mac the GPU backend is Metal (`DTWC_ENABLE_METAL`, on by default on Apple platforms; see [GPU backends](../../method/gpu-backends/)), and for CUDA you need a Linux or Windows machine with an NVIDIA GPU.

### Verify CMake Detection

After installing CUDA, confirm that CMake can find it:

```bash
cmake -S . -B build -DDTWC_ENABLE_CUDA=ON
```

Look for output like:
```
-- Found CUDAToolkit: /usr/local/cuda/include (found version "12.6.x")
```

---

## Building DTWC++ with CUDA

```bash
cmake -S . -B build -DDTWC_ENABLE_CUDA=ON
cmake --build build --config Release
```

By default `DTWC_CUDA_ARCH_LIST` builds multi-architecture binaries for `80-real;86-real;89-real;90` (Ampere through Hopper, plus PTX JIT for newer architectures). For a single GPU cluster, pass `-DCMAKE_CUDA_ARCHITECTURES=80` (for example, A100) to speed up compilation.

The CUDA backend accelerates distance matrix fills (including `cdist` / `cdist_f32` and `cpu+gpu` hybrid splitting) with the unified multi-pass `dtw_warptile_kernel` (`warptile_w1`, `warptile_w4`, `warptile_w8`) and anti-diagonal wavefront fallback, plus FastCLARA nearest-medoid reduction (`compute_medoid_argmin_cuda`) with `Auto`, `FP32`, or `FP64` precision and explicit `--fallback` (`Fallback`) support; see [GPU Backends](../../method/gpu-backends/) and [Devices](../../guides/devices/).

**What runs on CUDA vs CPU:** GPU kernels execute **univariate Standard DTW** with `missing_strategy = error` and `l1`, `euclidean`, or `squared_euclidean` pointwise metrics. Variants (`ddtw`, `wdtw`, `adtw`, `softdtw`, `msm`, `twe`), missing-data strategies, multivariate `ndim > 1`, `onebatch`, `tadpole`, and `--dtype float32` compute on CPU (pass `--fallback` / `fallback=True` to avoid `DeviceError`).

---

## Troubleshooting

### CUDA

| Problem | Cause | Fix |
|---------|-------|-----|
| `DTWC_ENABLE_CUDA=ON but there is no usable CUDA compiler` (or `Could NOT find CUDAToolkit`) in CMake | `nvcc` is not on PATH or not installed, or it cannot compile with this host compiler | Ensure `/usr/local/cuda/bin` is on your PATH and `nvcc --version` works, or set `CUDA_PATH`, or pass `-DCMAKE_CUDA_COMPILER=<path-to-nvcc>`. |
| `nvcc --version` works but CMake still fails | CMake too old to detect your CUDA version | Upgrade CMake to 3.26+ (required by DTWC++). |
| `nvidia-smi` shows driver but `nvcc` is missing | Only the GPU driver is installed, not the toolkit | Install the full CUDA Toolkit (the driver alone is not enough for compilation). |
| `DeviceError: ... DTWC++ was built with CUDA support, but no usable CUDA GPU was detected` | No NVIDIA GPU, or driver not loaded | Check `lspci \| grep -i nvidia`. Install or update the NVIDIA driver. To run the request on the CPU where there is no GPU, say so: `--fallback` (Python `fallback=True`, MATLAB `'Fallback', true`). |
| `DeviceError: CUDA device 0 has compute capability 7.5; DTWC++ needs 8.0 or newer` | The GPU predates Ampere | Use a GPU of compute capability 8.0 or newer, or `--device cpu`. |
| `DeviceError: CUDA error at <file>:<line> (<call>): <message>` | A CUDA runtime call failed; the text names the call and CUDA's own message | Act on CUDA's message; the file and line locate the call in `dtwc/cuda/`. |
| `[dtwc] warning: CUDA could not pin N bytes of host memory; the run continues on pageable memory, ...` on stderr | The CUDA runtime would not pin that many bytes of host memory for a staging buffer | Nothing is wrong with the result: the copies are slower (pageable memory serialises them). Free host memory and rerun if the speed matters. It prints once for each buffer. |
| CUDA not available on macOS | Apple does not ship NVIDIA drivers | No fix -- use Linux or Windows with an NVIDIA GPU. |
| `undefined reference to cudaXxx` | CUDA runtime not linked | Link `CUDA::cudart` (`find_package(CUDAToolkit)` in the consuming project). For `libcudart.so: cannot open shared object file` at run time, put `/usr/local/cuda/lib64` on `LD_LIBRARY_PATH`. |

### General Tips

- **Check your GPU's compute capability** at [https://developer.nvidia.com/cuda-gpus](https://developer.nvidia.com/cuda-gpus). DTWC++ requires compute capability 8.0 or higher.
- **Driver vs Toolkit**: The NVIDIA driver and CUDA Toolkit are separate installs. You need both. `nvidia-smi` shows the driver; `nvcc --version` shows the toolkit.
- **Multiple CUDA versions**: If you have multiple CUDA versions installed, set `CMAKE_CUDA_COMPILER` explicitly:
  ```bash
  cmake -S . -B build -DDTWC_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc
  ```
- **WSL2 with CUDA**: CUDA works under WSL2 with the Windows NVIDIA driver. Install only the CUDA Toolkit inside WSL (not the driver). See [NVIDIA's WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/).
