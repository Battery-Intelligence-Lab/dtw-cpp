---
title: Installation
weight: 1
---

# Using DTW-C++

DTW-C++ can be used as a C++ library, from the command line, or via its Python and MATLAB bindings:

- Write a C++ program against the library, starting from `examples/cpp` (`-DDTWC_BUILD_EXAMPLES=ON`).
- Run the `dtwc_cl` command-line executable after building from source or unpacking a release archive.
- Link the `dtwc++` CMake target in an external C++ project via `add_subdirectory(dtw-cpp)` or [CPM](https://github.com/cpm-cmake/) (`dtwc++` links `dtwc_core`, the algorithms and the CSV/TSV and Arrow IPC readers; `dtwc_cli`, `dtwc::run` and `dtwc::cluster`; and, in a build with `-DDTWC_ENABLE_ARROW=ON`, `dtwc_io`, the Parquet reader: link `dtwc_core` alone for the algorithms without the others). DTW-C++ has no built-in data or results folder: pass your data paths to the loaders, and the directory of a result's files to `Result::save` (or, for a `Problem`, to `write_result_files`).

## CPU requirement

The Python wheels and the CLI archives of a release are built for x86-64-v3: an x86-64 CPU with AVX2 and FMA, which is Intel Haswell (2013) or later and AMD Excavator (2015) or later, so every Ryzen. On an older CPU they stop with an illegal-instruction error; some low-end Pentium, Celeron and Atom parts lack AVX2 whatever their date. Apple Silicon and Linux arm64 builds are not affected.

A build from source tunes for the machine it is built on (`-DDTWC_ARCH_LEVEL=native`, the default for C++ builds), so it runs only there and on CPUs that have the same instructions. `-DDTWC_ARCH_LEVEL=v3` builds for the floor above, which runs on every CPU that meets it; `-DDTWC_ARCH_LEVEL=v4` targets AVX-512. A Python build from source (`pip install .`) targets `v3` like the wheels; [Python Installation](#python-installation) shows how to tune it for the build machine.

## CLI release archives

A release's Windows archive (`dtwc-<version>-Windows-AMD64.zip`) holds two builds of the command line interface in `bin/`: `dtwc_cl.exe`, built by clang-cl, and `dtwc_cl_msvc.exe`, built by MSVC. In our tests, `dtwc_cl.exe` filled the distance matrices of equal-length series several times faster than `dtwc_cl_msvc.exe`, so we recommend `dtwc_cl.exe`; if it gives you trouble, `dtwc_cl_msvc.exe` takes the same arguments. Each runs from the unpacked folder without the Visual C++ Redistributable: `bin/` holds the runtime DLLs they import, the Visual C++ runtime and each one's OpenMP runtime (LLVM's `libomp.dll` for `dtwc_cl.exe`, MSVC's `vcomp140.dll` for `dtwc_cl_msvc.exe`).

The Linux CLI archive (`dtwc-<version>-Linux-x86_64.tar.gz`) is built with Clang inside a `manylinux_2_28` (AlmaLinux 8) container at `x86-64-v3` and bundles `libhighs` and LLVM's `libomp` under `lib/` (resolved via `$ORIGIN/../lib`). It runs on Linux distributions with `glibc >= 2.28` and `libstdc++` supporting `GLIBCXX_3.4.25` (such as RHEL/AlmaLinux/Rocky 8+, Ubuntu 20.04+, Debian 10+, and typical HPC compute nodes) without requiring a system OpenMP package.

The macOS CLI archive (Apple Silicon only, named by the same pattern: `dtwc-<version>-Darwin-arm64.tar.gz`) is built for macOS 13.3 or later and bundles the OpenMP runtime it links, as the Linux one does.

## Dependencies

Install before building from source:
- [CMake](https://cmake.org/) 3.26 or newer
- A C++20 compiler (GCC, Clang, or MSVC)
- [OpenMP](https://www.openmp.org/) (bundled with GCC and MSVC; for Clang on Linux install `libomp-<ver>-dev`, where `<ver>` is your Clang version; on macOS see [below](#macos))
- Gurobi (optional and off by default, free for academic use: HiGHS is the MIP solver unless you pass `-DDTWC_ENABLE_GUROBI=ON`, which stops with an error if Gurobi is not found; see installation guides for [Ubuntu](https://www.youtube.com/watch?v=yNmeG6Wom1o), [macOS](https://www.youtube.com/watch?v=ZcL-NmckTxQ), [Windows](https://www.youtube.com/watch?v=z7t0p5J9YcQ), and [further information](https://support.gurobi.com/hc/en-us/sections/360010017231-Platforms-and-Installation))

Fetched automatically via CPM when needed:
- [HiGHS](https://highs.dev/), the open-source MIP solver (`-DDTWC_ENABLE_HIGHS=ON`, default)
- [CLI11](https://github.com/CLIUtils/CLI11) (command-line parser)
- [cpuinfo](https://github.com/pytorch/cpuinfo) (`-DDTWC_ENABLE_CPUINFO=ON`; when `OFF`, CPU facts in `dtwc_cl -v` read `unknown`)
- [lz4](https://github.com/lz4/lz4) and [zstd](https://github.com/facebook/zstd) (compressed Arrow IPC input)
- [fkYAML](https://github.com/fktn-k/fkYAML) (`-DDTWC_ENABLE_YAML=ON`, YAML `--config` files)
- [llfio](https://github.com/ned14/llfio) with quickcpplib, outcome, span-lite, byte-lite, wg14_signals, and on Windows ntkernel-error-category (`-DDTWC_ENABLE_LLFIO=ON`, memory-mapped distance matrices)
- [Catch2](https://github.com/catchorg/Catch2/) (`-DDTWC_BUILD_TESTING=ON`) and [Google Benchmark](https://github.com/google/benchmark) (`-DDTWC_BUILD_BENCHMARK=ON`)
- [Apache Arrow](https://github.com/apache/arrow) (`-DDTWC_ENABLE_ARROW=ON`, when no system Arrow is found)

## Building from source

> **v1.0.0 compatibility:** Users who need v1.0.0 API or CLI compatibility can clone or switch to the `dtwcpp-v1` branch (`git clone -b dtwcpp-v1 https://github.com/Battery-Intelligence-Lab/dtw-cpp.git`, or tag `v1.0.0`). See [Migrating from v1.0.0 to 2.0](../../guides/migration/) for upgrading existing code.

Install the prerequisites for your operating system (below), then clone the repository (or download it as a [*.zip file](https://github.com/battery-intelligence-lab/dtw-cpp/archive/refs/heads/main.zip)) and build with CMake:

```bash
git clone https://github.com/battery-intelligence-lab/dtw-cpp.git
cd dtw-cpp
cmake -S . -B build -DDTWC_BUILD_TESTING=ON
cmake --build build --config Release -j4
cd build && ctest -C Release
```

From the repository root, `./build/bin/dtwc_cl` runs the command line interface. `-j4` runs four parallel build jobs; on a machine with more cores you may use up to twice the number of processors (on Linux, `-j$(( $(nproc) * 2 -1))`). If the program crashes, configure a Debug build for a better message: `cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug`, then `cmake --build build-debug` (`--config Debug` only selects the type with a Visual Studio generator). For further information on using CMake, see the [CMake guide](https://cmake.org/cmake/help/git-stage/index.html).

### Maintainer build (`DTWC_DEV_MODE=ON`)

```bash
cmake -S . -B build-dev -DCMAKE_BUILD_TYPE=Debug -DDTWC_DEV_MODE=ON -DDTWC_BUILD_TESTING=ON
cmake --build build-dev --config Debug -j
ctest --test-dir build-dev -C Debug
```

`ctest` runs the small tests, the ones GitHub runs on every push, where no test program may take more than 15 minutes. The large cases are hidden behind the Catch2 tag `[large]` and are run by hand, in a Release build:

```bash
./build/bin/dtwc_unit_algorithms "[large]"
./build/bin/test_thread_scratch "[large]"
```

`DTWC_DEV_MODE=ON` compiles the library, the CLI and the MIP solvers under the warning set of `cmake/CompilerWarnings.cmake` (`-Wall -Wextra -Wshadow -Wconversion -Wdouble-promotion` and more; `/W4` on MSVC), every warning an error. It also runs clang-tidy (the checks of `.clang-tidy`) over the project's C++ sources, the tests included, except with `cl` or `clang-cl`, whose command lines it misreads (a clang build checks the same sources), and caches the compiles with ccache; each is used only where it is installed, and configure warns of one that is missing. Sign conversions and sign comparisons are not warned about: int64 indices meet `size_t` containers throughout, by design. Third-party and vendored headers are system headers, which the warnings and checks skip. The build is clean with GCC 13, Clang 21 + clang-tidy 21, and MSVC 19.50. `cppcheck` runs only when asked (`-DDTWC_ENABLE_CPPCHECK=ON`): its findings are not cleared, so with warnings as errors that build fails.

To add sanitizer instrumentation in a developer build, pass `-DDTWC_DEV_MODE=ON` alongside the specific maintainer option you want, such as `-DDTWC_ENABLE_SANITIZER_ADDRESS=ON`. These options were spelled `dtwc_*` before 2.0; the old names still work for one release and warn.

### Linux (Debian / Ubuntu 20.04+)

DTWC++ requires CMake 3.26 or newer and a C++20-capable compiler. Distribution packages that do not meet those floors must be upgraded before configuring the project. Install a newer GCC or Clang when the distribution compiler is too old; CI builds with GCC 11 and 12 and Clang 16–19 (as well as Emscripten for WebAssembly SIMD128; maintainer builds also check GCC 13 and Clang 21; Windows CI checks MSVC, while release Windows wheels and `dtwc_cl.exe` are built with LLVM `clang-cl`).

```bash
sudo apt update
sudo apt install -y build-essential cmake-extras cmake
```

### macOS

Install the latest version of [Xcode](https://developer.apple.com/support/xcode/), then the command line tools, [Homebrew](https://brew.sh/), Ninja, and LLVM OpenMP:

```bash
xcode-select --install
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install cmake ninja libomp
brew link --force libomp
cmake --preset clang-macos -DDTWC_BUILD_TESTING=ON
cmake --build build --config Release -j
cd build && ctest -C Release
```

The `clang-macos` preset pins `/usr/bin/clang++` to avoid libc++ ABI conflicts when Homebrew LLVM is also installed. If OpenMP auto-detection fails, pass explicit hints:

```bash
cmake --preset clang-macos \
  -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp" \
  -DOpenMP_CXX_LIB_NAMES="omp" \
  -DOpenMP_omp_LIBRARY="$(brew --prefix libomp)/lib/libomp.dylib"
```

Gurobi is off by default; configure with `-DDTWC_ENABLE_GUROBI=ON` to link it. On macOS it installs to `/Library/gurobi<version>/macos_universal2/` — DTWC++ auto-detects standard install locations, or set `GUROBI_HOME` explicitly.

> **Building for other Macs:** Homebrew installs the `libomp` bottle built for your macOS
> release, and that release is its minimum, so a binary that bundles it will not start on an
> older macOS. The released wheels and CLI archives (macOS 13.3 or later) instead bundle a runtime
> built by `bash scripts/build_libomp_macos.sh <prefix>`; configure with
> `-DOpenMP_ROOT=<prefix> -DCMAKE_OSX_DEPLOYMENT_TARGET=13.3` to do the same.

### Windows

Install [CMake](https://cmake.org/download/#latest) and either MSVC/Clang via [Visual Studio Community](https://visualstudio.microsoft.com/vs/community/) (even if you do not use the IDE) or MinGW GCC via [Chocolatey](https://docs.chocolatey.org/en-us/choco/setup/#non-administrative-install) (`choco install mingw`), then select your generator:

```bash
cmake -S . -B build -G "MinGW Makefiles"        # if you use MinGW GCC
cmake -S . -B build -G "Visual Studio 17 2022"  # if you use Visual Studio's compiler
cmake --build build --config Release -j4
```

Keep the Windows build path short (e.g. `C:\b`), or pass `-DDTWC_ENABLE_LLFIO=OFF` if you only need in-RAM clustering without `.dtwm` memory mapping (`llfio`/`ntkernel-error-category` FetchContent paths otherwise approach Windows' 260-char `MAX_PATH`). When building MATLAB MEX against MATLAB R2025b on Windows, use LLVM Clang + Ninja rather than VS 2026 (`MSVC 19.50`); see [MATLAB Bindings](matlab.md). External C++ consumers linking only `dtwc_core`/`dtwc_cli` without HiGHS MIP can pass `-DDTWC_ENABLE_HIGHS=OFF` to cut configure/build time significantly.

Visual Studio Community can also [open the folder directly](https://docs.microsoft.com/en-us/visualstudio/ide/develop-code-in-visual-studio-without-projects-or-solutions?view=vs-2019), without using CMake.

## Python Installation

We recommend [`uv`](https://docs.astral.sh/uv/) for Python (`requires-python >= 3.9`, `numpy >= 1.26`, `highspy >= 1.8`):

```bash
uv pip install dtwcpp
# or with pip:
pip install dtwcpp
```

From a local checkout, or for development and testing:

```bash
uv pip install .
# editable install with test dependencies:
uv pip install -e ".[test]"
pytest tests/python/ -v
```

`pip install .` works too — both use `pyproject.toml` (scikit-build-core + nanobind). Wheels target Python 3.9–3.15+ across Linux (`x86_64`, `aarch64`), macOS (`arm64`), and Windows (`AMD64`), using the `cp312-abi3` stable ABI for Python 3.12+ (and per-version wheels for 3.9–3.11). The wheel links no HiGHS: exact MIP clustering (`method="mip"`) solves with `highspy`, which `dtwcpp` installs automatically.

`result.plot()` needs `matplotlib`, Parquet files need `pyarrow` and HDF5 files need `h5py`. They are extras:

```bash
pip install "dtwcpp[plot,parquet,hdf5]"
```

The wheels carry LLVM's OpenMP runtime (`libomp`) on every platform. A process that also loads Intel's OpenMP runtime (`libiomp5`, as PyTorch and MKL builds do) can abort with "OMP: Error #15"; keep such work in a separate process.

To build from source with GPU support:

```bash
uv pip install . --config-settings=cmake.define.DTWC_ENABLE_CUDA=ON
```

A build from source targets x86-64-v3 like the wheels (see [CPU requirement](#cpu-requirement)). To tune it for the machine it is built on instead:

```bash
uv pip install . --config-settings=cmake.define.DTWC_ARCH_LEVEL=native
```

### Platforms without a wheel

The wheels are for Linux x86_64 and aarch64 (glibc 2.27 or newer), Windows x86_64 and Apple Silicon Macs (macOS 13.3 or newer). There is none for Intel Macs, musl Linux (Alpine), Windows on ARM or free-threaded Python. There `pip install dtwcpp` builds the source distribution, which needs a C++20 compiler, OpenMP and network access (the build downloads pinned sources, llfio and cpuinfo among them). CI builds none of these four, so treat them as untested.

On an Intel Mac (macOS 13.3 or newer), install LLVM's OpenMP runtime first and point CMake at it (this route is untested too):

```bash
brew install libomp
OpenMP_ROOT=$(brew --prefix libomp) pip install dtwcpp
```

## GPU Acceleration

GPU acceleration is optional. For NVIDIA GPUs on Linux or Windows (`-DDTWC_ENABLE_CUDA=ON`), see [CUDA Setup](cuda-setup.md). On macOS, CUDA is unavailable and the GPU backend is Metal (`-DDTWC_ENABLE_METAL`, on by default on Apple platforms; see [GPU backends](../../method/gpu-backends/)).

## HPC / Supercomputer builds

DTW-C++ targets heterogeneous HPC clusters with a mix of CPU and GPU generations (see also [SLURM clusters](slurm.md)).

**Portable CPU build** — safe for all modern HPC CPUs (Broadwell, Haswell, Cascade Lake, Sapphire/Emerald Rapids, Rome, Genoa, Turin). Compile once on the login node, run on any compute node:

```bash
cmake -S . -B build -DDTWC_ARCH_LEVEL=v3
cmake --build build --config Release -j
```

**AVX-512 build** — for homogeneous clusters with Cascade Lake Xeon, Sapphire/Emerald Rapids, Genoa, or Turin nodes:

```bash
cmake -S . -B build -DDTWC_ARCH_LEVEL=v4
cmake --build build --config Release -j
```

**CUDA multi-arch build** — the CUDA backend needs an NVIDIA GPU of compute capability 8.0 or newer (Ampere, 2020: A30/A100/RTX 30 and later) and refuses an older one with `DeviceError`. The default build covers them all. To target specific GPUs:

```bash
# Default: A30/A100, RTX 30, Ada/L40S, H100 (sm 80/86/89/90), plus PTX that later GPUs compile at load
cmake -S . -B build -DDTWC_ENABLE_CUDA=ON

# Single-arch build for A100-only cluster (faster compile):
cmake -S . -B build -DDTWC_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80

# Override the default list if a narrower fleet is required:
cmake -S . -B build -DDTWC_ENABLE_CUDA=ON -DDTWC_CUDA_ARCH_LIST="80;90"
```

**OpenMP on many-core NUMA nodes** (e.g. 288-core AMD Turin): bind threads to cores to avoid cross-NUMA memory traffic:

```bash
export OMP_NUM_THREADS=288
export OMP_PROC_BIND=close
export OMP_PLACES=cores
./build/bin/dtwc_cl --help
```

## All CMake options

A `DTWC_ENABLE_*` option set ON whose dependency is missing stops the configure with an error that names the option; nothing is turned off silently. Defaults are the ones every platform can honour.

| Option | Default | Description |
|--------|---------|-------------|
| `DTWC_BUILD_EXAMPLES` | OFF | Build example programs |
| `DTWC_BUILD_TESTING` | OFF | Build unit tests (Catch2) |
| `DTWC_BUILD_BENCHMARK` | OFF | Build benchmarks (Google Benchmark) |
| `DTWC_BENCHMARK_PMU` | OFF | PMU counters in the benchmarks (Google Benchmark with libpfm4): bare-metal Linux with `DTWC_BUILD_BENCHMARK` only, an error elsewhere |
| `DTWC_BUILD_PYTHON` | OFF | Build Python bindings (nanobind) |
| `DTWC_BUILD_MATLAB` | OFF | Build MATLAB MEX bindings |
| `DTWC_DEV_MODE` | OFF | Maintainer build: warnings as errors, clang-tidy and ccache where installed, and sanitizer options exposed |
| `DTWC_ALLOW_SEQUENTIAL` | OFF (ON under Emscripten) | Explicitly permit a build without OpenMP; otherwise missing OpenMP is an error |
| `DTWC_ENABLE_CUDA` | OFF | Enable CUDA GPU acceleration (an error without `nvcc`, and on macOS) |
| `DTWC_ENABLE_METAL` | ON on Apple platforms, OFF elsewhere | Enable the Metal backend (an error off Apple platforms) |
| `DTWC_ENABLE_ARROW` | OFF | Enable Parquet I/O through Apache Arrow C++ (system packages or CPM); Arrow IPC needs no Arrow C++. An error with `DTWC_BUILD_PYTHON` or `DTWC_BUILD_MATLAB`, which read Parquet through `pyarrow` and `parquetread` |
| `DTWC_ENABLE_LLFIO` | ON (OFF under Emscripten) | Enable llfio-backed memory-mapped distance matrices |
| `DTWC_ENABLE_CPUINFO` | ON (OFF under Emscripten) | CPU model, cores and SIMD extensions in machine facts (`dtwc_cl -v` and run report); without it they read `unknown` |
| `DTWC_ENABLE_YAML` | ON | Accept YAML as well as TOML config files (fkYAML, header-only) |
| `DTWC_ENABLE_GUROBI` | OFF | Link the Gurobi MIP solver (needs an install, see `GUROBI_HOME`; the binary then needs the Gurobi library to load) |
| `DTWC_ENABLE_HIGHS` | ON | Enable HiGHS MIP solver (optional) |
| `DTWC_REPRODUCIBLE_BUILD` | OFF | Strip source/build paths from supported compiler outputs |
| `DTWC_FP_MODEL` | `fast` | Floating-point policy of optimised builds: `fast` (selected relaxations, never `-ffinite-math-only`) or `strict` (none). Governs C++ code only; CUDA and Metal kernels keep their compilers' defaults |
| `DTWC_ARCH_LEVEL` | `""` | CPU target of x86-64 builds: `native` (`-march=native`; default for C++ builds), `v3` (x86-64-v3: AVX2+FMA, default for Python builds and release artefacts), `v4` (AVX-512). arm64 takes no flag from `v3` |
| `DTWC_CUDA_ARCH_LIST` | `80-real;86-real;89-real;90` | CUDA architectures when `CMAKE_CUDA_ARCHITECTURES` is not set (compute capability 8.0 is the floor) |

## Visual Studio Code

Install [Visual Studio Code](https://code.visualstudio.com/download) with the `C/C++ Extension Pack` and `CMake Tools` extensions, open the `dtw-cpp` folder, select a 64-bit kit when prompted, and build `dtwc_cl` or an example target (`-DDTWC_BUILD_EXAMPLES=ON`).

## Importing as a library

For a standalone CMake consumer template, see [`examples/cpp/example_project`](https://github.com/Battery-Intelligence-Lab/dtw-cpp/tree/main/examples/cpp/example_project).
