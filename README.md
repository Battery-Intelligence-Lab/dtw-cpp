DTW-C++
===========================
[![DOI](https://joss.theoj.org/papers/10.21105/joss.06881/status.svg)](https://doi.org/10.21105/joss.06881)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.13551468-blue.svg)](https://doi.org/10.5281/zenodo.13551468)
[![Website](https://img.shields.io/website?url=https%3A%2F%2Fbattery-intelligence-lab.github.io%2Fdtw-cpp%2F)](https://battery-intelligence-lab.github.io/dtw-cpp/)

[![Ubuntu unit](https://github.com/Battery-Intelligence-Lab/dtw-cpp/workflows/Ubuntu%20unit/badge.svg)](https://github.com/Battery-Intelligence-Lab/dtw-cpp/actions)
[![macOS unit](https://github.com/Battery-Intelligence-Lab/dtw-cpp/workflows/macOS%20unit/badge.svg)](https://github.com/Battery-Intelligence-Lab/dtw-cpp/actions)
[![Windows unit](https://github.com/Battery-Intelligence-Lab/dtw-cpp/workflows/Windows%20unit/badge.svg)](https://github.com/Battery-Intelligence-Lab/dtw-cpp/actions)
[![Python tests](https://github.com/Battery-Intelligence-Lab/dtw-cpp/actions/workflows/python-tests.yml/badge.svg)](https://github.com/Battery-Intelligence-Lab/dtw-cpp/actions/workflows/python-tests.yml)
[![Native release archives](https://github.com/Battery-Intelligence-Lab/dtw-cpp/actions/workflows/release-artifacts.yml/badge.svg)](https://github.com/Battery-Intelligence-Lab/dtw-cpp/actions/workflows/release-artifacts.yml)
[![codecov](https://codecov.io/gh/Battery-Intelligence-Lab/dtw-cpp/branch/main/graph/badge.svg)](https://codecov.io/gh/Battery-Intelligence-Lab/dtw-cpp)

![Contributors](https://img.shields.io/github/contributors/Battery-Intelligence-Lab/dtw-cpp)
![Last update](https://img.shields.io/github/last-commit/Battery-Intelligence-Lab/dtw-cpp/main)
![Issues](https://img.shields.io/github/issues/Battery-Intelligence-Lab/dtw-cpp)
![Forks](https://img.shields.io/github/forks/Battery-Intelligence-Lab/dtw-cpp)
![Stars](https://img.shields.io/github/stars/Battery-Intelligence-Lab/dtw-cpp)

![GitHub all releases](https://img.shields.io/github/downloads/Battery-Intelligence-Lab/dtw-cpp/total)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20macOS%20%7C%20Windows-blue.svg)](https://battery-intelligence-lab.github.io/dtw-cpp/getting-started/installation/)
[![](https://img.shields.io/badge/license-BSD--3--Clause-5AC451.svg)](https://github.com/Battery-Intelligence-Lab/dtw-cpp/blob/main/LICENSE)

> **Looking for DTWC++ v1.0.0?** Version 2.0 introduces breaking changes to the C++ API, CMake targets, and CLI defaults (see [migrating from v1.0.0 to 2.0](https://battery-intelligence-lab.github.io/dtw-cpp/guides/migration/)). To keep an existing v1 workflow unchanged, check out the [`dtwcpp-v1`](https://github.com/Battery-Intelligence-Lab/dtw-cpp/tree/dtwcpp-v1) branch (`git clone -b dtwcpp-v1 https://github.com/Battery-Intelligence-Lab/dtw-cpp.git` or `git checkout dtwcpp-v1`) or the `v1.0.0` tag.

Introduction
===========================
DTW-C++ is a C++20 library for Dynamic Time Warping (DTW) distances and time series clustering. `pip install dtwcpp` gives you the Python package. The C++ library and the MATLAB interface (`+dtwc`) are built from source, and the command line tool (`dtwc_cl`) also comes in the release archives (see Installation below).

It offers seven elastic distances (DTW, DDTW, WDTW, ADTW, Soft-DTW, MSM, TWE), multivariate series and missing data, eight clustering algorithms (FasterPAM, FastCLARA, OneBatchPAM, Lloyd k-medoids, hierarchical clustering, TADPole, and exact MIP and LR-core), DTW barycentres, and memory-mapped distance matrices for large datasets. The CPU kernels run in parallel with OpenMP and SIMD; there are also GPU back ends for NVIDIA CUDA (built from source) and Apple Metal (macOS).

For walkthroughs and full reference, see the [Quick Start](https://battery-intelligence-lab.github.io/dtw-cpp/#60-second-cross-language-quickstart), [Examples](https://battery-intelligence-lab.github.io/dtw-cpp/getting-started/examples/), [Methods](https://battery-intelligence-lab.github.io/dtw-cpp/method/), [Mathematics](https://battery-intelligence-lab.github.io/dtw-cpp/math/), [UCR Benchmarks](https://battery-intelligence-lab.github.io/dtw-cpp/benchmarks/ucr/), and [Agent Skills](https://battery-intelligence-lab.github.io/dtw-cpp/getting-started/ai-skills/) on the [documentation website](https://battery-intelligence-lab.github.io/dtw-cpp/).

Installation
===========================

```bash
pip install dtwcpp
# or: uv pip install dtwcpp    (inside a uv project: uv add dtwcpp)
```

The wheels cover Python 3.9 to 3.15 on:

| Platform | Needs | GPU |
| --- | --- | --- |
| Linux x86_64, aarch64 | glibc 2.27 or newer | none (build from source for CUDA) |
| Windows x86_64 | | none (build from source for CUDA) |
| macOS arm64 (Apple Silicon) | macOS 13.3 or newer | Metal |

* On x86-64 the CPU must have AVX2 and FMA (Intel 2013, AMD 2015, or later). On an older CPU, or an emulator without them, `dtwcpp` stops with an illegal-instruction error.
* There is no wheel for Intel Macs, musl Linux (Alpine), Windows on ARM or free-threaded Python. There `pip` builds from the source distribution, which needs a C++20 compiler, OpenMP and network access.
* The `dtwc_cl` command line tool is not part of the Python package: take a [release archive](https://github.com/Battery-Intelligence-Lab/dtw-cpp/releases) or build from source.
* `result.plot()` needs `matplotlib`, Parquet files need `pyarrow` and HDF5 files need `h5py`: `pip install "dtwcpp[plot,parquet,hdf5]"`.

See the [Installation guide](https://battery-intelligence-lab.github.io/dtw-cpp/getting-started/installation/) for building from source, C++, MATLAB, CUDA and HPC setups.

Quick example
===========================

```python
import numpy as np
import dtwcpp

# 12 series of 50 samples in three groups; series may also have different lengths.
t = np.linspace(0, 1, 50)
rng = np.random.default_rng(0)
shapes = [np.sin(2 * np.pi * t), np.sin(6 * np.pi * t), 4 * t]
X = [s + 0.1 * rng.standard_normal(t.size) for s in shapes for _ in range(4)]

result = dtwcpp.cluster(X, k=3, band=5)

print(result.labels)               # [2 2 2 2 1 1 1 1 0 0 0 0]
print(result.medoids)              # [11  6  2]
print(result.cost)                 # 36.316...
print(result.score("silhouette"))  # 0.891...
# result.plot()                    # 2-D map of the distances (needs matplotlib)
```

Citation
===========================

APA style:
```
Kumtepeli, V., Perriment, R., & Howey, D. A. (2024). DTW-C++: Fast dynamic time warping and clustering of time series data. Journal of Open Source Software, 9(101), 6881. https://doi.org/10.21105/joss.06881
```

BibTeX:
```
@article{Kumtepeli2024,
author = {Kumtepeli, Volkan and Perriment, Rebecca and Howey, David A.},
doi = {10.21105/joss.06881},
journal = {Journal of Open Source Software},
month = sep,
number = {101},
pages = {6881},
title = {{DTW-C++: Fast dynamic time warping and clustering of time series data}},
url = {https://joss.theoj.org/papers/10.21105/joss.06881},
volume = {9},
year = {2024}
}
```

Contributors
===========================
<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section --><!-- prettier-ignore-start --><!-- markdownlint-disable -->
<table>
	<tbody>
		<tr>
			<td style="text-align:center; vertical-align:top"><a href="https://github.com/beckyperriment"><img alt="Becky Perriment" src="https://avatars.githubusercontent.com/u/93582518?v=4&s=100" width="100" /><br />
			<sub><strong>Becky Perriment</strong></sub></a><br />
			<a href="https://github.com/Battery-Intelligence-Lab/dtw-cpp/blob/main/develop/contributors.md#core-contributors">💡💻👀⚠️</a></td>
			<td style="text-align:center; vertical-align:top"><a href="https://github.com/ElektrikAkar"><img alt="Volkan Kumtepeli" src="https://avatars.githubusercontent.com/u/8674942?v=4&s=100" width="100" /><br />
			<sub><strong>Volkan Kumtepeli</strong></sub></a><br />
			<a href="https://github.com/Battery-Intelligence-Lab/dtw-cpp/blob/main/develop/contributors.md#core-contributors">💡💻👀⚠️🚇🐢</a></td>
			<td style="text-align:center; vertical-align:top"><a href="http://howey.eng.ox.ac.uk"><img alt="David Howey" src="https://avatars.githubusercontent.com/u/2247552?v=4&s=100" width="100" /><br />
			<sub><strong>David Howey</strong></sub></a><br />
			<a href="https://github.com/Battery-Intelligence-Lab/dtw-cpp/blob/main/develop/contributors.md#core-contributors">💡👀</a></td>
		</tr>
	</tbody>
</table>
<!-- markdownlint-restore --><!-- prettier-ignore-end --><!-- ALL-CONTRIBUTORS-LIST:END -->

AI Disclosure
===========================
In the development of v2 of this library, Claude Opus 5.5 and Gemini Carbon/Neon 4 were extensively used, particularly for writing GPU support, updating the documentation, and reviewing the entire codebase.
