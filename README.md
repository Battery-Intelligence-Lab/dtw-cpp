DTW-C++
===========================
[![DOI](https://joss.theoj.org/papers/10.21105/joss.06881/status.svg)](https://doi.org/10.21105/joss.06881)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.13551469.svg)](https://doi.org/10.5281/zenodo.13551469)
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
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%28manylinux__2__28%29%20%7C%20macOS%20%7C%20Windows-blue.svg)](https://battery-intelligence-lab.github.io/dtw-cpp/getting-started/installation/)
[![](https://img.shields.io/badge/license-BSD--3--Clause-5AC451.svg)](https://github.com/Battery-Intelligence-Lab/dtw-cpp/blob/main/LICENSE)

> **Looking for DTWC++ v1.0.0?** Version 2.0 introduces breaking changes to the C++ API, CMake targets, and CLI defaults (see [migrating from v1.0.0 to 2.0](https://battery-intelligence-lab.github.io/dtw-cpp/guides/migration/)). To keep an existing v1 workflow unchanged, check out the [`dtwcpp-v1`](https://github.com/Battery-Intelligence-Lab/dtw-cpp/tree/dtwcpp-v1) branch (`git clone -b dtwcpp-v1 https://github.com/Battery-Intelligence-Lab/dtw-cpp.git` or `git checkout dtwcpp-v1`) or the `v1.0.0` tag.

Introduction
===========================
DTW-C++ is a high-performance C++20 library for Dynamic Time Warping (DTW) distance computation and time series clustering, with Python (`dtwcpp`), MATLAB (`+dtwc`), and CLI (`dtwc_cl`) interfaces. It combines parallel OpenMP/SIMD CPU kernels and NVIDIA CUDA / Apple Metal GPU backends with seven elastic distances (DTW, DDTW, WDTW, ADTW, Soft-DTW, MSM, TWE), missing-data and multivariate support, eight clustering algorithms (FastPAM, FastCLARA, OneBatchPAM, Lloyd k-medoids, hierarchical clustering, TADPole, and exact MIP / LR-core), DTW barycentres, and RAM-aware memory-mapped or streaming execution for large datasets. For walkthroughs and full reference, see the [Quick Start](https://battery-intelligence-lab.github.io/dtw-cpp/#60-second-cross-language-quickstart), [Examples](https://battery-intelligence-lab.github.io/dtw-cpp/getting-started/examples/), [Methods](https://battery-intelligence-lab.github.io/dtw-cpp/method/), [Mathematics](https://battery-intelligence-lab.github.io/dtw-cpp/math/), [UCR Benchmarks](https://battery-intelligence-lab.github.io/dtw-cpp/benchmarks/ucr/), and [Agent Skills](https://battery-intelligence-lab.github.io/dtw-cpp/getting-started/ai-skills/) on the [documentation website](https://battery-intelligence-lab.github.io/dtw-cpp/).

Installation
===========================
Install the Python package (Python 3.9–3.15+) with [`uv`](https://docs.astral.sh/uv/):

```bash
uv pip install dtwcpp
# or, inside a uv project:
uv add dtwcpp
```

See the [Installation guide](https://battery-intelligence-lab.github.io/dtw-cpp/getting-started/installation/) for `pip`, building from source, C++, MATLAB MEX, CUDA/Metal GPU setup, HPC builds, and all CMake options.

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
			<td style="text-align:center; vertical-align:top"><a href="https://github.com/beckyperriment"><img alt="Becky Perriment" src="https://avatars.githubusercontent.com/u/93582518?v=4?s=100" style="width:100px" /><br />
			<sub><strong>Becky Perriment</strong></sub></a><br />
			<a href="https://github.com/Battery-Intelligence-Lab/dtw-cpp/blob/main/develop/contributors.md#core-contributors">💡💻👀⚠️</a></td>
			<td style="text-align:center; vertical-align:top"><a href="https://github.com/ElektrikAkar"><img alt="Volkan Kumtepeli" src="https://avatars.githubusercontent.com/u/8674942?v=4?s=100" style="width:100px" /><br />
			<sub><strong>Volkan Kumtepeli</strong></sub></a><br />
			<a href="https://github.com/Battery-Intelligence-Lab/dtw-cpp/blob/main/develop/contributors.md#core-contributors">💡💻👀⚠️🚇🐢</a></td>
			<td style="text-align:center; vertical-align:top"><a href="http://howey.eng.ox.ac.uk"><img alt="David Howey" src="https://avatars.githubusercontent.com/u/2247552?v=4?s=100" style="width:100px" /><br />
			<sub><strong>David Howey</strong></sub></a><br />
			<a href="https://github.com/Battery-Intelligence-Lab/dtw-cpp/blob/main/develop/contributors.md#core-contributors">💡👀</a></td>
		</tr>
	</tbody>
</table>
<!-- markdownlint-restore --><!-- prettier-ignore-end --><!-- ALL-CONTRIBUTORS-LIST:END -->

AI Disclosure
===========================
In the development of v2 of this library, Claude Opus 5.5 and Gemini Carbon/Neon 4 were extensively used, particularly for writing GPU support, updating the documentation, and reviewing the entire codebase.
