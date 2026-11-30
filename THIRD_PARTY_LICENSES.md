# Third-party notices for DTWC++ distributions

DTWC++ itself is BSD-3-Clause; see `LICENSE`. This file is the attribution notice for the
third-party code that is **compiled into, or shipped beside, a binary artefact or source package we distribute**.
It is included in every binary artefact and source distribution:

- the native CLI archives (`dtwc-<version>-<system>-<arch>.tar.gz` / `.zip`), at
  `share/doc/dtwc/THIRD_PARTY_LICENSES.md`;
- the Python wheels and sdist (`dtwcpp`), via `license-files` in `pyproject.toml`;
- the MATLAB MEX builds and CI artefacts (`dtwc-mex-*`), installed via `--component matlab` alongside `LICENSE`, `nanoarrow/`, and `fast_float/` under `matlab/`.

A machine-generated developer inventory target (`write-licenses` → `third_party.txt`) can be built locally,
but release archives do not ship it because it omits case-sensitive/header-only notices;
**this file** is the authoritative record of our third-party obligations. Where the two disagree, this file governs.

## What is in which artefact

| Component | Version | Licence | CLI archive & MATLAB MEX | Python wheel / sdist |
| --- | --- | --- | --- | --- |
| Apache Arrow nanoarrow, its IPC extension and flatcc | 0.8.0 | Apache-2.0 (four flatcc headers MIT or BSD-3-Clause) | yes — vendored, compiled in | yes (wheel & sdist) |
| lz4 (its library, `lib/`, including `xxhash.c`) | 1.11.1 | BSD-2-Clause | yes — compiled in | yes (wheel) |
| Zstandard (its decoder, including `xxhash.c`) | 1.6.0 | BSD-3-Clause | yes — compiled in | yes (wheel) |
| fast_float | 8.4.0 | Apache-2.0 **OR** MIT **OR** BSL-1.0 | yes — vendored, compiled in | yes (wheel & sdist) |
| HiGHS (incl. vendored `pdqsort` under zlib) | 1.16.0 | MIT (`pdqsort`: zlib) | CLI: `lib/libhighs.*` (Unix shared / Win static); MEX: static | no — the wheel links no HiGHS; `method="mip"` solves with highspy, a dependency of dtwcpp that the wheel does not contain |
| CLI11 | 2.7.2 | BSD-3-Clause | yes — headers compiled in | yes (wheel — module links `dtwc::run`) |
| fkYAML | 0.5.0 | MIT | CLI: yes when `DTWC_ENABLE_YAML=ON` (default); MEX CI: `OFF` | no — the wheels are built with `DTWC_ENABLE_YAML=OFF` |
| nanobind (excl. `tsl::robin_map` below) | ≥ 2.4.0 | BSD-3-Clause | no | yes (wheel — runtime & headers compiled in) |
| `tsl::robin_map` (vendored inside nanobind) | ≥ 0.6.x (via nanobind) | MIT | no | yes (wheel — compiled into `_dtwcpp_core` via `nb_internals.h`) |
| LLVM OpenMP runtime (`libomp`, incl. legacy Intel & `ittnotify`) | 23.1.1 (Linux wheels: AlmaLinux 8's, see note below) | Apache-2.0 WITH LLVM-exception; Legacy UIUC/NCSA **OR** MIT; `ittnotify`: BSD-3-Clause | macOS CLI — `lib/`; Windows CLI — `bin/libomp.dll`; Linux CLI — `lib/` (AlmaLinux 8's `libomp`, as the wheels); MEX — MATLAB's runtime (unbundled) | macOS wheels — `delocate`; Linux wheels — `dtwcpp.libs/` (`auditwheel`); Windows wheels — `dtwcpp.libs/` (`delvewheel`) |
| Microsoft Visual C++ runtime (`msvcp140*`, `vcruntime140*`, `concrt140`) and its OpenMP runtime (`vcomp140`) | that of the Visual Studio that built the artefact | Microsoft Distributable Code — see below | Windows CLI only — `bin/`, beside `dtwc_cl.exe` and `dtwc_cl_msvc.exe`; `vcomp140` for `dtwc_cl_msvc.exe` only | Windows wheels — `msvcp140` in `dtwcpp.libs/`, bundled by `delvewheel` |
| llfio, quickcpplib, outcome, ntkernel-error-category (Windows) | pinned commits | Apache-2.0 **OR** BSL-1.0 | yes — headers compiled in (`DTWC_ENABLE_LLFIO=ON`) | yes (wheel — headers compiled in) |
| wg14_signals (llfio's signal guard) | pinned commit | Apache-2.0 | as llfio | as llfio |
| Verstable (vendored inside `wg14_signals`) | 2.1.1 | MIT | Linux & macOS — header compiled into `dtwc_core` | Linux & macOS wheels — header compiled into `_dtwcpp_core` |
| span-lite, byte-lite (via quickcpplib) | pinned commits | BSL-1.0 | as llfio | as llfio |
| cpuinfo (pytorch/cpuinfo) | pinned commit | BSD-2-Clause | yes — compiled in (`DTWC_ENABLE_CPUINFO=ON`) | yes (wheel — module links `dtwc_cli`) |
| CPM.cmake | 0.43.2 | MIT | source tree only (`cmake/CPM.cmake`, `examples/cpp/example_project/CPM.cmake`) | yes (sdist only; build-time helper) |

**Not redistributed**, and therefore not covered here: Catch2 (BSL-1.0) and google/benchmark
(Apache-2.0), which are test- and benchmark-only; libpfm4 (MIT), which google/benchmark links only
when `DTWC_BENCHMARK_PMU=ON` — a bare-metal Linux benchmarking build, never a released artefact;
CPMLicenses.cmake (MIT), which is a fetched build-time CMake helper; Apache Arrow C++
(Apache-2.0), which is opt-in and linked only if a user builds against their own installation or the copy CPM builds from source; and
Gurobi, which is proprietary, supplied by the user under their own licence, and never bundled.
Website documentation assets (Hugo RTD theme `bil-hugo-rtd-theme` BSD-3-Clause, Pagefind search indexer MIT, Lato OFL-1.1, Roboto Slab Apache-2.0, Doxygen Awesome MIT, GitHub Corners MIT)
carry their own licence files and notices under `docs/` or are fetched at documentation-build time.

**Note on the OpenMP runtime.** On Windows, which ships no OpenMP runtime, the wheels and the
archive's `dtwc_cl.exe`, which clang-cl builds, carry LLVM's `libomp.dll`; the archive's
`dtwc_cl_msvc.exe`, which MSVC builds, has MSVC's `vcomp140.dll` beside it, with the Visual C++
runtime, as Microsoft's Distributable Code (section below). On macOS, and in both the Linux wheels
and the Linux CLI archive, we bundle LLVM's `libomp` too.
LLVM's `libomp` is Apache-2.0 WITH LLVM-exception; its terms are reproduced below. For macOS the
release workflows build it unmodified from the LLVM 23.1.1 source release
(`scripts/build_libomp_macos.sh`, SHA-256-pinned) for the artefacts' minimum macOS; the Windows wheels
and archive take `bin/libomp.dll` from LLVM 23.1.1's official release binary for Windows x64,
unmodified (`scripts/fetch_llvm_windows.sh`, SHA-256-pinned), whose clang-cl compiles them. Both the
Linux wheels and the Linux CLI archive are compiled with Clang inside a `manylinux_2_28` (AlmaLinux 8)
container and bundle AlmaLinux 8's AppStream `libomp` package, as AlmaLinux builds it (`auditwheel`
copies it into `dtwcpp.libs/` for the wheels, and CMake installs it into `lib/` for the CLI archive).
Its version is AlmaLinux's current one, not pinned by us (LLVM 22.1.8 in November 2026). We
deliberately never redistribute GCC's `libgomp`, which is GPL-3.0 WITH GCC-exception.

---

## Apache Arrow nanoarrow 0.8.0 — Apache-2.0

A namespaced amalgamation of nanoarrow (`nanoarrow.h`, `nanoarrow.c`), its IPC extension (`nanoarrow_ipc.h`,
`nanoarrow_ipc.c`) and the flatcc runtime that reads Arrow IPC messages (`flatcc.c`, `flatcc/`) are vendored at
`dtwc/extern/nanoarrow/` and compiled unconditionally into `dtwc++`. They are the ASF release archive
`apache-arrow-nanoarrow-0.8.0.tar.gz` bundled, unmodified, by its own
`ci/scripts/bundle.py --symbol-namespace DtwcNanoarrow --with-ipc --with-flatcc`. SHA-512 of the archive, as the ASF
publishes it, and SHA-256 of each bundled file as committed (LF line ends):

```
98f9f4c8dada0175e39e02d2baa01d0f63ad94636925cd289cbffa423de26bf0ede437aaa1ec10ff91e7d375e72cfddd950d040602520ab7891ab4c6337ce4f7  apache-arrow-nanoarrow-0.8.0.tar.gz
46b9c6e2b3d98e344dab0e537fe8b595e4baf34c81955bdbb9e3304b83814556  nanoarrow.h
647bcf7fe799815acf7263e9969a93c2f3a64bf3f49b8b5bfd3845c2e134fe01  nanoarrow.c
da83285ce5deb36f9680917899cf0cc688d6853af88d6fe696aef5c6c89cdd87  nanoarrow_ipc.h
ee1b5db2899bd568423f9ec816ad6027f053a68a306b842995e2e6937ed9c503  nanoarrow_ipc.c
5f5c30467b76b1fa4c287b23a5de885cf4a95b79a60dcd75df29a4818d64f918  flatcc.c
```

The complete Apache License 2.0 text, as distributed by the project, is shipped alongside this file,
together with the upstream `NOTICE.txt` — in the CLI archive at `share/doc/dtwc/nanoarrow/`, and in
the wheel under `dtwcpp-<version>.dist-info/licenses/dtwc/extern/nanoarrow/`. Its `LICENSE.txt` also names flatcc
(Apache-2.0, Copyright 2015-2023 Mikkel F. Jørgensen, dvide.com). The attribution notice
required by Apache-2.0 §4(d) is reproduced here in full:

```
Apache Arrow nanoarrow
Copyright 2023 The Apache Software Foundation

This product includes software developed at
The Apache Software Foundation (http://www.apache.org/).
```

Four of flatcc's portability headers carry their own terms, kept in each file. `flatcc/portable/punaligned.h`
(Copyright (c) 2016), `pmemaccess.h` and `prestrict.h` (Copyright (c) 2024), all Mikkel Fahnøe Jørgensen, dvide.com,
are MIT:

```
(MIT License)
Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:
- The above copyright notice and this permission notice shall be included in
  all copies or substantial portions of the Software.
- The Software is provided "as is", without warranty of any kind, express or
  implied, including but not limited to the warranties of merchantability,
  fitness for a particular purpose and noninfringement. In no event shall the
  authors or copyright holders be liable for any claim, damages or other
  liability, whether in an action of contract, tort or otherwise, arising from,
  out of or in connection with the Software or the use or other dealings in the
  Software.
```

`flatcc/portable/pstdint.h`, a `<stdint.h>` for compilers that lack one, is BSD-3-Clause:

```
Copyright (c) 2005-2016 Paul Hsieh
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.
3. The name of the author may not be used to endorse or promote products
   derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR
IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT
NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## lz4 1.11.1 (including `xxhash.c`) — BSD-2-Clause

lz4's library sources `lz4.c`, `lz4frame.c`, `lz4hc.c` and `xxhash.c` (`Copyright (C) 2012-2016, Yann Collet`, BSD-2-Clause) decode the LZ4_FRAME-compressed record
batches of Arrow IPC files; they are compiled into `dtwc++` from the release archive
`https://github.com/lz4/lz4/releases/download/v1.11.1/lz4-1.11.1.tar.gz` (SHA-256
`683fed08a844ad012196381e40badf80c0bbe4962959761416d41c9e67d77ec7`, as the release publishes it), unmodified. Its
`lib/LICENSE` (and matching BSD-2-Clause notice in `lib/xxhash.c`):

```
LZ4 Library
Copyright (c) 2011-2020, Yann Collet
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Zstandard 1.6.0 (including `xxhash.c`) — BSD-3-Clause

Zstandard's decoder (`lib/decompress/` and the files of `lib/common/` it calls, including `lib/common/xxhash.c`, `Copyright (c) Yann Collet - Meta Platforms, Inc`) decodes the ZSTD-compressed record
batches of Arrow IPC files; it is compiled into `dtwc++` from the release archive
`https://github.com/facebook/zstd/releases/download/v1.6.0/zstd-1.6.0.tar.gz` (SHA-256
`2ba599ae2a257976278e7e71e998433a387bfd18aa7b78678229fd5d84f5e9b8`, as the release publishes it), unmodified.
Zstandard is dual-licensed, BSD-3-Clause or GPL-2.0; DTWC++ takes it under BSD-3-Clause, its `LICENSE`:

```
BSD License

For Zstandard software

Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

 * Neither the name Facebook, nor Meta, nor the names of its contributors may
   be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Apache Arrow testing data — Apache-2.0 (source tree only)

Two test files of the Apache Arrow project's `arrow-testing` repository, at commit
`9ff285c88565f0f6abc855918c6a342e70e4909c`, are in the source tree (not the sdist, which leaves out `tests/`), unmodified, at
`tests/data/reader/arrow-testing/` (they are compiled into nothing): `data/arrow-ipc-stream/integration/` its
`1.0.0-bigendian/generated_primitive.arrow_file` (SHA-256
`80a8b0877d098632f98eb7d186662dbc6613c27851f40f1899ad9a8d4db8ba49`) and `1.0.0-littleendian/generated_primitive.arrow_file`
(SHA-256 `7aab19247177ea959506d7b192e8e21235f082267c72f394bb788c615ce03f54`). The repository's Apache License 2.0
text is beside them, as `LICENSE.txt`; the repository has no NOTICE file.

## fast_float 8.4.0 — Apache-2.0 OR MIT OR BSL-1.0

The single-header release `fast_float.h` of fast_float 8.4.0 (tag commit
`517e6b8e008341fc4ebf80cc709d8b51610a888e`, SHA-256
`0be4b15abbd60476b602aacc6d1c04ed857b03f6a0867adf5962a4079c60c449`, release asset with LF line ends) is vendored at
`dtwc/extern/fast_float/` and compiled unconditionally into `dtwc++`, through
`dtwc/io/parse_number.cpp` only. Copyright (c) 2021 The fast_float authors. It is offered under
your choice of three licences; DTWC++ elects the **Boost Software License 1.0**, whose text is
reproduced in full in the llfio section below. The three upstream licence texts ship alongside this
file — in the CLI archive at `share/doc/dtwc/fast_float/`, and in the wheel under
`dtwcpp-<version>.dist-info/licenses/dtwc/extern/fast_float/`.

## HiGHS 1.16.0 — MIT (with vendored `pdqsort` — zlib)

The CLI archive ships it as `lib/libhighs.*` (or links it statically on Windows), and the MATLAB MEX links it statically;
the MIT licence below covers HiGHS. DTWC++ builds HiGHS with `HIPO=OFF`, `ZLIB=OFF`, and `BUILD_SHARED_EXTRAS_LIB=OFF`,
so optional third-party components in HiGHS's `/extern` (`amd`, `metis`, `rcm`, `zstr`, and `CLI11.hpp`) are neither compiled nor
distributed. HiGHS unconditionally compiles vendored `pdqsort` (`extern/pdqsort/pdqsort.h`, zlib licence, reproduced below).
The Python wheel links no HiGHS: `method="mip"` solves with `highspy`, which `dtwcpp` depends on and the wheel does not contain.

```
MIT License

Copyright (c) 2026 HiGHS

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

HiGHS's `extern/pdqsort/license.txt` (zlib License):

```
Copyright (c) 2021 Orson Peters <orsonpeters@gmail.com>

This software is provided 'as-is', without any express or implied warranty. In no event will the
authors be held liable for any damages arising from the use of this software.

Permission is granted to anyone to use this software for any purpose, including commercial
applications, and to alter it and redistribute it freely, subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the
   original software. If you use this software in a product, an acknowledgment in the product
   documentation would be appreciated but is not required.

2. Altered source versions must be plainly marked as such, and must not be misrepresented as
   being the original software.

3. This notice may not be removed or altered from any source distribution.
```

## CLI11 2.7.2 — BSD-3-Clause

Its headers are compiled into the CLI archives, the Python wheels and the MATLAB MEX, which link the CLI library.

```
CLI11 2.7.2 Copyright (c) 2017-2026 University of Cincinnati, developed by Henry
Schreiner under NSF AWARD 1414736. All rights reserved.

Redistribution and use in source and binary forms of CLI11, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## fkYAML 0.5.0 — MIT

```
MIT License

Copyright (c) 2023-2026 Kensuke Fukutani

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## nanobind — BSD-3-Clause (and vendored `tsl::robin_map` — MIT)

`nanobind` (BSD-3-Clause) is compiled into the Python extension module (`_dtwcpp_core`).
`Copyright (c) 2022 Wenzel Jakob <wenzel.jakob@epfl.ch>, All rights reserved.` covers the core library and
headers; `nanobind/stl/filesystem.h` (included by `python/src/_dtwcpp_core.cpp`) additionally carries
`Copyright (c) 2023 Qingnan Zhou and Wenzel Jakob`:

```
Copyright (c) 2022 Wenzel Jakob <wenzel.jakob@epfl.ch>, All rights reserved.
Copyright (c) 2023 Qingnan Zhou and Wenzel Jakob (nanobind/stl/filesystem.h)

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

nanobind's internals (`nb_internals.h`) unconditionally include and compile vendored `tsl::robin_map`
(`ext/robin_map/include/tsl/`):

```
MIT License

Copyright (c) 2017 Thibaut Goetghebuer-Planchon <tessil@gmx.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## LLVM OpenMP runtime (`libomp`) — Apache-2.0 WITH LLVM-exception, Legacy Intel UIUC/NCSA OR MIT, and `ittnotify` BSD-3-Clause

Bundled as a standalone shared library in the macOS artefacts, the Linux wheels and CLI archive, and the Windows wheels and CLI archive.
Because the runtime is redistributed in standalone shared library form (not merely compiler-embedded object code covered by the
first paragraph of the LLVM Exception), the complete Apache License 2.0 text is shipped alongside this file (at `nanoarrow/LICENSE.txt`
and beside it in the wheel/archive), and the legacy Intel copyright/licence texts from `openmp/LICENSE.TXT` and
`openmp/runtime/src/thirdparty/ittnotify/LICENSE.txt` in `llvmorg-23.1.1` are reproduced below.

The LLVM exception to Apache-2.0 reads, in full:

```
---- LLVM Exceptions to the Apache 2.0 License ----

As an exception, if, as a result of your compiling your source code, portions
of this Software are embedded into an Object form of such source code, you
may redistribute such embedded portions in such Object form without complying
with the conditions of Sections 4(a), 4(b) and 4(d) of the License.

In addition, if you combine or link compiled forms of this Software with
software that is licensed under the GPLv2 ("Combined Software") and if a
court of competent jurisdiction determines that the patent provision (Section
3), the indemnity provision (Section 9) or other Section of the License
conflicts with the conditions of the GPLv2, you may retroactively and
prospectively choose to deem waived or otherwise exclude such Section(s) of
the License, but only in their entirety and only with respect to the Combined
Software.
```

Legacy LLVM OpenMP licence block (`openmp/LICENSE.TXT`, dual-licensed under the University of Illinois/NCSA Open Source License and the MIT License, plus Intel's Software Grant License Agreement):

```
==============================================================================
Legacy LLVM License (https://llvm.org/docs/DeveloperPolicy.html#legacy):
==============================================================================

The software contained in this directory tree is dual licensed under both the
University of Illinois "BSD-Like" license and the MIT license.  As a user of
this code you may choose to use it under either license.  As a contributor,
you agree to allow your code to be used under both.  The full text of the
relevant licenses is included below.

In addition, a license agreement from the copyright/patent holders of the
software contained in this directory tree is included below.

==============================================================================

University of Illinois/NCSA
Open Source License

Copyright (c) 1997-2019 Intel Corporation

All rights reserved.

Developed by:
    OpenMP Runtime Team
    Intel Corporation
    http://www.openmprtl.org

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
with the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

    * Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimers.

    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimers in the
      documentation and/or other materials provided with the distribution.

    * Neither the names of Intel Corporation OpenMP Runtime Team nor the
      names of its contributors may be used to endorse or promote products
      derived from this Software without specific prior written permission.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE
SOFTWARE.

==============================================================================

Copyright (c) 1997-2019 Intel Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

==============================================================================

Intel Corporation

Software Grant License Agreement ("Agreement")

Except for the license granted herein to you, Intel Corporation ("Intel") reserves
all right, title, and interest in and to the Software (defined below).

Definition

"Software" means the code and documentation as well as any original work of
authorship, including any modifications or additions to an existing work, that
is intentionally submitted by Intel to llvm.org (http://llvm.org) ("LLVM") for
inclusion in, or documentation of, any of the products owned or managed by LLVM
(the "Work"). For the purposes of this definition, "submitted" means any form of
electronic, verbal, or written communication sent to LLVM or its
representatives, including but not limited to communication on electronic
mailing lists, source code control systems, and issue tracking systems that are
managed by, or on behalf of, LLVM for the purpose of discussing and improving
the Work, but excluding communication that is conspicuously marked otherwise.

1. Grant of Copyright License. Subject to the terms and conditions of this
   Agreement, Intel hereby grants to you and to recipients of the Software
   distributed by LLVM a perpetual, worldwide, non-exclusive, no-charge,
   royalty-free, irrevocable copyright license to reproduce, prepare derivative
   works of, publicly display, publicly perform, sublicense, and distribute the
   Software and such derivative works.

2. Grant of Patent License. Subject to the terms and conditions of this
   Agreement, Intel hereby grants you and to recipients of the Software
   distributed by LLVM a perpetual, worldwide, non-exclusive, no-charge,
   royalty-free, irrevocable (except as stated in this section) patent license
   to make, have made, use, offer to sell, sell, import, and otherwise transfer
   the Work, where such license applies only to those patent claims licensable
   by Intel that are necessarily infringed by Intel's Software alone or by
   combination of the Software with the Work to which such Software was
   submitted. If any entity institutes patent litigation against Intel or any
   other entity (including a cross-claim or counterclaim in a lawsuit) alleging
   that Intel's Software, or the Work to which Intel has contributed constitutes
   direct or contributory patent infringement, then any patent licenses granted
   to that entity under this Agreement for the Software or Work shall terminate
   as of the date such litigation is filed.

Unless required by applicable law or agreed to in writing, the software is
provided on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
either express or implied, including, without limitation, any warranties or
conditions of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
PARTICULAR PURPOSE.
```

Third-party `ittnotify` included in `openmp/runtime/src/thirdparty/ittnotify/LICENSE.txt`:

```
Copyright (c) 2019 Intel Corporation. All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Microsoft Visual C++ runtime — Microsoft Distributable Code

Bundled only in Windows artefacts, because Windows does not ship these files and CPython ships only
`vcruntime140*.dll`. The CLI archive carries in `bin/`, beside `dtwc_cl.exe` and `dtwc_cl_msvc.exe`,
`msvcp140.dll`, `msvcp140_1.dll`, `msvcp140_2.dll`, `msvcp140_atomic_wait.dll`,
`msvcp140_codecvt_ids.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, `concrt140.dll` and the OpenMP
runtime `vcomp140.dll`, which only `dtwc_cl_msvc.exe` imports; CMake's `InstallRequiredSystemLibraries`
copies them from the building Visual Studio's `VC\Redist\MSVC` folder. The wheels carry
`msvcp140.dll` in `dtwcpp.libs/`, copied unchanged by `delvewheel` under a hash-suffixed name
(`msvcp140-<hash>.dll`) so that no other copy in the Python process stands in for it. These files
are Microsoft's and are not covered by DTWC++'s licence.

Microsoft lets licensed Visual Studio users copy and distribute them, unmodified, with their programs.
The source is the "Distributable Code" section of the Visual Studio licence terms (for Microsoft Visual
Studio Community 2026, last updated 1 October 2025,
<https://visualstudio.microsoft.com/license-terms/vs2026-ga-community/>) and the Distributable List it
refers to (<https://aka.ms/vs/18/redistribution>; for Visual Studio 2022,
<https://aka.ms/vs/17/redistribution>), which covers every file under `VC\Redist` except the
`debug_nonredist` folders. In summary (the terms govern): whoever distributes the files must add
significant primary functionality to them, have distributors and end users agree to terms that protect
them at least as much as the licence terms do, and indemnify Microsoft against claims related to the
distribution or use of the application; they may not modify the files, distribute pre-release ones, use
Microsoft's trademarks to suggest that the application comes from or is endorsed by Microsoft, or put
the files under a licence that requires their source to be disclosed or lets others modify them.
Whoever uses or redistributes these files from a DTWC++ artefact does so on the same terms: unmodified,
as part of DTWC++, and without suggesting Microsoft's endorsement.

## llfio and its header-only dependencies — Apache-2.0 OR BSL-1.0, Apache-2.0, BSL-1.0, MIT

Compiled into the CLI archives, the Python wheels and the MATLAB MEX (`DTWC_ENABLE_LLFIO=ON`),
and optional in a source build. `llfio`, `quickcpplib`, `outcome` and `ntkernel-error-category` are offered
under your choice of two licences, and DTWC++ elects the **Boost Software License 1.0**; `span-lite` and
`byte-lite` are BSL-1.0 only; `wg14_signals` is Apache-2.0 only (no upstream NOTICE file; its full Apache
License 2.0 text ships at `nanoarrow/LICENSE.txt`). On Linux and macOS (`WG14_SIGNALS_HAVE_ASYNC_SAFE_THREAD_LOCAL=0`),
`wg14_signals/detail/impl/tss_async_signal_safe.c.ipp` compiles vendored `Verstable` v2.1.1 (MIT, reproduced below).

Copyright notices of these components:
- `llfio`: Copyright (C) 2015-2026 Niall Douglas `<http://www.nedproductions.biz/>`
- `quickcpplib`: Copyright (C) 2010-2026 Niall Douglas `<http://www.nedproductions.biz/>`; `quickcpplib/string_view.hpp`: Copyright (c) Marshall Clow 2012-2015, Copyright (c) Beman Dawes 2015
- `outcome`: Copyright (C) 2015-2025 Niall Douglas `<http://www.nedproductions.biz/>` and Andrzej Krzemieński `<akrzemi1@gmail.com>`
- `ntkernel-error-category` (Windows): Copyright (C) 2017 Niall Douglas `<http://www.nedproductions.biz/>`
- `wg14_signals`: Copyright (C) 2024-2026 Niall Douglas `<http://www.nedproductions.biz/>`
- `span-lite`: Copyright 2018-2021 Martin Moene
- `byte-lite`: Copyright 2017-2019 Martin Moene

The Boost Software License 1.0, reproduced in full:

```
Boost Software License - Version 1.0 - August 17th, 2003

Permission is hereby granted, free of charge, to any person or organization
obtaining a copy of the software and accompanying documentation covered by
this license (the "Software") to use, reproduce, display, distribute,
execute, and transmit the Software, and to prepare derivative works of the
Software, and to permit third-parties to whom the Software is furnished to
do so, all subject to the following:

The copyright notices in the Software and this entire statement, including
the above license grant, this restriction and the following disclaimer,
must be included in all copies of the Software, in whole or in part, and
all derivative works of the Software, unless such copies or derivative
works are solely in the form of machine-executable object code generated by
a source language processor.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE, TITLE AND NON-INFRINGEMENT. IN NO EVENT
SHALL THE COPYRIGHT HOLDERS OR ANYONE DISTRIBUTING THE SOFTWARE BE LIABLE
FOR ANY DAMAGES OR OTHER LIABILITY, WHETHER IN CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

`Verstable` v2.1.1 (vendored inside `wg14_signals/detail/impl/verstable.h`) — MIT License:

```
License (MIT):

  Copyright (c) 2023-2024 Jackson L. Allan

  Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
  documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
  rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
  persons to whom the Software is furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
  Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
  WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
  COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
  OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## CPM.cmake (source tree and Python sdist only) — MIT

`cmake/CPM.cmake` and `examples/cpp/example_project/CPM.cmake` are distributed in the source repository and Python sdist under the MIT License (they are build-time CMake scripts and are not compiled into any binary):

```
MIT License

Copyright (c) 2019-2023 Lars Melchior and contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## cpuinfo — BSD-2-Clause

pytorch/cpuinfo reads the CPU's model, its cores and its SIMD extensions for the machine facts that `dtwc_cl -v`
and the run report print. Its library (`src/`, `include/cpuinfo.h`) is compiled into the CLI archives, the Python
wheels and the MATLAB MEX (`DTWC_ENABLE_CPUINFO=ON`, the default) from the archive of commit `fd8b912165dfffccb4f652610a0a19afc51d98ee`
(`https://github.com/pytorch/cpuinfo/archive/fd8b912165dfffccb4f652610a0a19afc51d98ee.tar.gz`, SHA-256
`196577afcc8c156d64667aa008d6d8aa828b397333acc7b055850726e2f046bb`), unmodified; its `deps/clog` is not built. Its
`LICENSE`:

```
Copyright (c) 2019 Google LLC
Copyright (c) 2017-2018 Facebook Inc.
Copyright (C) 2012-2017 Georgia Institute of Technology
Copyright (C) 2010-2012 Marat Dukhan

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
