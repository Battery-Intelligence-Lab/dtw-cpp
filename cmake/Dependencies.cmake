# @file Dependencies.cmake
# @brief Third-party dependency setup via find_package and pinned CPM packages.
# @author Volkan Kumtepeli
# @date 20 Oct 2023

include(cmake/CPM.cmake)

# Function scope keeps dependency-local variables (e.g. BUILD_SHARED_LIBS) from leaking out.
function(dtwc_setup_dependencies)
  CPMAddPackage(
    NAME CPMLicenses.cmake
    GITHUB_REPOSITORY cpm-cmake/CPMLicenses.cmake
    VERSION 0.0.7
    GIT_TAG ca42334d561b83e499b11cf55fe05d97a0767fb9 # v0.0.7
  )

  if(DTWC_BUILD_TESTING AND NOT TARGET Catch2::Catch2WithMain)
    CPMAddPackage(
      NAME Catch2
      URL "https://github.com/catchorg/Catch2/archive/refs/tags/v3.16.1.tar.gz"
      URL_HASH SHA256=d16bd1b8b2364918bd472cb216394acb93bde6784890df0d91bccfb3f28d777d
      SYSTEM YES
      OPTIONS
      "CATCH_INSTALL_DOCS OFF" "CATCH_INSTALL_EXTRAS OFF" "CATCH_BUILD_TESTING OFF"
    )
  endif()

  if(NOT TARGET highs::highs AND DTWC_ENABLE_HIGHS)
  # HiGHS's cuPDLP GPU backend stays off: nothing here uses PDLP, and ON would
  # force HiGHS shared on Windows and pull cudart/cublas/cusparse.
  set(CUPDLP_GPU OFF CACHE BOOL "Enable HiGHS cuPDLP GPU support" FORCE)
  # HiGHS defaults to a shared libhighs on Linux and macOS. The CLI archive ships
  # it under lib/; a Python extension or a MEX cannot: wheel.exclude drops lib/,
  # the extension records no rpath (delocate and auditwheel stop at the missing
  # library), and the MEX ships as one file. Link it into them instead. A plain
  # variable of this function: HiGHS's option() yields to it (CMP0077) and it goes
  # no further. Unless the user set it, a CLI build sets it too, to HiGHS's own
  # default, so option() makes no cache entry: a cached ON built Catch2 shared once
  # the tree was configured again.
  if(DTWC_BUILD_PYTHON OR DTWC_BUILD_MATLAB)
    set(BUILD_SHARED_LIBS OFF)
  elseif(NOT DEFINED BUILD_SHARED_LIBS AND UNIX)
    set(BUILD_SHARED_LIBS ON)
  elseif(NOT DEFINED BUILD_SHARED_LIBS)
    set(BUILD_SHARED_LIBS OFF)
  endif()
  # A fetch that fails stops the configure inside CPM, which names the package and
  # not the option; this line is the one that does.
  message(STATUS "  HiGHS:    fetching (DTWC_ENABLE_HIGHS=ON; if it cannot be fetched, configure with -DDTWC_ENABLE_HIGHS=OFF)")
  CPMAddPackage(
    NAME highs
    URL "https://github.com/ERGO-Code/HiGHS/archive/refs/tags/v1.16.0.tar.gz"
    URL_HASH SHA256=0fa9da512955fb08c6cca7bfb274ca12e8a0e8a12e44189bd6e0c355ce7701bc
    SYSTEM YES
    OPTIONS
      "CI OFF"
      "HIPO OFF"
      "BUILD_SHARED_EXTRAS_LIB OFF"
      "ZLIB OFF"
      "BUILD_CXX_EXE OFF"
      "BUILD_EXAMPLES OFF"
      "BUILD_TESTING OFF"
      "FAST_BUILD ON"
    )
    # Historically HiGHS <=1.14.0 had a debug assertion (ub_consistent) that
    # fired on valid warm-start MIP solves (primal-dual integral bookkeeping
    # tolerance 1e-12 too tight after a presolve reset). Retained defensively:
    # forcing NDEBUG on the HiGHS target keeps its internal asserts off in Debug
    # builds of DTWC++, whatever a later HiGHS did to that tolerance.
    if(TARGET highs)
      target_compile_definitions(highs PRIVATE NDEBUG)
    endif()
    # clang-cl, which HiGHS's MSVC tests include: its version resource is left out, since
    # llvm-rc rejects its dotted PRODUCTVERSION and rc.exe reads the -clang: depfile flags
    # CMake passes it as a code page (metadata only: highs.lib's code is the same). And
    # clang-cl ignores HiGHS's -std=c++11 (it compiles HiGHS as C++14, its default and
    # cl's), /MP and /Zc:preprocessor; their warnings are switched off on HiGHS's targets only.
    if(TARGET highs AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
       AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
      set_source_files_properties("${highs_BINARY_DIR}/version.rc" TARGET_DIRECTORY highs
        PROPERTIES HEADER_FILE_ONLY ON)
      foreach(_highs_target IN ITEMS highs highs_extras)
        if(TARGET ${_highs_target})
          target_compile_options(${_highs_target} PRIVATE -Wno-unknown-argument -Wno-unused-command-line-argument)
        endif()
      endforeach()
    endif()
  endif()
  # CPM treats an existing source directory as a cache hit, and a download that failed
  # earlier leaves one empty; HiGHS then adds no target and the MIP solver would vanish.
  if(DTWC_ENABLE_HIGHS AND NOT TARGET highs::highs)
    message(FATAL_ERROR "DTWC_ENABLE_HIGHS=ON but HiGHS made no highs::highs target "
      "(source directory ${highs_SOURCE_DIR}; delete it if a download failed earlier).\n"
      "  To build without HiGHS, pass -DDTWC_ENABLE_HIGHS=OFF.")
  endif()

  if (NOT TARGET CLI11::CLI11)
    CPMAddPackage(
      NAME CLI11
      URL "https://github.com/CLIUtils/CLI11/archive/refs/tags/v2.7.2.tar.gz"
      URL_HASH SHA256=46eef3101da70852ec7af026e09d485ccee81813331c8c6052d39344443b83da
      DOWNLOAD_ONLY YES
    )

    add_library(CLI11::CLI11 INTERFACE IMPORTED)
    set_target_properties(CLI11::CLI11 PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${CLI11_SOURCE_DIR}/include")
  endif()

  # lz4 1.11.1 and zstd 1.6.0: decoders for compressed Arrow IPC record batches,
  # compiled into dtwc_third_party by dtwc/CMakeLists.txt.
  CPMAddPackage(NAME lz4 DOWNLOAD_ONLY YES
    URL "https://github.com/lz4/lz4/releases/download/v1.11.1/lz4-1.11.1.tar.gz"
    URL_HASH SHA256=683fed08a844ad012196381e40badf80c0bbe4962959761416d41c9e67d77ec7)
  CPMAddPackage(NAME zstd DOWNLOAD_ONLY YES
    URL "https://github.com/facebook/zstd/releases/download/v1.6.0/zstd-1.6.0.tar.gz"
    URL_HASH SHA256=2ba599ae2a257976278e7e71e998433a387bfd18aa7b78678229fd5d84f5e9b8)
  set(lz4_SOURCE_DIR "${lz4_SOURCE_DIR}" PARENT_SCOPE)
  set(zstd_SOURCE_DIR "${zstd_SOURCE_DIR}" PARENT_SCOPE)

  # fkYAML — single-header YAML 1.2 parser (MIT) for dtwc/cli/config_file.hpp.
  # With DTWC_ENABLE_YAML=OFF the CLI rejects YAML config files with a typed error.
  if(DTWC_ENABLE_YAML AND NOT TARGET fkYAML::fkYAML)
    message(STATUS "  YAML:     fetching fkYAML (DTWC_ENABLE_YAML=ON; if it cannot be fetched, configure with -DDTWC_ENABLE_YAML=OFF)")
    CPMAddPackage(
      NAME fkYAML
      URL "https://github.com/fktn-k/fkYAML/archive/refs/tags/v0.5.0.tar.gz"
      URL_HASH SHA256=eaab648ff79d4688a8fb41f36a83211e56df3287e1d7ccfb2d09c5daed318143
      DOWNLOAD_ONLY YES
    )
    add_library(fkYAML::fkYAML INTERFACE IMPORTED)
    set_target_properties(fkYAML::fkYAML PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${fkYAML_SOURCE_DIR}/single_include")
  endif()
  if(TARGET fkYAML::fkYAML)
    message(STATUS "  YAML:     YES (fkYAML — dtwc_cl --config accepts TOML or YAML)")
  else()
    message(STATUS "  YAML:     OFF (DTWC_ENABLE_YAML=OFF) — --config accepts TOML only.")
  endif()

  # PMU counters. Every route by which this could fail to deliver
  # counters is a FATAL_ERROR, because Google Benchmark's own runtime guard cannot
  # be relied on: the BM_CHECK at v1.10.0 benchmark_runner.cc:328 is inverted (it
  # aborts when the counters *were* set up and stays silent when they were not),
  # compiled out where NDEBUG is defined,
  # and it sits inside an `aggregation_report_mode() != ARM_Unspecified` branch
  # that an ordinary benchmark never enters. A build without libpfm therefore
  # accepts --benchmark_perf_counters, writes a normal-looking JSON with no counter
  # fields, and exits 0. scripts/run_bench.sh catches that at run time; the checks
  # below catch the configurations that cannot work at all.
  if(DTWC_BENCHMARK_PMU)
    if(NOT DTWC_BUILD_BENCHMARK)
      message(FATAL_ERROR
        "DTWC_BENCHMARK_PMU=ON does nothing with DTWC_BUILD_BENCHMARK=OFF: the "
        "counters come from Google Benchmark, and no benchmark target is being "
        "built. Add -DDTWC_BUILD_BENCHMARK=ON, or drop -DDTWC_BENCHMARK_PMU.")
    endif()
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
      message(FATAL_ERROR
        "DTWC_BENCHMARK_PMU=ON needs Linux on bare metal; this is "
        "${CMAKE_SYSTEM_NAME}. libpfm4 reads the PMU through perf_event_open, "
        "which macOS does not have (xctrace/Instruments is the nearest equivalent) "
        "and which virtualised hosts — GitHub runners, and usually WSL2 — do not "
        "expose. Configure without -DDTWC_BENCHMARK_PMU and report wall-clock as "
        "advisory, or run on a bare-metal Linux node.")
    endif()
    if(TARGET benchmark::benchmark)
      message(FATAL_ERROR
        "DTWC_BENCHMARK_PMU=ON cannot be honoured: benchmark::benchmark was "
        "already defined by an enclosing project, so BENCHMARK_ENABLE_LIBPFM is "
        "whatever that project chose. Enable libpfm4 there instead.")
    endif()
  endif()

  if(DTWC_BUILD_BENCHMARK)
    if(NOT TARGET benchmark::benchmark)
      # Set outside the CPMAddPackage() call on purpose. scripts/check_pins.py
      # refuses a CPMAddPackage whose arguments expand a ${} that is not a literal,
      # and it is right to: a pin nobody can read statically is not a pin. This is
      # the same mechanism CPM's own OPTIONS use, and google/benchmark's
      # option(BENCHMARK_ENABLE_LIBPFM ...) leaves an existing cache entry alone.
      # ON ⇒ upstream runs find_package(PFM REQUIRED), so missing libpfm4 headers
      # or library stop the configure instead of quietly dropping the counters.
      set(BENCHMARK_ENABLE_LIBPFM ${DTWC_BENCHMARK_PMU} CACHE INTERNAL
          "Google Benchmark libpfm4 support; driven by DTWC_BENCHMARK_PMU")
      CPMAddPackage(
        NAME benchmark
        GITHUB_REPOSITORY google/benchmark
        VERSION 1.10.0
        GIT_TAG a6b4a9f00b36c19af9997d68a1cf6e0b5b3d032c # v1.10.0
        OPTIONS
          "BENCHMARK_ENABLE_TESTING OFF"
          "BENCHMARK_ENABLE_GTEST_TESTS OFF"
          "BENCHMARK_ENABLE_WERROR OFF"
      )
    endif()
  endif()

  # llfio — memory-mapped I/O for large distance matrices and Arrow IPC files
  # (OPTIONAL). With DTWC_ENABLE_LLFIO=OFF there is no llfio_hl target,
  # dtwc/CMakeLists.txt then leaves DTWC_HAS_MMAP undefined, and a request for mmap
  # storage raises a typed error. dtwc/core/distance_matrix.cpp and
  # dtwc/io/arrow_ipc.cpp include llfio.
  #
  # Header-only, from pinned archives: no llfio CMake, no quickcpplib bootstrap,
  # no nested build. llfio_hl carries what llfio's own header-only target carried
  # through quickcpplib::hl, outcome::hl and, on Windows, ntkernel-error-category::hl.
  #
  # Pins. llfio b17613fb is 5 commits past its newest tag, 20260506, and is kept
  # for 284ba8d9 (PR #178, a libc++ char8_t codecvt fix that AppleClang needs);
  # move to a tag once one includes it. quickcpplib publishes no tags, so a commit
  # is the only pin it offers. outcome 32f20369 is the develop == master tip the
  # superbuild used to fetch unpinned. wg14_signals, ntkernel-error-category,
  # span-lite and byte-lite are the submodule commits that llfio b17613fb and
  # quickcpplib 3c1d8cb5 record; GitHub archives leave submodules out.
  set(_dtwc_default_host_hw ON)
  if(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    set(_dtwc_default_host_hw OFF)
  endif()
  option(DTWC_ENABLE_LLFIO "Enable llfio memory-mapped distance matrices" ${_dtwc_default_host_hw})
  if(DTWC_ENABLE_LLFIO AND NOT TARGET llfio_hl)
    message(STATUS "  llfio:    fetching (DTWC_ENABLE_LLFIO=ON; if it cannot be fetched, configure with -DDTWC_ENABLE_LLFIO=OFF)")
    CPMAddPackage(NAME llfio DOWNLOAD_ONLY YES
      URL "https://github.com/ned14/llfio/archive/b17613fb2149a93b0cc7022c8e649dbf5a015b90.tar.gz"
      URL_HASH SHA256=f1dda54633647791101ffb21dc2311750aa5d39a0a017bced4383ffb66362913)
    CPMAddPackage(NAME wg14_signals DOWNLOAD_ONLY YES
      URL "https://github.com/ned14/wg14_signals/archive/36d3cdb66993078c8fecba93e2a5f2c549572d64.tar.gz"
      URL_HASH SHA256=0fc195c3074815486e3d200254fb2940814903895d1d77898eaf498aec409d29)
    CPMAddPackage(NAME quickcpplib DOWNLOAD_ONLY YES
      URL "https://github.com/ned14/quickcpplib/archive/3c1d8cb5e94722447e4f17e87b5a9e3a0c66fb39.tar.gz"
      URL_HASH SHA256=4d2c775c1fcfe984d2b0b8c313d68dfda433e272a97ffd9706c74f86652b4deb)
    CPMAddPackage(NAME span_lite DOWNLOAD_ONLY YES
      URL "https://github.com/martinmoene/span-lite/archive/dbb484f6c2060b41afa55653dec99b228013a813.tar.gz"
      URL_HASH SHA256=ebfde55f9d141ef4ea5ca99a140829ff3c1b17220613fe7177e661e542c77a39)
    CPMAddPackage(NAME byte_lite DOWNLOAD_ONLY YES
      URL "https://github.com/martinmoene/byte-lite/archive/5bf0d80352197a4fb3526ad678a23a4c0c40d094.tar.gz"
      URL_HASH SHA256=b8384d7c184f8e3ec82107651fc56b0e160e2067db59aa03967b3db1d39733de)
    CPMAddPackage(NAME outcome DOWNLOAD_ONLY YES
      URL "https://github.com/ned14/outcome/archive/32f203695dea0073722699890d8f3faca58ff9bb.tar.gz"
      URL_HASH SHA256=c20f52413e1b2a7dbe6fa809f07b923abf43e994d9f01c3179e1cd300c9dd3c7)

    # llfio includes wg14_signals by a path relative to its own headers
    # (detail/impl/signal_guard.hpp: "../../../wg14_signals/include/..."), so the
    # two trees are joined here, in the build tree; the downloads stay untouched.
    set(_dtwc_llfio_include "${CMAKE_BINARY_DIR}/_deps/llfio-hl/include")
    file(COPY "${llfio_SOURCE_DIR}/include/llfio" DESTINATION "${_dtwc_llfio_include}")
    file(COPY "${wg14_signals_SOURCE_DIR}/include"
         DESTINATION "${_dtwc_llfio_include}/llfio/wg14_signals")

    find_package(Threads REQUIRED)
    add_library(llfio_hl INTERFACE IMPORTED)
    set_target_properties(llfio_hl PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES
        "${_dtwc_llfio_include};${quickcpplib_SOURCE_DIR}/include;${outcome_SOURCE_DIR}/include;${span_lite_SOURCE_DIR}/include;${byte_lite_SOURCE_DIR}/include"
      # quickcpplib's own build writes the first define into a generated
      # detail/config.hpp (the archive ships a placeholder). Its C++14 ABI takes
      # span and byte from span-lite and byte-lite, found here on the include path.
      INTERFACE_COMPILE_DEFINITIONS
        "QUICKCPPLIB_REQUIRE_CXX_STANDARD=201402L;QUICKCPPLIB_USE_SYSTEM_SPAN_LITE=1;QUICKCPPLIB_USE_SYSTEM_BYTE_LITE=1;$<$<CONFIG:Debug>:QUICKCPPLIB_ENABLE_VALGRIND=1>"
      # glibc < 2.34 keeps dladdr (ringbuffer_log) in libdl. quickcpplib's own target
      # links dl too, and rt, which only its signal_guard needs; llfio does not use that.
      INTERFACE_LINK_LIBRARIES "Threads::Threads;${CMAKE_DL_LIBS}")
    if(UNIX AND NOT APPLE)
      # wg14_signals defaults to initial-exec TLS, which a dlopen'd module (the wheel) cannot take; 0 selects macOS's path.
      set_property(TARGET llfio_hl APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS
        WG14_SIGNALS_HAVE_ASYNC_SAFE_THREAD_LOCAL=0)
    endif()
    if(WIN32)
      # Short CPM package name keeps Windows FetchContent stamp paths well under 260-char MAX_PATH.
      CPMAddPackage(NAME ntkec DOWNLOAD_ONLY YES
        URL "https://github.com/ned14/ntkernel-error-category/archive/c20f97bccacc3162d515c0828ff35fe88f4bf9f2.tar.gz"
        URL_HASH SHA256=3c6376496407774b54b59201bf1faedfa0f92a35439cf0d8a87c26cdfd21094c)
      # llfio's Windows API floor, and the NT error category in header-only form:
      # one category object per binary. Upstream warns that comparing error codes
      # across binaries then fails; dtwc never compares them, it turns each llfio
      # error into a message in the binary that raised it.
      set_property(TARGET llfio_hl APPEND PROPERTY
        INTERFACE_INCLUDE_DIRECTORIES "${ntkec_SOURCE_DIR}/include")
      set_property(TARGET llfio_hl APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS
        _WIN32_WINNT=0x601 NTKERNEL_ERROR_CATEGORY_INLINE NTKERNEL_ERROR_CATEGORY_STATIC)
      # llfio's path_view instantiates std::codecvt<char16_t, char8_t>, which MSVC's library deprecates (STL4047,
      # LWG-3767): the warning is llfio's, and MSVC reports it where llfio is included.
      set_property(TARGET llfio_hl APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS
        _SILENCE_CXX20_CODECVT_CHAR8_T_FACETS_DEPRECATION_WARNING)
    endif()
  endif()
  if(TARGET llfio_hl)
    message(STATUS "  llfio:    YES (header-only; memory-mapped distance matrix enabled)")
  else()
    message(STATUS "  llfio:    OFF (DTWC_ENABLE_LLFIO=OFF) — mmap disabled.")
  endif()

  # cpuinfo (BSD-2-Clause, optional) — CPU model, cores and SIMD extensions for
  # dtwc/core/machine.cpp; when OFF or blocked by a sandbox, facts read "unknown".
  # Pinned by commit (upstream publishes no tags), built static and silent.
  option(DTWC_ENABLE_CPUINFO "Enable cpuinfo: the CPU's model, cores and SIMD extensions in the machine facts" ${_dtwc_default_host_hw})
  if(DTWC_ENABLE_CPUINFO AND NOT TARGET cpuinfo)
    message(STATUS "  cpuinfo:  fetching (DTWC_ENABLE_CPUINFO=ON; if it cannot be fetched, configure with -DDTWC_ENABLE_CPUINFO=OFF)")
    CPMAddPackage(NAME cpuinfo
      URL "https://github.com/pytorch/cpuinfo/archive/fd8b912165dfffccb4f652610a0a19afc51d98ee.tar.gz"
      URL_HASH SHA256=196577afcc8c156d64667aa008d6d8aa828b397333acc7b055850726e2f046bb
      SYSTEM YES
      EXCLUDE_FROM_ALL YES
      OPTIONS
        "CPUINFO_LIBRARY_TYPE static"
        "CPUINFO_LOG_LEVEL none"
        "CPUINFO_LOG_TO_STDIO OFF"
        "CPUINFO_BUILD_TOOLS OFF"
        "CPUINFO_BUILD_UNIT_TESTS OFF"
        "CPUINFO_BUILD_MOCK_TESTS OFF"
        "CPUINFO_BUILD_BENCHMARKS OFF"
        "CPUINFO_BUILD_PKG_CONFIG OFF")
    # Hidden: the Python module and the MEX link it, and a shared object exports a static library's default-visibility
    # symbols, which could then bind to another copy of cpuinfo in the process (PyTorch's) or it to ours. Nothing links
    # cpuinfo through those exports: dtwc_core links it statically, and dtwc_cl and the tests are executables.
    if(TARGET cpuinfo)
      set_target_properties(cpuinfo PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
    endif()
  endif()
  # As HiGHS: an empty source directory left by a failed download is a cache hit that adds no target.
  if(DTWC_ENABLE_CPUINFO AND NOT TARGET cpuinfo)
    message(FATAL_ERROR "DTWC_ENABLE_CPUINFO=ON but cpuinfo made no cpuinfo target "
      "(source directory ${cpuinfo_SOURCE_DIR}; delete it if a download failed earlier).\n"
      "  To build without cpuinfo (the CPU's model, cores and SIMD extensions then read unknown), "
      "pass -DDTWC_ENABLE_CPUINFO=OFF.")
  endif()
  if(TARGET cpuinfo)
    message(STATUS "  cpuinfo:  YES (static; the CPU's model, cores and SIMD extensions)")
  else()
    message(STATUS "  cpuinfo:  OFF (DTWC_ENABLE_CPUINFO=OFF) — the CPU's model, cores and SIMD extensions read unknown.")
  endif()

  # Apache Arrow + Parquet (optional) — Parquet reading (Arrow IPC is read without it, by the vendored nanoarrow).
  # No Python required. No external package manager required.
  #
  # Detection order:
  #   1. find_package (conda, system install — fastest, no build)
  #   2. CPM: download and build minimal Arrow from source (~5 min first time, cached after)
  #
  if(DTWC_ENABLE_ARROW)
    # 1. Try system-installed Arrow first (conda, apt, brew, module load)
    find_package(Arrow QUIET CONFIG)
    find_package(Parquet QUIET CONFIG)

    if(Arrow_FOUND)
      message(STATUS "  Arrow:    YES (v${Arrow_VERSION}) — system install")
      set(Arrow_FOUND TRUE PARENT_SCOPE)
      if(Parquet_FOUND)
        message(STATUS "  Parquet:  YES (v${Parquet_VERSION}) — system install")
        # find_package() runs inside this function. Export the package result so
        # the parent directory can link Parquet::parquet_shared and publish
        # DTWC_HAS_PARQUET.
        set(Parquet_FOUND TRUE PARENT_SCOPE)
      endif()
    else()
      # 2. Build minimal Arrow+Parquet from source via CPM
      message(STATUS "  Arrow:    not found — building from source via CPM (first build takes ~5 min)")

      # NOTE: On Windows+Clang, Arrow's ExternalProject sub-builds fail because
      # CMake's platform module sets "-Xclang --dependent-lib=msvcrt" in default
      # flags, and the space breaks ExternalProject's semicolon-separated command.
      # This is an Arrow upstream issue. Workarounds:
      #   - Use MSVC compiler instead of Clang on Windows
      #   - Use conda: conda install -c conda-forge arrow-cpp (find_package path)
      #   - Use Linux (SLURM) where this issue doesn't exist
      if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "DTWC_ENABLE_ARROW=ON: Arrow was not found, and the CPM build "
          "is not supported with Windows+Clang due to ExternalProject flag quoting issues. Use one of:\n"
          "  1. conda install -c conda-forge arrow-cpp  (then find_package works), "
          "or point -DArrow_DIR and -DParquet_DIR at an Arrow install\n"
          "  2. Build with MSVC instead of Clang\n"
          "  3. Use Linux (SLURM) where CPM build works\n"
          "  4. Pass -DDTWC_ENABLE_ARROW=OFF and convert the data with dtwc-convert (Python)")
      endif()

      CPMAddPackage(
        NAME Arrow
        VERSION 26.0.1
        URL "https://github.com/apache/arrow/archive/refs/tags/apache-arrow-26.0.1.tar.gz"
        URL_HASH SHA256=1fee09a4b032cd814ad8ce27365499a42d4fd78ab64870045453b3dd0343e64a
        SOURCE_SUBDIR cpp
        SYSTEM YES
        OPTIONS
          "ARROW_BUILD_STATIC ON"
          "ARROW_BUILD_SHARED OFF"
          "ARROW_PARQUET ON"
          "ARROW_IPC ON"
          "ARROW_FILESYSTEM ON"
          "ARROW_COMPUTE OFF"
          "ARROW_CSV OFF"
          "ARROW_DATASET OFF"
          "ARROW_JSON OFF"
          "ARROW_FLIGHT OFF"
          "ARROW_GANDIVA OFF"
          "ARROW_ORC OFF"
          "ARROW_PLASMA OFF"
          "ARROW_PYTHON OFF"
          "ARROW_S3 OFF"
          "ARROW_HDFS OFF"
          "ARROW_JEMALLOC OFF"
          "ARROW_MIMALLOC OFF"
          # Snappy, the codec pyarrow writes Parquet with by default, from Arrow's bundled copy; zstd and lz4 stay
          # off, since dtwc builds its own copies for Arrow IPC and a second one would clash in a static link.
          "ARROW_WITH_SNAPPY ON"
          "ARROW_WITH_ZSTD OFF"
          "ARROW_WITH_LZ4 OFF"
          "ARROW_WITH_BROTLI OFF"
          "ARROW_WITH_BZ2 OFF"
          "ARROW_WITH_ZLIB OFF"
          "ARROW_DEPENDENCY_SOURCE BUNDLED"
          "ARROW_SIMD_LEVEL NONE"
          "ARROW_USE_XSIMD OFF"
          "ARROW_RUNTIME_SIMD_LEVEL NONE"
          "ARROW_BUILD_TESTS OFF"
          "ARROW_BUILD_BENCHMARKS OFF"
          "ARROW_BUILD_EXAMPLES OFF"
          "ARROW_BUILD_UTILITIES OFF"
          "PARQUET_BUILD_EXECUTABLES OFF"
          "PARQUET_BUILD_EXAMPLES OFF"
          "PARQUET_REQUIRE_ENCRYPTION OFF"
      )

      if(TARGET arrow_static)
        set(Arrow_FOUND TRUE PARENT_SCOPE)
        set(DTWC_ARROW_FROM_CPM TRUE PARENT_SCOPE)
        message(STATUS "  Arrow:    built from source (static, IPC + Parquet)")
      else()
        message(FATAL_ERROR "DTWC_ENABLE_ARROW=ON: the CPM build of Arrow made no arrow_static target.\n"
          "  Install Arrow (conda install -c conda-forge arrow-cpp), or pass -DDTWC_ENABLE_ARROW=OFF.")
      endif()
    endif()
  endif()
endfunction()

# DTWC++-authored Gurobi Optimizer setup helper (replaces external Find modules).
# Follows Gurobi's documented installation layout ($GUROBI_HOME/include, lib/, bin/, src/cpp/)
# and compiles Gurobi's bundled C++ wrapper sources statically so its stdlib ABI matches DTWC++.
function(dtwc_find_gurobi)
  if(TARGET dtwc_gurobi_cxx)
    return()
  endif()

  set(_search_roots "")
  if(DEFINED GUROBI_HOME AND EXISTS "${GUROBI_HOME}/include/gurobi_c++.h")
    list(APPEND _search_roots "${GUROBI_HOME}")
  endif()
  if(DEFINED ENV{GUROBI_HOME} AND NOT "$ENV{GUROBI_HOME}" STREQUAL "")
    list(APPEND _search_roots "$ENV{GUROBI_HOME}")
  endif()

  set(_platform_globs "")
  if(WIN32)
    file(GLOB _platform_globs LIST_DIRECTORIES true "C:/gurobi*/win64")
  elseif(APPLE)
    file(GLOB _platform_globs LIST_DIRECTORIES true "/Library/gurobi*/macos_universal2" "/Library/gurobi*/mac64")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    file(GLOB _platform_globs LIST_DIRECTORIES true
      "/opt/gurobi*/armlinux64" "/opt/gurobi/armlinux64"
      "/opt/gurobi*/linux64" "/opt/gurobi/linux64")
  else()
    file(GLOB _platform_globs LIST_DIRECTORIES true
      "/opt/gurobi*/linux64" "/opt/gurobi/linux64"
      "/opt/gurobi*/armlinux64" "/opt/gurobi/armlinux64")
  endif()

  if(_platform_globs)
    list(SORT _platform_globs COMPARE NATURAL ORDER DESCENDING)
    list(APPEND _search_roots ${_platform_globs})
  endif()

  find_path(GUROBI_HOME
    NAMES include/gurobi_c++.h
    PATHS ${_search_roots}
    NO_DEFAULT_PATH
  )
  if(NOT GUROBI_HOME OR NOT EXISTS "${GUROBI_HOME}/include/gurobi_c++.h" OR NOT EXISTS "${GUROBI_HOME}/src/cpp/Model.h")
    return()
  endif()

  set(_lib_dir "${GUROBI_HOME}/lib")
  set(_bin_dir "${GUROBI_HOME}/bin")
  if(WIN32)
    file(GLOB _lib_candidates RELATIVE "${_lib_dir}" "${_lib_dir}/gurobi[0-9]*.lib")
    list(FILTER _lib_candidates EXCLUDE REGEX "gurobi_c\\+\\+|_light")
  elseif(APPLE)
    file(GLOB _lib_candidates RELATIVE "${_lib_dir}" "${_lib_dir}/libgurobi*.dylib")
    list(FILTER _lib_candidates EXCLUDE REGEX "_light")
  else()
    file(GLOB _lib_candidates RELATIVE "${_lib_dir}" "${_lib_dir}/libgurobi*.so")
    list(FILTER _lib_candidates EXCLUDE REGEX "_light")
  endif()

  set(_versions "")
  foreach(_entry IN LISTS _lib_candidates)
    if(_entry MATCHES "^(lib)?gurobi([0-9]+)\\.")
      list(APPEND _versions "${CMAKE_MATCH_2}")
    endif()
  endforeach()
  if(NOT _versions)
    return()
  endif()

  list(REMOVE_DUPLICATES _versions)
  list(SORT _versions COMPARE NATURAL ORDER DESCENDING)
  list(GET _versions 0 _selected_ver)
  list(LENGTH _versions _ver_count)
  if(_ver_count GREATER 1)
    message(STATUS "Multiple Gurobi C libraries in ${_lib_dir} (${_versions}); selecting ${_selected_ver}")
  endif()

  if(WIN32)
    find_library(_dtwc_grb_implib NAMES "gurobi${_selected_ver}" PATHS "${_lib_dir}" NO_DEFAULT_PATH)
    find_file(_dtwc_grb_dll NAMES "gurobi${_selected_ver}.dll" PATHS "${_bin_dir}" NO_DEFAULT_PATH)
    mark_as_advanced(_dtwc_grb_implib _dtwc_grb_dll)
    if(NOT _dtwc_grb_implib)
      return()
    endif()
    add_library(dtwc_gurobi_c SHARED IMPORTED GLOBAL)
    if(_dtwc_grb_dll)
      set_target_properties(dtwc_gurobi_c PROPERTIES
        IMPORTED_LOCATION "${_dtwc_grb_dll}"
        IMPORTED_IMPLIB "${_dtwc_grb_implib}"
      )
    else()
      set_target_properties(dtwc_gurobi_c PROPERTIES
        IMPORTED_LOCATION "${_dtwc_grb_implib}"
        IMPORTED_IMPLIB "${_dtwc_grb_implib}"
      )
    endif()
  else()
    find_library(_dtwc_grb_lib NAMES "gurobi${_selected_ver}" PATHS "${_lib_dir}" NO_DEFAULT_PATH)
    mark_as_advanced(_dtwc_grb_lib)
    if(NOT _dtwc_grb_lib)
      return()
    endif()
    add_library(dtwc_gurobi_c SHARED IMPORTED GLOBAL)
    set_target_properties(dtwc_gurobi_c PROPERTIES IMPORTED_LOCATION "${_dtwc_grb_lib}")
  endif()

  target_include_directories(dtwc_gurobi_c SYSTEM INTERFACE "${GUROBI_HOME}/include")

  file(GLOB _grb_cxx_sources CONFIGURE_DEPENDS "${GUROBI_HOME}/src/cpp/*.cpp")
  if(NOT _grb_cxx_sources)
    return()
  endif()
  add_library(dtwc_gurobi_cxx STATIC EXCLUDE_FROM_ALL ${_grb_cxx_sources})
  set_target_properties(dtwc_gurobi_cxx PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(MSVC OR (WIN32 AND CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC"))
    target_compile_definitions(dtwc_gurobi_cxx PRIVATE WIN64)
  endif()
  target_include_directories(dtwc_gurobi_cxx SYSTEM PUBLIC "${GUROBI_HOME}/include")
  target_link_libraries(dtwc_gurobi_cxx PUBLIC dtwc_gurobi_c)
endfunction()
