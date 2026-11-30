# @file CMakeLists.txt
# @brief Top-level CMake build configuration for DTWC++ libraries, CLI, tests, and bindings.
# @author Volkan Kumtepeli
# @date 18 Aug 2022

cmake_minimum_required(VERSION 3.26)

# Read the full PEP 440 release string from the single source of truth. CMake's
# project(VERSION) grammar accepts numeric components only, so prerelease tags
# (for example 2.0.0rc1) are stripped only for PROJECT_VERSION;
# DTWC_VERSION_STRING remains the exact artifact/API version everywhere else.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" DTWC_VERSION_STRING)
string(STRIP "${DTWC_VERSION_STRING}" DTWC_VERSION_STRING)
string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" DTWC_CMAKE_VERSION "${DTWC_VERSION_STRING}")
if(NOT DTWC_CMAKE_VERSION)
  message(FATAL_ERROR "VERSION must begin with MAJOR.MINOR.PATCH: '${DTWC_VERSION_STRING}'")
endif()

project(DTWC++ VERSION "${DTWC_CMAKE_VERSION}"
  DESCRIPTION "A C++ library for fast Dynamic Time Warping Clustering"
  HOMEPAGE_URL https://battery-intelligence-lab.github.io/dtw-cpp/
  LANGUAGES CXX C)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")

include(cmake/StandardProjectSettings.cmake)

option(DTWC_BUILD_EXAMPLES "Build example programs" OFF)
option(DTWC_BUILD_TESTING "Build unit tests" OFF)
option(DTWC_BUILD_BENCHMARK "Build benchmarks" OFF)
# PMU counters for the benchmarks, via Google Benchmark's BENCHMARK_ENABLE_LIBPFM
# and libpfm4 (MIT, benchmark-only, never redistributed). Linux on bare metal
# only: it needs perf_event_open, which macOS does not have at all and which
# virtualised hosts (GitHub runners, and usually WSL2) do not expose. Requesting
# it anywhere else is a hard error, not a quiet downgrade to wall-clock —
# see cmake/Dependencies.cmake.
option(DTWC_BENCHMARK_PMU "Benchmark PMU counters via libpfm4 (bare-metal Linux only)" OFF)
option(DTWC_BUILD_PYTHON "Build Python bindings (nanobind)" OFF)
option(DTWC_BUILD_MATLAB "Build MATLAB MEX bindings" OFF)
option(DTWC_DEV_MODE "Enable developer-only warnings, analyzers, and sanitizer options" OFF)
option(DTWC_ENABLE_COVERAGE "Enable coverage reporting for GCC or Clang" OFF)

# A dependency option set ON that cannot be honoured stops the configure; nothing
# is turned off behind the user's back. So a default is one the platform can honour.
# Gurobi defaults OFF: a binary linked with it needs the Gurobi DLL to load, and HiGHS
# solves the MIP without it.
option(DTWC_ENABLE_GUROBI "Enable Gurobi MIP solver (needs a Gurobi install, see GUROBI_HOME)" OFF)
option(DTWC_ENABLE_HIGHS "Enable HiGHS MIP solver" ON)
option(DTWC_ENABLE_CUDA "Enable CUDA GPU acceleration" OFF)
# Metal ships with Xcode, so it defaults ON on Apple and OFF elsewhere (${APPLE} is
# empty off Apple, so the default argument is then absent: OFF).
option(DTWC_ENABLE_METAL "Enable Metal GPU acceleration (Apple only)" ${APPLE})
option(DTWC_ENABLE_ARROW "Link Apache Arrow C++ for Parquet input (Arrow IPC input is read in every build)" OFF)
option(DTWC_ENABLE_YAML "Accept YAML (as well as TOML) files for dtwc_cl --config" ON)

# The bindings link dtwc_cli (dtwc::run), which links dtwc_io, so Arrow C++, in a build with Arrow: a binding never
# links Arrow C++ (Python reads Parquet through pyarrow, MATLAB with parquetread), so the two do not share a tree.
# Refused here, before Arrow is fetched.
if(DTWC_ENABLE_ARROW AND (DTWC_BUILD_PYTHON OR DTWC_BUILD_MATLAB))
  message(FATAL_ERROR
    "DTWC_ENABLE_ARROW=ON with DTWC_BUILD_PYTHON or DTWC_BUILD_MATLAB: the bindings link the CLI library, which links "
    "Arrow C++ in this build, and they read Parquet through pyarrow (Python) and parquetread (MATLAB) instead.\n"
    "  Configure the bindings in a build tree with -DDTWC_ENABLE_ARROW=OFF (the default), and Arrow in another.")
endif()

# Parallelism is a hard requirement, not a silent-optional: if OpenMP is not
# found the configure FAILS (dtwc/CMakeLists.txt) unless this explicit opt-out is
# given. With it ON, the build proceeds single-threaded with a loud warning and
# defines DTWC_SEQUENTIAL_BUILD on the dtwc targets (consumed by the runtime
# thread-warning in the parallelisation layer). This keeps "core builds without
# optional deps" as an EXPLICIT choice, never a silent serial fallback.
set(_dtwc_default_sequential OFF)
if(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
  set(_dtwc_default_sequential ON)
endif()
option(DTWC_ALLOW_SEQUENTIAL "Allow configuring without OpenMP (single-threaded, EXTREMELY slow) — explicit opt-out of the parallelism requirement" ${_dtwc_default_sequential})

# A MEX runs inside MATLAB's OWN private msvcp140.dll (R2024b ships 14.36).
# A std::mutex built by a newer STL's constexpr ctor is all-zeros and faults in
# that older runtime's _Mtx_lock, so opt every TU here - including the fetched
# HiGHS/llfio targets, which inline the ctor - back to the dynamic-init ctor.
# Directory scope means EVERY target configured in a DTWC_BUILD_MATLAB=ON tree
# gets it (the dtwc libraries, dtwc_mip_solvers, fetched HiGHS/llfio, dtwc_cl, tests, the Python
# module) - deliberately, since mixing defining and non-defining TUs is IFNDR;
# std::mutex layout is unchanged either way (MSVC STL <mutex> keeps the same
# _Mtx_storage member), only the constexpr-ness of its constructor.
if(DTWC_BUILD_MATLAB AND (MSVC OR (WIN32 AND CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")))
  add_compile_definitions(_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
endif()

# CUDA must be detected at directory scope (enable_language cannot be called
# inside a function). Do it here before dtwc_setup_dependencies().
if(DTWC_ENABLE_CUDA)
  if(APPLE)
    message(FATAL_ERROR
      "DTWC_ENABLE_CUDA=ON: CUDA is not supported on macOS. Apple dropped NVIDIA "
      "driver support in macOS 10.14 (Mojave).\n"
      "  Configure with -DDTWC_ENABLE_CUDA=OFF. Metal (DTWC_ENABLE_METAL, ON by default "
      "here) is the GPU backend on macOS; for CUDA use Linux or Windows with an NVIDIA GPU.")
  elseif(WIN32)
  # ── MSVC / Visual Studio generator CUDA fix ──────────────────────────────
  # MSBuild picks the latest CUDA .props/.targets in BuildCustomizations.
  # Each version expects a CUDA_PATH_Vxx_y env-var (e.g. CUDA_PATH_V13_2).
  # If a newer CUDA was partially installed (VS integration only, no env-var),
  # MSBuild gets an empty CudaToolkitDir and the build fails.
  #
  # Fix: scan the CUDA install root for all installed versions and set any
  # missing CUDA_PATH_Vxx_y env-vars so MSBuild can resolve any version.
    # Determine the CUDA base directory from CUDA_PATH or well-known location.
    if(DEFINED ENV{CUDA_PATH})
      file(TO_CMAKE_PATH "$ENV{CUDA_PATH}" _cuda_active)
      get_filename_component(_cuda_base "${_cuda_active}" DIRECTORY)
    else()
      set(_cuda_base "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA")
    endif()

    if(EXISTS "${_cuda_base}")
      file(GLOB _cuda_versions LIST_DIRECTORIES true "${_cuda_base}/v*")
      set(_cuda_best_ver "0.0")
      set(_cuda_best_path "")
      foreach(_vdir ${_cuda_versions})
        if(IS_DIRECTORY "${_vdir}" AND EXISTS "${_vdir}/bin/nvcc.exe")
          get_filename_component(_vname "${_vdir}" NAME)  # e.g. "v12.2"
          string(REGEX MATCH "([0-9]+)\\.([0-9]+)" _vm "${_vname}")
          if(_vm)
            set(_major "${CMAKE_MATCH_1}")
            set(_minor "${CMAKE_MATCH_2}")
            # Set the versioned env-var MSBuild expects (e.g. CUDA_PATH_V12_2)
            set(_env_name "CUDA_PATH_V${_major}_${_minor}")
            if(NOT DEFINED ENV{${_env_name}})
              file(TO_CMAKE_PATH "${_vdir}" _vdir_cmake)
              set(ENV{${_env_name}} "${_vdir_cmake}")
              message(STATUS "Set missing ${_env_name} = ${_vdir_cmake}")
            endif()
            # Track the newest installed toolkit for the fallback when CUDA_PATH is unset.
            if("${_major}.${_minor}" VERSION_GREATER "${_cuda_best_ver}")
              set(_cuda_best_ver "${_major}.${_minor}")
              set(_cuda_best_path "${_vdir}")
            endif()
          endif()
        endif()
      endforeach()

      # If CUDA_PATH is not set, point it at the newest version found.
      if(NOT DEFINED ENV{CUDA_PATH} AND NOT "${_cuda_best_path}" STREQUAL "")
        file(TO_CMAKE_PATH "${_cuda_best_path}" _cuda_best_cmake)
        set(ENV{CUDA_PATH} "${_cuda_best_cmake}")
        message(STATUS "Set CUDA_PATH = ${_cuda_best_cmake} (auto-detected)")
      endif()
    endif()
  endif()

  # ── Linux CUDA hints ──────────────────────────────────────────────────
  # Standard CUDA Toolkit installs land in /usr/local/cuda (a symlink).
  # If nvcc is not on PATH, help check_language() find it.
  if(UNIX AND NOT APPLE AND NOT DEFINED CMAKE_CUDA_COMPILER)
    if(DEFINED ENV{CUDA_PATH})
      set(_nvcc_hint "$ENV{CUDA_PATH}/bin/nvcc")
    else()
      set(_nvcc_hint "/usr/local/cuda/bin/nvcc")
    endif()
    if(EXISTS "${_nvcc_hint}")
      set(CMAKE_CUDA_COMPILER "${_nvcc_hint}" CACHE FILEPATH "CUDA compiler")
      message(STATUS "Auto-detected nvcc at ${_nvcc_hint}")
    endif()
  endif()

  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    # Set default CUDA arch list before enable_language(CUDA) — CMake reads this at language-enable time.
    # Compute capability 8.0 (Ampere, 2020) is the floor: the fill refuses an older GPU. Machine code for
    # A30/A100 (80), RTX 30 (86), Ada/L40S (89) and H100 (90), and PTX of 90 for later GPUs to compile at load.
    # Override with -DCMAKE_CUDA_ARCHITECTURES=... or -DDTWC_CUDA_ARCH_LIST=... on the command line.
    set(DTWC_CUDA_ARCH_LIST "80-real;86-real;89-real;90" CACHE STRING
        "CUDA architectures to compile for (default: compute capability 8.0 to 9.0, PTX for later GPUs)")
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES
       OR CMAKE_CUDA_ARCHITECTURES STREQUAL ""
       OR (DEFINED _DTWC_CUDA_ARCH_LIST_APPLIED AND CMAKE_CUDA_ARCHITECTURES STREQUAL _DTWC_CUDA_ARCH_LIST_APPLIED))
      set(CMAKE_CUDA_ARCHITECTURES "${DTWC_CUDA_ARCH_LIST}" CACHE STRING
          "CUDA architectures (set from DTWC_CUDA_ARCH_LIST)" FORCE)
      set(_DTWC_CUDA_ARCH_LIST_APPLIED "${DTWC_CUDA_ARCH_LIST}" CACHE INTERNAL
          "Last DTWC_CUDA_ARCH_LIST value propagated to CMAKE_CUDA_ARCHITECTURES")
    endif()

    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    # Set CUDA C++ standard to match the host (C++20)
    # Requires CMake >= 3.25 (enforced by cmake_minimum_required) and CUDA >= 12.0
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    message(STATUS "CUDA found: ${CMAKE_CUDA_COMPILER_VERSION}")
    message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

    # ── Persist toolkit path for MSBuild at build time ─────────────────────
    # set(ENV{...}) only affects the CMake process; the MSBuild invocation
    # from "cmake --build" is a separate process that won't see it.
    # Write a Directory.Build.props so MSBuild can resolve CudaToolkitDir
    # even when the versioned env-var (CUDA_PATH_Vxx_y) is absent.
    #
    # IMPORTANT: The VS generator always picks the newest CUDA .targets in
    # BuildCustomizations. If that version is newer than the installed GPU
    # driver supports, builds succeed but binaries crash at runtime.
    # We pin CudaToolkitCustomDir to CUDA_PATH (the user's chosen version)
    # when it differs from what the VS generator selected.
    if(WIN32 AND CMAKE_GENERATOR MATCHES "Visual Studio")
      # Determine the toolkit dir from CUDA_PATH if set, otherwise from
      # the compiler path that check_language found.
      if(DEFINED ENV{CUDA_PATH})
        file(TO_CMAKE_PATH "$ENV{CUDA_PATH}" _cuda_toolkit_dir)
      else()
        get_filename_component(_cuda_toolkit_dir "${CMAKE_CUDA_COMPILER}" DIRECTORY)  # .../bin
        get_filename_component(_cuda_toolkit_dir "${_cuda_toolkit_dir}" DIRECTORY)     # .../vX.Y
      endif()
      file(TO_NATIVE_PATH "${_cuda_toolkit_dir}\\" _cuda_toolkit_native)
      set(_dbp "${CMAKE_BINARY_DIR}/Directory.Build.props")
      if(NOT EXISTS "${_dbp}")
        file(WRITE "${_dbp}"
"<Project>\n\
  <PropertyGroup>\n\
    <CudaToolkitCustomDir>${_cuda_toolkit_native}</CudaToolkitCustomDir>\n\
  </PropertyGroup>\n\
</Project>\n")
        message(STATUS "Generated ${_dbp} — pinned CudaToolkitCustomDir to ${_cuda_toolkit_native}")
      endif()
    endif()
  else()
    message(FATAL_ERROR
      "DTWC_ENABLE_CUDA=ON but there is no usable CUDA compiler (nvcc is missing, or it cannot compile with this host compiler).\n"
      "  Set the CUDA_PATH env-var, or pass -DCMAKE_CUDA_COMPILER=<path-to-nvcc>; "
      "to build without CUDA, pass -DDTWC_ENABLE_CUDA=OFF.")
  endif()
endif()

# Metal (Apple GPU) — macOS/iOS only. Needs Objective-C++ language + framework linkage.
if(DTWC_ENABLE_METAL)
  if(NOT APPLE)
    message(FATAL_ERROR
      "DTWC_ENABLE_METAL=ON: Metal exists only on Apple platforms, and this is ${CMAKE_SYSTEM_NAME}.\n"
      "  Configure with -DDTWC_ENABLE_METAL=OFF (a build directory made before Metal "
      "defaulted to Apple only has it cached ON); use CUDA (-DDTWC_ENABLE_CUDA=ON) for an NVIDIA GPU.")
  endif()
  enable_language(OBJCXX)
  # Metal and Foundation frameworks ship with the base SDK; no find_package needed.
  set(DTWC_HAS_METAL_DETECTED ON)
  message(STATUS "Metal enabled — dtwc/metal will be built")
endif()

include(cmake/Dependencies.cmake)
if(DTWC_ENABLE_GUROBI)
  dtwc_find_gurobi()
  if(NOT TARGET dtwc_gurobi_cxx)
    message(FATAL_ERROR
      "DTWC_ENABLE_GUROBI=ON but Gurobi was not found.\n"
      "  Set GUROBI_HOME to the Gurobi installation (for example C:/gurobi1301/win64, "
      "/opt/gurobi1301/linux64 or /Library/gurobi1301/macos_universal2); "
      "to build without Gurobi, pass -DDTWC_ENABLE_GUROBI=OFF (HiGHS then solves the MIP).")
  endif()
endif()
include(cmake/ProjectOptions.cmake)

include(cmake/PreventInSourceBuilds.cmake)
dtwc_setup_dependencies()
dtwc_setup_options()
dtwc_global_options()
dtwc_local_options()

add_subdirectory(dtwc bin)

# Runtime bindings and executables consume the full version through this
# PUBLIC definition, avoiding hand-maintained Python/MATLAB/CLI literals.
target_compile_definitions(dtwc_core PUBLIC DTWC_VERSION_STRING="${DTWC_VERSION_STRING}")

if(PROJECT_IS_TOP_LEVEL AND NOT SKBUILD)
  add_executable(dtwc_cl
    dtwc/dtwc_cl.cpp
  )

  target_link_libraries(dtwc_cl
    PRIVATE
    dtwc_cli
    dtwc_warnings
    dtwc_options
  )

  # File properties (name, version, copyright) of dtwc_cl.exe. FILEVERSION takes
  # four integers, so the prerelease tag stays out of them and in the text fields.
  if(WIN32)
    enable_language(RC)
    set(DTWC_RC_VERSION "${PROJECT_VERSION_MAJOR},${PROJECT_VERSION_MINOR},${PROJECT_VERSION_PATCH},0")
    configure_file(dtwc/dtwc_cl.rc.in "${CMAKE_CURRENT_BINARY_DIR}/dtwc_cl.rc" @ONLY)
    target_sources(dtwc_cl PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/dtwc_cl.rc")
    # The process code page becomes UTF-8, so argv and every narrow-string file API
    # read the user's paths intact (Windows 10 1903+). A .manifest source is merged
    # with the linker's own default manifest; the same resource in the .rc would
    # clash with it ("duplicate resource: type MANIFEST" from lld-link).
    target_sources(dtwc_cl PRIVATE dtwc/dtwc_cl.manifest)
  endif()

  install(TARGETS dtwc_cl
    RUNTIME DESTINATION bin
    COMPONENT runtime)
  if(TARGET highs)
    get_target_property(_dtwc_highs_type highs TYPE)
    if(_dtwc_highs_type STREQUAL "SHARED_LIBRARY")
      if(APPLE)
        set_target_properties(highs PROPERTIES INSTALL_RPATH "@loader_path")
      elseif(UNIX)
        set_target_properties(highs PROPERTIES INSTALL_RPATH "$ORIGIN")
      endif()
      install(TARGETS highs
        RUNTIME DESTINATION bin COMPONENT runtime
        LIBRARY DESTINATION lib NAMELINK_SKIP COMPONENT runtime)
    endif()
    unset(_dtwc_highs_type)
  endif()
  # cl and clang-cl: the Visual C++ runtime and the OpenMP runtime go into bin/ beside
  # dtwc_cl.exe. Windows ships neither, so without these copies the archive starts only
  # where the Visual C++ Redistributable is installed. The module adds cl's vcomp140 but,
  # under clang-cl, not LLVM's libomp.dll: the DLL of the import library dtwc/CMakeLists.txt
  # links (<LLVM>/lib/libomp.lib), in that release's bin/. DTWC_MSVC_CLI names the
  # dtwc_cl.exe of a cl build's install; the release workflow packs it as dtwc_cl_msvc.exe
  # beside the clang-cl build, with the vcomp140.dll that install put beside it.
  # THIRD_PARTY_LICENSES.md gives the terms; smoke_release_archive.py checks the imports.
  if(MSVC OR (WIN32 AND CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC"))
    set(CMAKE_INSTALL_OPENMP_LIBRARIES ON)
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_COMPONENT runtime)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND OpenMP_omp_LIBRARY)
      get_filename_component(_dtwc_libomp "${OpenMP_omp_LIBRARY}/../../bin/libomp.dll" ABSOLUTE)
      list(APPEND CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS "${_dtwc_libomp}")
      unset(_dtwc_libomp)
    endif()
    set(DTWC_MSVC_CLI "" CACHE FILEPATH "dtwc_cl.exe of a cl build's install, packed as bin/dtwc_cl_msvc.exe")
    if(DTWC_MSVC_CLI)
      install(PROGRAMS "${DTWC_MSVC_CLI}" DESTINATION bin RENAME dtwc_cl_msvc.exe COMPONENT runtime)
      get_filename_component(_dtwc_msvc_bin "${DTWC_MSVC_CLI}" DIRECTORY)
      list(APPEND CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS "${_dtwc_msvc_bin}/vcomp140.dll")
      unset(_dtwc_msvc_bin)
    endif()
    include(InstallRequiredSystemLibraries)
  endif()
  install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
    "${CMAKE_CURRENT_SOURCE_DIR}/README.md"
    "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_LICENSES.md"
    DESTINATION share/doc/dtwc
    COMPONENT runtime)
  # Apache-2.0 §4(a)/(d) for the vendored nanoarrow, referenced by
  # THIRD_PARTY_LICENSES.md as `nanoarrow/LICENSE.txt` and `nanoarrow/NOTICE.txt`.
  install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/dtwc/extern/nanoarrow/LICENSE.txt"
    "${CMAKE_CURRENT_SOURCE_DIR}/dtwc/extern/nanoarrow/NOTICE.txt"
    DESTINATION share/doc/dtwc/nanoarrow
    COMPONENT runtime)
  # The vendored fast_float is Apache-2.0 OR MIT OR BSL-1.0; THIRD_PARTY_LICENSES.md
  # names the election and refers to these three upstream texts.
  install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/dtwc/extern/fast_float/LICENSE-APACHE"
    "${CMAKE_CURRENT_SOURCE_DIR}/dtwc/extern/fast_float/LICENSE-BOOST"
    "${CMAKE_CURRENT_SOURCE_DIR}/dtwc/extern/fast_float/LICENSE-MIT"
    DESTINATION share/doc/dtwc/fast_float
    COMPONENT runtime)

  # The archive is unpacked anywhere, so the CLI must resolve its bundled shared
  # libraries relative to its own location. HiGHS builds SHARED on Unix (its own
  # default, which cmake/Dependencies.cmake keeps), so `dtwc_cl` records
  # @rpath/libhighs.*; with no INSTALL_RPATH the packed binary carries NO LC_RPATH
  # and dyld/ld.so cannot find it at all. This must not be conditional on OpenMP.
  if(APPLE)
    set_target_properties(dtwc_cl PROPERTIES INSTALL_RPATH "@loader_path/../lib")
  elseif(UNIX)
    set_target_properties(dtwc_cl PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
  endif()

  # macOS: bundle LLVM's OpenMP runtime beside the CLI. Two traps here:
  #   1. CMake names the cache variable after the entry in OpenMP_CXX_LIB_NAMES
  #      — `libomp` for AppleClang, `omp` only for the WIN32 branch in
  #      dtwc/CMakeLists.txt — so the name must be looked up, not assumed.
  #   2. find_package(OpenMP) runs in dtwc/CMakeLists.txt, so OpenMP_CXX_FOUND
  #      is a subdirectory-scope variable and is EMPTY here. Only the cache
  #      entries reach this scope; the summary block below reads the target
  #      property for the same reason.
  if(APPLE)
    set(_dtwc_omp_lib "")
    foreach(_dtwc_omp_name IN LISTS OpenMP_CXX_LIB_NAMES)
      if(OpenMP_${_dtwc_omp_name}_LIBRARY)
        set(_dtwc_omp_lib "${OpenMP_${_dtwc_omp_name}_LIBRARY}")
        break()
      endif()
    endforeach()
    if(_dtwc_omp_lib)
      get_filename_component(_dtwc_omp_file "${_dtwc_omp_lib}" NAME)
      install(FILES "${_dtwc_omp_lib}" DESTINATION lib COMPONENT runtime)
      # libomp records an absolute or @rpath install name (line 2 of `otool -D`), which
      # dtwc_cl copies into its load command; repoint that exact string at @rpath/<file>
      # so the bundled copy loads on a machine without Homebrew. Only dtwc_cl is rewritten
      # (not the copied dylib, preserving Homebrew's code signature).
      execute_process(
        COMMAND otool -D "${_dtwc_omp_lib}"
        OUTPUT_VARIABLE _dtwc_omp_id
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _dtwc_omp_id_rc
        ERROR_QUIET)
      if(_dtwc_omp_id_rc EQUAL 0 AND _dtwc_omp_id MATCHES "\n")
        string(REGEX REPLACE "^[^\n]*\n" "" _dtwc_omp_id "${_dtwc_omp_id}")
      else()
        set(_dtwc_omp_id "${_dtwc_omp_lib}")
      endif()
      install(CODE "
        execute_process(COMMAND install_name_tool -change \"${_dtwc_omp_id}\"
          \"@rpath/${_dtwc_omp_file}\" \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/dtwc_cl\"
          COMMAND_ERROR_IS_FATAL ANY)
      " COMPONENT runtime)
      unset(_dtwc_omp_id)
      unset(_dtwc_omp_id_rc)
    endif()
    unset(_dtwc_omp_lib)
    unset(_dtwc_omp_file)
    unset(_dtwc_omp_name)
  elseif(UNIX AND CMAKE_CXX_COMPILER_ID MATCHES ".*Clang")
    # Linux release archives compiled with Clang bundle LLVM's OpenMP runtime
    # under lib/ using its ELF SONAME so $ORIGIN/../lib resolves on older distros
    # without requiring a system libomp package (we never bundle GPL libgomp).
    set(_dtwc_omp_lib "")
    foreach(_dtwc_omp_name IN LISTS OpenMP_CXX_LIB_NAMES)
      if(OpenMP_${_dtwc_omp_name}_LIBRARY)
        get_filename_component(_dtwc_omp_cand "${OpenMP_${_dtwc_omp_name}_LIBRARY}" NAME)
        if(_dtwc_omp_cand MATCHES "^libomp\\.so")
          set(_dtwc_omp_lib "${OpenMP_${_dtwc_omp_name}_LIBRARY}")
          break()
        endif()
      endif()
    endforeach()
    if(_dtwc_omp_lib)
      get_filename_component(_dtwc_omp_real "${_dtwc_omp_lib}" REALPATH)
      execute_process(
        COMMAND readelf -d "${_dtwc_omp_real}"
        OUTPUT_VARIABLE _dtwc_omp_dyn
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _dtwc_omp_dyn_rc
        ERROR_QUIET)
      if(_dtwc_omp_dyn_rc EQUAL 0 AND _dtwc_omp_dyn MATCHES "\\(SONAME\\)[^[]*\\[([^]]+)\\]")
        set(_dtwc_omp_soname "${CMAKE_MATCH_1}")
      else()
        get_filename_component(_dtwc_omp_soname "${_dtwc_omp_lib}" NAME)
      endif()
      install(FILES "${_dtwc_omp_real}"
        DESTINATION lib
        RENAME "${_dtwc_omp_soname}"
        PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE
        COMPONENT runtime)
      unset(_dtwc_omp_dyn)
      unset(_dtwc_omp_dyn_rc)
      unset(_dtwc_omp_soname)
      unset(_dtwc_omp_real)
    endif()
    unset(_dtwc_omp_cand)
    unset(_dtwc_omp_lib)
    unset(_dtwc_omp_name)
  endif()
endif()

if(PROJECT_IS_TOP_LEVEL AND DTWC_BUILD_TESTING)
  include(CTest)
  # A CPM-built Arrow caches BUILD_TESTING=OFF, which leaves CTest's enable_testing() out: register the tests anyway.
  enable_testing()
  include(cmake/DtwcTest.cmake)
  add_subdirectory(tests)
endif()

if(DTWC_BUILD_EXAMPLES)
  add_subdirectory(examples/cpp)
endif()

if(DTWC_BUILD_BENCHMARK)
  add_subdirectory(benchmarks)
endif()

if(DTWC_BUILD_PYTHON)
  add_subdirectory(python)
endif()

if(DTWC_BUILD_MATLAB)
  add_subdirectory(bindings/matlab)
endif()

if(PROJECT_IS_TOP_LEVEL AND NOT TARGET write-licenses)
  cpm_licenses_create_disclaimer_target(write-licenses "${CMAKE_BINARY_DIR}/third_party.txt" "${CPM_PACKAGES}")
endif()

if(PROJECT_IS_TOP_LEVEL AND NOT SKBUILD)
  set(CPACK_PACKAGE_NAME "dtwc")
  set(CPACK_PACKAGE_VENDOR "Battery Intelligence Lab, University of Oxford")
  set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "DTWC++ Dynamic Time Warping clustering CLI")
  set(CPACK_PACKAGE_VERSION "${DTWC_VERSION_STRING}")
  set(CPACK_PACKAGE_FILE_NAME
      "dtwc-${DTWC_VERSION_STRING}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
  set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
  set(CPACK_RESOURCE_FILE_README "${CMAKE_CURRENT_SOURCE_DIR}/README.md")
  # Package only the runtime component so third-party dev headers (e.g. HiGHS extern/zstr) are excluded.
  set(CPACK_INSTALL_CMAKE_PROJECTS "${CMAKE_BINARY_DIR};${PROJECT_NAME};runtime;/")
  set(CPACK_ARCHIVE_COMPONENT_INSTALL OFF)
  set(CPACK_INCLUDE_TOPLEVEL_DIRECTORY ON)
  set(CPACK_PACKAGE_CHECKSUM SHA256)
  if(WIN32)
    set(CPACK_GENERATOR "ZIP")
  else()
    set(CPACK_GENERATOR "TGZ")
  endif()
  include(CPack)
endif()

# ── Configuration summary ──────────────────────────────────────────────────
if(PROJECT_IS_TOP_LEVEL)
  # Determine what was actually found
  set(_omp_status "OFF")
  # OpenMP is found inside dtwc/CMakeLists.txt — check the compile definition
  # or the imported target, which are visible in parent scope.
  get_target_property(_dtwc_defs dtwc_core INTERFACE_COMPILE_DEFINITIONS)
  if(_dtwc_defs MATCHES "DTWC_HAS_OPENMP")
    set(_omp_status "ON")
    # Try to extract version from cache (set by FindOpenMP)
    if(DEFINED CACHE{OpenMP_CXX_SPEC_DATE})
      set(_omp_status "ON (spec ${OpenMP_CXX_SPEC_DATE})")
    endif()
  endif()

  set(_gurobi_status "OFF")
  if(TARGET dtwc_gurobi_cxx)
    set(_gurobi_status "ON (${GUROBI_HOME})")
  endif()

  set(_highs_status "OFF")
  if(TARGET highs::highs)
    set(_highs_status "ON")
  endif()

  # CUDA and Metal read the definition the code is compiled with, not the request:
  # a job that asserts "CUDA: ON" here proves the build has CUDA.
  set(_cuda_status "OFF")
  if(_dtwc_defs MATCHES "DTWC_HAS_CUDA")
    set(_cuda_status "ON (${CMAKE_CUDA_COMPILER_VERSION})")
  endif()

  set(_metal_status "OFF")
  if(_dtwc_defs MATCHES "DTWC_HAS_METAL")
    set(_metal_status "ON (Apple GPU)")
  endif()

  message(STATUS "")
  message(STATUS "╔══════════════════════════════════════════════════╗")
  message(STATUS "║  DTWC++ ${DTWC_VERSION_STRING} Configuration Summary")
  message(STATUS "╠══════════════════════════════════════════════════╣")
  message(STATUS "║  Compiler:  ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
  message(STATUS "║  OpenMP:    ${_omp_status}")
  message(STATUS "║  CUDA:      ${_cuda_status}")
  message(STATUS "║  Metal:     ${_metal_status}")
  message(STATUS "║  Gurobi:    ${_gurobi_status}")
  message(STATUS "║  HiGHS:     ${_highs_status}")
  message(STATUS "║  Testing:   ${DTWC_BUILD_TESTING}")
  message(STATUS "╚══════════════════════════════════════════════════╝")
  message(STATUS "")

  if(NOT TARGET dtwc_gurobi_cxx AND NOT TARGET highs::highs)
    if(DTWC_BUILD_PYTHON)
      message(STATUS "No linked MIP solver: Python's method='mip' solves with highspy, a dependency of dtwcpp.")
    else()
      message(WARNING
        "No MIP solver available — MIP-based clustering (Method::MIP) will fail at runtime.\n"
        "  Enable at least one: -DDTWC_ENABLE_GUROBI=ON or -DDTWC_ENABLE_HIGHS=ON")
    endif()
  endif()
endif()
