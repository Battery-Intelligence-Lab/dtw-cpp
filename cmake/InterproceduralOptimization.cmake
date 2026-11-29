# @file InterproceduralOptimization.cmake
# @brief Interprocedural optimization (LTO) enablement helper.
# Adapted for DTWC++ by Volkan Kumtepeli from aminya/project_options (The Unlicense).
# @date 04 Dec 2023

macro(dtwc_enable_ipo)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT result OUTPUT output)
  if(result)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
  else()
    message(SEND_ERROR "IPO is not supported: ${output}")
  endif()
endmacro()
