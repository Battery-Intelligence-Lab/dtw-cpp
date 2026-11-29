# @file CMakeLists.txt
# @brief Source and header registration for HiGHS, Gurobi, and Lagrangian root MIP solvers.
# @author Volkan Kumtepeli
# @date 17 Dec 2023

cmake_minimum_required(VERSION 3.26)
add_library(dtwc_mip_solvers OBJECT)
set_target_properties(dtwc_mip_solvers PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_sources(dtwc_mip_solvers
  PRIVATE
    mip_Gurobi.cpp
    mip_Highs.cpp
    lagrangian_root.cpp
  )
# The headers are the library's, included as <mip/...> through its set's base;
# this folder's own sources and Problem.cpp include them as "mip.hpp".
target_sources(dtwc_core
  PUBLIC FILE_SET HEADERS FILES
    mip.hpp
    nearest_medoid.hpp
    decode_assignment.hpp
    lagrangian_root.hpp
  )

target_include_directories(dtwc_mip_solvers PUBLIC .)
target_link_libraries(dtwc_mip_solvers
  PRIVATE
  dtwc_warnings
  dtwc_options
)

if(DTWC_ENABLE_GUROBI AND TARGET dtwc_gurobi_cxx)
  message(STATUS "Gurobi found and enabled")
  target_compile_definitions(dtwc_mip_solvers PUBLIC DTWC_ENABLE_GUROBI)
  target_link_libraries(dtwc_mip_solvers PRIVATE dtwc_gurobi_cxx)
endif()

if(DTWC_ENABLE_HIGHS AND TARGET highs::highs)
  target_compile_definitions(dtwc_mip_solvers PUBLIC DTWC_ENABLE_HIGHS)
  target_link_libraries(dtwc_mip_solvers PRIVATE highs::highs)
endif()
