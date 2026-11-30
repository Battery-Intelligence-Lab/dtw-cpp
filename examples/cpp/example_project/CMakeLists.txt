# @file CMakeLists.txt
# @brief Standalone consumer CMake project importing DTWC++ via CPM.
# @author Volkan Kumtepeli
# @date 03 Apr 2026

cmake_minimum_required(VERSION 3.26)

project(MY_AWESOME_PROJECT VERSION "0.0.1"
        LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)

include(CPM.cmake)

CPMAddPackage(
    NAME dtw-cpp
    GITHUB_REPOSITORY Battery-Intelligence-Lab/dtw-cpp
    GIT_TAG aa434944b64ae875a133f15323bd63e995556d57  # a commit of develop; the v2.0.0 tag replaces it at the release
)

add_executable(MY_AWESOME_PROJECT 
              main.cpp)

target_link_libraries(MY_AWESOME_PROJECT dtwc++)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
