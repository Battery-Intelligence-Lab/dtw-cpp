/**
 * @file unit_test_Clock.cpp
 * @brief Unit test file for time Clock class
 *
 * @author Volkan Kumtepeli
 * @author Becky Perriment
 * @date 16 Dec 2023
 */

#include <dtwc.hpp>

#include <catch2/catch_test_macros.hpp>

#include <sstream>
#include <string>

using namespace dtwc;

TEST_CASE("Clock class functionality", "[Clock]")
{
  SECTION("Print duration outputs correct format")
  {
    std::ostringstream os;
    Clock::print_duration(os, 150.0); // 2 min 30 sec
    REQUIRE(os.str() == "2:30 min:sec\n");
  }

  SECTION("<< operator outputs correct format")
  {
    const Clock clk;
    std::ostringstream os;
    os << clk;
    REQUIRE(os.str().find("min:sec") != std::string::npos);
  }
}
