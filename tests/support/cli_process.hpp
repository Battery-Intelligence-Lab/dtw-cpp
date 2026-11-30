/**
 * @file cli_process.hpp
 * @brief Finds the dtwc_cl built beside a test executable and runs it, capturing its streams.
 *
 * @author Volkan Kumtepeli
 * @date 30 Nov 2026
 */

#pragma once

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#include <sys/wait.h>
#else
#include <sys/wait.h>
#endif

namespace dtwc::test_support {

inline std::string read_text(const std::filesystem::path &path)
{
  std::ifstream input(path, std::ios::binary);
  REQUIRE(input.good());
  return { std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>() };
}

/// Directory holding this test executable, which is also where dtwc_cl is linked. Asked of the OS rather than of
/// argv[0]: Catch2 strips the directory from argv[0], and the working directory is the source root, not the build.
inline std::filesystem::path executable_directory()
{
  namespace fs = std::filesystem;
#ifdef _WIN32
  std::wstring buffer(4096, L'\0');
  const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
  REQUIRE(length > 0);
  REQUIRE(length < buffer.size());
  return fs::path(buffer.substr(0, length)).parent_path();
#elif defined(__APPLE__)
  std::uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size); // reports the required size
  std::string buffer(size, '\0');
  REQUIRE(_NSGetExecutablePath(buffer.data(), &size) == 0);
  return fs::canonical(fs::path(buffer.c_str())).parent_path();
#else
  return fs::canonical("/proc/self/exe").parent_path();
#endif
}

/// Path of the dtwc_cl binary built alongside this test.
inline std::filesystem::path cli_executable()
{
  std::filesystem::path candidate = executable_directory() / "dtwc_cl";
  if (!std::filesystem::exists(candidate)) candidate.replace_extension(".exe");
  INFO("dtwc_cl not found next to the test executable: " << candidate.string());
  REQUIRE(std::filesystem::is_regular_file(candidate));
  return candidate;
}

struct CommandResult
{
  int exit_code{ 0 };
  std::string out;
  std::string err;
};

/// Run a command, capturing its streams through files: the streams matter as much as the status, and redirection is
/// the one capture route that behaves identically under cmd.exe and a POSIX shell.
inline CommandResult run(const std::vector<std::string> &argv, const std::filesystem::path &scratch)
{
  const std::filesystem::path out_path = scratch / "stdout.txt";
  const std::filesystem::path err_path = scratch / "stderr.txt";
  std::string command;
  for (const auto &argument : argv) command += '"' + argument + "\" ";
  command += "> \"" + out_path.string() + "\" 2> \"" + err_path.string() + '"';
#ifdef _WIN32
  command = '"' + command + '"'; // cmd.exe /C strips the outer quote pair; the extra pair keeps every argument intact
#endif
  const int status = std::system(command.c_str());
#ifdef _WIN32
  const int exit_code = status;
#else
  const int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
  return { exit_code, read_text(out_path), read_text(err_path) };
}

} // namespace dtwc::test_support
