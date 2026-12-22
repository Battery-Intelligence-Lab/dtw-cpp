/**
 * @file checkpoint.cpp
 * @brief Checkpoint save and load: a Problem's matrix as one `.dtwm` file.
 *
 * @author Volkan Kumtepeli
 * @date 29 Mar 2026
 */

#include "checkpoint.hpp"
#include "Problem.hpp"
#include "base/error.hpp"
#include "fileOperations.hpp" // utf8_to_path, the fs alias

#include <string>
#include <system_error>
#include <utility>

namespace dtwc {

CheckpointOptions &CheckpointOptions::set_directory(const fs::path &path)
{
  directory = path_to_utf8(path);
  return *this;
}

fs::path detail::checkpoint_path_fs(const Problem &prob, const fs::path &directory)
{
  const std::string &name = prob.name();
  require_file_name(name);
  return directory / utf8_to_path(name.empty() ? "distances.dtwm" : name + ".dtwm");
}

void detail::save_checkpoint_fs(const Problem &prob, const fs::path &directory)
{
  save_checkpoint(prob, path_to_utf8(directory));
}

bool detail::load_checkpoint_fs(Problem &prob, const fs::path &directory)
{
  return load_checkpoint(prob, path_to_utf8(directory));
}

fs::path checkpoint_path(const Problem &prob, const std::string &directory)
{
  return detail::checkpoint_path_fs(prob, utf8_to_path(directory));
}

void save_checkpoint(const Problem &prob, const std::string &path)
{
  // Every check before the filesystem is touched.
  const std::size_t n = prob.size();
  if (n == 0) throw InvalidInput("save_checkpoint: the Problem holds no series.");
  const auto identity = prob.distance_checkpoint_identity();
  const core::DistanceMatrix &matrix = prob.distance_matrix();
  if (matrix.size() != 0 && matrix.size() != n)
    throw InvalidInput("save_checkpoint: the distance matrix has " + std::to_string(matrix.size())
                       + " rows, but the Problem holds " + std::to_string(n) + " series.");

  // A matrix not yet allocated has no pair computed: the fill allocates it.
  const fs::path file = checkpoint_path(prob, path);
  if (matrix.size() == n)
    matrix.write(file, identity);
  else
    core::DistanceMatrix(n, prob.matrix_dtype()).write(file, identity);
}

bool load_checkpoint(Problem &prob, const std::string &path)
{
  const auto identity = prob.distance_checkpoint_identity();
  const fs::path file = checkpoint_path(prob, path);
  std::error_code ec;
  const bool exists = fs::exists(file, ec);
  if (ec) throw IOError("Cannot inspect the checkpoint in '" + path + "': " + ec.message());
  if (!exists) return false;

  auto loaded = core::DistanceMatrix::read(file, prob.size(), identity, prob.matrix_dtype());
  const bool complete = loaded.all_computed("load_checkpoint");
  prob.distMat = std::move(loaded);
  prob.filled_ = prob.distMat.size() > 0 && complete;
  return true;
}

} // namespace dtwc
