/**
 * @file unit_test_Problem.cpp
 * @brief Unit test file for Problem class
 *
 * @author Volkan Kumtepeli
 * @author Becky Perriment
 * @date 03 Dec 2023
 */

#include <dtwc.hpp>

#include "../support/scratch_directory.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

using namespace dtwc;

TEST_CASE("the result writer propagates a corrupt labelling",
          "[Problem][silhouette][taxonomy]")
{
  // The skip-and-warn guard caught every InvalidInput, so
  // a clusters_ind that disagrees with the data ("labels disagree") was
  // downgraded to a warning and the caller reported success with no file.
  // Only the undefined-score case (UndefinedScore) may be skipped.
  const dtwc::test_support::ScratchDirectory out{ "sil_corrupt" };

  std::vector<std::vector<data_t>> series{
    { 0.0, 1.0, 2.0 }, { 0.0, 2.0, 4.0 }, { 5.0, 5.0, 5.0 }
  };
  std::vector<std::string> names{ "a", "b", "c" };

  Problem prob{ "sil_corrupt" };
  prob.set_data(Data(std::move(series), std::move(names)));
  prob.set_n_clusters(2);
  prob.centroids_ind = { 0, 2 };

  // (a) clusters_ind of the wrong length: a data/labelling error, must throw.
  prob.clusters_ind = { 0, 1 };
  REQUIRE_THROWS_AS(dtwc::detail::write_result_files(prob, out.path, true), dtwc::InvalidInput);
  REQUIRE_FALSE(std::filesystem::exists(out.path / "sil_corrupt_silhouettes.csv"));

  // (b) an out-of-range label: likewise.
  prob.clusters_ind = { 0, 1, 7 };
  REQUIRE_THROWS_AS(dtwc::detail::write_result_files(prob, out.path, true), dtwc::InvalidInput);

  // (c) a valid labelling that realises only one cluster: still skipped.
  prob.clusters_ind = { 0, 0, 0 };
  REQUIRE_NOTHROW(dtwc::detail::write_result_files(prob, out.path, true));
  REQUIRE_FALSE(std::filesystem::exists(out.path / "sil_corrupt_silhouettes.csv"));

  // Non-vacuity: the two types really are distinguishable at the throw site.
  prob.clusters_ind = { 0, 1 };
  try {
    (void)scores::silhouette(prob);
    FAIL("silhouette accepted a clusters_ind of the wrong length");
  } catch (const dtwc::UndefinedScore &) {
    FAIL("a corrupt labelling was reported as an undefined score");
  } catch (const dtwc::InvalidInput &) {
    SUCCEED("a corrupt labelling raises the propagating InvalidInput");
  }
  prob.clusters_ind = { 0, 0, 0 };
  REQUIRE_THROWS_AS(scores::silhouette(prob), dtwc::UndefinedScore);

  REQUIRE_THROWS_AS(prob.set_clusters({ 0, 3 }), dtwc::InvalidInput); // the setter checks what the field does not
}

TEST_CASE("apply takes a valid Config's distance whatever valid distance the Problem held", "[Problem][apply]")
{
  // Standard DTW with ZeroCost, then ADTW with MissingStrategy::Error: each valid, though ADTW cannot take ZeroCost.
  Problem prob{ "apply" };
  prob.set_missing_strategy(core::MissingStrategy::ZeroCost);
  Config config;
  config.k = 2;
  config.variant.variant = core::DTWVariant::ADTW;
  apply(config, prob);
  CHECK(prob.variant_params().variant == core::DTWVariant::ADTW);
  CHECK(prob.missing_strategy() == core::MissingStrategy::Error);

  config.missing = core::MissingStrategy::ZeroCost; // ADTW with ZeroCost is no distance
  CHECK_THROWS_AS(apply(config, prob), dtwc::InvalidInput);
}

TEST_CASE("set_distance_matrix refuses with one text and keeps the old matrix",
          "[Problem][distance_matrix]")
{
  Problem prob{ "set_dm" };
  std::vector<std::vector<data_t>> series{ { 0.0, 1.0 }, { 2.0, 3.0 }, { 5.0, 6.0 } };
  prob.set_data(Data(std::move(series), { "a", "b", "c" }));
  const std::vector<double> good{ 0, 1, 2, 1, 0, 3, 2, 3, 0 };
  prob.set_distance_matrix(good.data(), 3, true);
  REQUIRE(prob.is_distance_matrix_filled());

  // A refusal names 0-based indices and leaves the matrix that was there.
  auto negative = good;
  negative[1] = negative[3] = -1.0;
  REQUIRE_THROWS_WITH(prob.set_distance_matrix(negative.data(), 3, true),
                      Catch::Matchers::ContainsSubstring("the distance between series 0 and 1 is -1")
                        && Catch::Matchers::ContainsSubstring("Mark a pair still to compute with NaN."));
  auto asymmetric = good;
  asymmetric[3] = 9.0; // (1, 0)
  REQUIRE_THROWS_WITH(prob.set_distance_matrix(asymmetric.data(), 3, true),
                      Catch::Matchers::ContainsSubstring("entry (1, 0) is 9.000000 but (0, 1) is 1.000000"));
  REQUIRE_THROWS_WITH(prob.set_distance_matrix(good.data(), 2, true),
                      Catch::Matchers::ContainsSubstring("the matrix is 2 x 2 but the Problem has 3 series"));
  REQUIRE(prob.is_distance_matrix_filled());
  CHECK(prob.dist_by_ind(0, 1) == 1.0);
  CHECK(prob.dist_by_ind(2, 1) == 3.0);

  // Column-major reads D(i, j) at i + j * n; a float array is stored at the matrix's width.
  const std::vector<float> column_major{ 0, 7, 8, 7, 0, 4, 8, 4, 0 };
  prob.set_distance_matrix(column_major.data(), 3, false);
  CHECK(prob.dist_by_ind(1, 0) == 7.0);
  CHECK(prob.dist_by_ind(2, 1) == 4.0);
}
