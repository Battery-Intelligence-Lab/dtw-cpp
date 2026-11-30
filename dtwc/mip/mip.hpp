/**
 * @file mip.hpp
 * @brief Exact p-median MIP (ReVelle & Swain 1970, Balinski 1965) and LR-core functions.
 * @author Volkan Kumtepeli
 * @author Becky Perriment
 * @date 06 Nov 2022
 */

#pragma once

#include <string_view>
#include <vector>

namespace dtwc {
class Problem;

/// Solve the exact p-median MIP clustering formulation using Gurobi and store the result in @p prob.
/// @throws SolverError if Gurobi support is disabled, the model exceeds INT_MAX variables, or Gurobi fails/stops non-optimally.
void MIP_clustering_byGurobi(Problem &prob);
/// Solve the exact p-median MIP clustering formulation using HiGHS and store the result in @p prob.
/// @throws SolverError if HiGHS support is disabled, the model exceeds INT_MAX nonzeros, or HiGHS fails/stops non-optimally.
void MIP_clustering_byHiGHS(Problem &prob);

/// Runtime capability query used by bindings and artifact smoke tests.
[[nodiscard]] bool highs_solver_available() noexcept;

/// @brief LR-core EXACT clustering entry point (Method::LRCore).
/// Fills the distance matrix, seeds an upper bound from the k-medoids heuristic,
/// runs `mip::lagrangian_root_exact` directly on `prob`'s `DistanceMatrix`, and writes
/// the proven optimal `centroids_ind` / `clusters_ind` back into @p prob. The root is
/// the subgradient one and needs no solver.
void LR_core_clustering(Problem &prob);

namespace mip {

/// The compact p-median MIP of a Problem as the arrays HiGHS takes: linked HiGHS
/// solves it in MIP_clustering_byHiGHS, Python hands it to highspy. Column f·N + p
/// is x[f, p], point p served by medoid f; the diagonal x[f, f] opens f. Row 0 is
/// Σ_f x[f, f] = k, rows 1..N are Σ_f x[f, p] = 1, then for each f the N − 1 rows
/// x[f, p] − x[f, f] in (−∞, 0], p ≠ f. Only the N diagonal columns x[f, f] are
/// binary (integrality 1, HiGHS's kInteger); off-diagonal x[f, p] are continuous
/// (integrality 0, kContinuous) in [0, 1] because the assignment subproblem is TU
/// once the diagonal is fixed. Every column costs D(p, f) / scaling_factor.
struct PMedianModel
{
  int num_col{}, num_row{};
  std::vector<double> col_cost, col_lower, col_upper;
  std::vector<double> row_lower, row_upper; ///< Row bounds; filled with the CSC arrays below, empty for Gurobi's model.
  std::vector<int> a_start, a_index; ///< The constraint matrix column-wise (CSC).
  std::vector<double> a_value;
  std::vector<int> integrality;
  std::vector<double> start; ///< FastPAM's clustering as a MIP start; empty unless MIPSettings::warm_start.
};

/// Fill prob's distance matrix and build its model. The model indexes with `int`, as HiGHS
/// and Gurobi read it, so one with more than INT_MAX nonzeros (3N² − N) is SolverError, before the fill.
/// With MIPSettings::warm_start it computes a FastPAM incumbent start via `fast_pam_solve`
/// without mutating @p prob.
PMedianModel build_p_median_model(Problem &prob);

namespace detail {

bool try_solve_trivial_pmedian(Problem &prob);
PMedianModel build_p_median_model_impl(Problem &prob, bool build_csc);
bool try_accept_zero_cost_start(Problem &prob, const PMedianModel &model, std::string_view backend);

} // namespace detail

} // namespace mip
} // namespace dtwc
