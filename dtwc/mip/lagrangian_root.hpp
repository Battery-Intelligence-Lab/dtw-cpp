/**
 * @file lagrangian_root.hpp
 * @brief Lagrangian root bound for the p-median (k-medoids) problem — the bound
 *        engine of the "LR-core" exact solver.
 *
 * @details Dualizing the assignment equalities `Σ_i x_ij = 1` with multipliers
 * μ ∈ R^N decouples the p-median inner problem per candidate medoid. Define the
 * facility score
 *
 *     ρ_i(μ) = Σ_j min(0, D_ij − μ_j),
 *
 * open the k most negative scores S_k(μ), and
 *
 *     L(μ) = Σ_j μ_j + Σ_{i ∈ S_k(μ)} ρ_i(μ)
 *
 * is a valid LOWER BOUND on the optimal p-median cost for every μ (Cornuéjols,
 * Fisher, & Nemhauser 1977, https://doi.org/10.1287/mnsc.23.8.789). Because the
 * inner polytope's matrix (Cardinality + Linking) is totally unimodular for all
 * N (docs/content/math/lr-core.md §2.2), Geoffrion's (1974, Vol. 2,
 * https://doi.org/10.1007/BFb0120690) theorem makes max_μ L(μ) equal the full LP
 * relaxation bound — obtained matrix-free, streaming D once per iteration, never
 * forming the N²-column LP. We maximize L by subgradient ascent with Polyak
 * (1969, https://doi.org/10.1016/0041-5553(69)90061-5) steps and Camerini-Fratta-
 * Maffioli (1975, https://doi.org/10.1007/BFb0120697) direction deflection off a
 * heuristic upper bound (FastPAM), repair a feasible primal each iteration (assign
 * to nearest open medoid), apply Beasley (1993, https://doi.org/10.1016/0377-2217(93)90118-7)
 * reduced-cost fixing, and report the gap. On clustered / real data the root
 * typically certifies the heuristic optimal.
 *
 * Full derivation: `docs/content/math/lr-core.md`.
 *
 * @author Volkan Kumtepeli
 * @date 07 Jul 2026
 */

#pragma once

#include "../base/settings.hpp" // index_t

#include <cstdint>
#include <vector>

namespace dtwc::mip {

/// @brief Result of a Lagrangian-root solve. Bounds are in RAW distance units
///        (unscaled Σ_j min_{i∈S} D_ij), so they compare directly to a
///        brute-force IP oracle and to a recomputed MIP-solution cost.
struct LagrangianResult
{
  double lower_bound = 0.0;         ///< best L(μ): a valid lower bound on the optimum.
  double upper_bound = 0.0;         ///< best primal-repair cost: a valid upper bound.
  double gap = 0.0;                 ///< (upper_bound − lower_bound) / max(|upper_bound|, ε).
  bool certified_optimal = false;   ///< gap ≤ rel_gap_tol — the primal solution is proven optimal.
  std::vector<index_t> medoids;     ///< k medoid point indices of the best primal (ascending).
  std::vector<index_t> labels;      ///< labels[j] = medoid POINT INDEX serving point j.
  std::vector<double> multipliers;  ///< μ at termination (size N).
  int iterations = 0;               ///< subgradient iterations actually run (root dual).
  index_t n_core = 0;               ///< candidate medoids surviving reduced-cost fixing (≤ N) = core.size().
  std::vector<index_t> core;        ///< candidate facilities surviving reduced-cost fixing, ascending.
  std::int64_t nodes = 0;           ///< exact B&B nodes explored (lagrangian_root_exact); 0 for the bound-only routines.
};

/**
 * @brief Lagrangian root bound on a dense distance matrix.
 *
 * @param D          Row-major N×N distances; symmetric, `D[i*N+i] == 0`, `D ≥ 0`.
 * @param N          Number of points.
 * @param k          Number of medoids, 1 ≤ k ≤ N.
 * @param initial_ub A heuristic upper bound (e.g. FastPAM cost). If ≤ 0 the
 *                   routine bootstraps its own bound from the first primal repair.
 * @return Lower/upper bounds, gap, the best primal clustering, and n_core.
 * @throws dtwc::InvalidInput if N ≤ 0 or k ∉ [1, N].
 */
LagrangianResult lagrangian_root(const double *D, index_t N, index_t k,
                                 double initial_ub = -1.0);

/**
 * @brief EXACT p-median solve: LR-bounded branch-and-bound on y over the core —
 *        "core Benders with y-only branching".
 *
 * @details The Lagrangian dual already equals the LP/Benders master
 * bound (Geoffrion), obtained matrix-free — so there is no N²-column master to
 * re-solve per round. This routine solves the root dual once, applies
 * reduced-cost fixing to obtain the candidate `core` and the facilities
 * proven open in every optimum, then closes any residual integrality gap by
 * branch-and-bound that branches on the open/close (y) decision of a single
 * candidate at a time. Each node tightens the root multipliers by clamping
 * to open-medoid distances `d_{F1}(j)` and applying Erlenkotter's client-floor
 * lifts `max(0, m_j(A) - mu_j)`, yielding a strictly stronger valid lower bound
 * at every node so a branch is pruned as soon as its bound meets the incumbent
 * within a relative 1e-9 (and a rounding allowance). Because reduced-cost fixing never removes an optimal
 * medoid, the tree is exact.
 *
 * On well-separated data the root certifies immediately and the tree is a single
 * node. When a large integrality gap makes the tree grow, @p max_nodes caps it
 * and the routine returns the best incumbent with `certified_optimal = false`.
 *
 * @param D,N,k,initial_ub  As lagrangian_root.
 * @param max_nodes  Branch-and-bound node cap (MIPSettings::lr_max_nodes).
 * @return `certified_optimal = true` and `lower_bound == upper_bound == optimum`
 *         when the tree is fully explored within the node cap.
 */
LagrangianResult lagrangian_root_exact(const double *D, index_t N, index_t k,
                                       double initial_ub = -1.0,
                                       std::int64_t max_nodes = 2000000);

} // namespace dtwc::mip
