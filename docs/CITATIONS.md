# DTWC++ Citations

Canonical references for methods, algorithms, benchmarks, and software citations in DTWC++.

---

## DTW and Time Series

- Sakoe, H. & Chiba, S. (1978). “Dynamic Programming Algorithm
  Optimization for Spoken Word Recognition.” *IEEE Transactions on Acoustics,
  Speech, and Signal Processing*, 26(1), 43–49.
  https://doi.org/10.1109/TASSP.1978.1163055; full IEEE scan:
  https://jeffe.cs.illinois.edu/teaching/compgeom/2022/refs/Sakoe-Chiba-DTW.pdf
  — **[confirmed]** Verified equations (6)--(8): the separate monotonicity and
  continuity conditions imply the three-predecessor relation in equation (6),
  equation (7) fixes the endpoints, and equation (8) defines the adjustment
  window `|i(k)-j(k)| <= r`; the practical domain restates it as
  `j-r <= i <= j+r`. The paper's symmetric practical recurrence uses
  step-dependent weights and normalization, so it is not cited as a verbatim
  source for DTWC++'s unweighted `local + min3` recurrence.
- Marteau, P.-F. (2009). Time warp edit distance with stiffness adjustment for time series matching. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 31(2), 306–318. https://doi.org/10.1109/TPAMI.2008.76 — `dtwc::core::twe_distance` matches aeon 1.5.0 (front zero-pad both series; d = |a−b| for univariate; defaults ν=0.001, λ=1.0, window=None).
- Jain, B. J. (2019). Making the dynamic time warping distance warping-invariant. *Pattern Recognition*, 94, 35–52. https://doi.org/10.1016/j.patcog.2019.05.016 (arXiv:1903.01454).
- Yurtman, A., Soenen, J., Meert, W., & Blockeel, H. (2023). Estimating Dynamic Time Warping Distance Between Time Series with Missing Data. In *ECML PKDD 2023*, LNCS 14173, 221–237. Springer. https://doi.org/10.1007/978-3-031-43424-2_14

## Lower Bounds and Fast DTW

- Keogh, E. & Ratanamahatana, C. A. (2005). Exact Indexing of
  Dynamic Time Warping. *Knowledge and Information Systems*, 7(3), 358–386.
  https://doi.org/10.1007/s10115-004-0154-9; author-hosted full paper:
  https://www.cs.ucr.edu/~eamonn/KAIS_2004_warping.pdf —
  **[confirmed]** Equations (6)–(7) define the upper/lower envelope, and
  Proposition 1 proves `LB_Keogh(Q,C) <= DTW(Q,C)` for sequences of the same
  length under a global window `j-r <= i <= j+r`. The paper uses squared
  point contributions and takes a square root for both distances. It is not
  cited as a verbatim source for DTWC++'s L1, unequal-prefix, or
  symmetric-maximum forms; those are derived in D2.
- Kim, S.-W., Park, S., & Chu, W. W. (2001). An Index-Based Approach for
  Similarity Search Supporting Time Warping in Large Sequence Databases.
  *Proceedings of the 17th International Conference on Data Engineering*,
  607–614. https://doi.org/10.1109/ICDE.2001.914875 —
  **[confirmed]** The bibliographic metadata, DOI, and closed-access status
  were verified through DBLP; the closed full text was not accessed.
  Rakthanmanon et al. independently describe the original four-feature bound
  and their reduced endpoint-only `LB_KimFL`. DTWC++ implements a two-endpoint
  $O(1)$ L1 bound (`lb_kim_l1` in `dtwc/algorithms/tadpole.cpp`), not the full
  four-feature `LB_Kim` bound.
- Rakthanmanon, T., Campana, B., Mueen, A., Batista, G. E. A. P. A.,
  Westover, M. B., Zhu, Q., Zakaria, J., & Keogh, E. (2012). Searching and
  Mining Trillions of Time Series Subsequences under Dynamic Time Warping.
  *ACM SIGKDD*, 262–270. https://doi.org/10.1145/2339530.2339576;
  author-hosted full paper:
  https://www.cs.ucr.edu/~eamonn/SIGKDD_trillion.pdf —
  **[confirmed]** The UCR Suite uses squared contributions for normalized,
  equal-length subsequence search, reverses the query/candidate roles only
  after the first envelope bound fails to prune, and then uses the maximum of
  the two directional LB_Keogh values. This is not a source for DTWC++'s L1
  or unequal-length extensions.
- Lemire, D. (2006). Streaming Maximum-Minimum Filter Using No More Than
  Three Comparisons per Element. *Nordic Journal of Computing*, 13(4),
  328–339. https://arxiv.org/abs/cs/0610046 —
  **[confirmed]** From the full arXiv record and paper. Source for
  the monotone-deque running extrema algorithm used by envelope construction,
  not for LB_Keogh admissibility.
- Lemire, D. (2009). Faster retrieval with a two-pass dynamic-time-warping
  lower bound. *Pattern Recognition*, 42(9), 2169–2180.
  https://doi.org/10.1016/j.patcog.2008.11.030 (arXiv:0811.3301) — Source for
  the distinct two-pass LB_Improved result; do not conflate it with the 2006
  streaming maximum-minimum filter. Not implemented in DTWC++.

## DTW Variants

- Keogh, E. J. & Pazzani, M. J. (2001). Derivative Dynamic Time
  Warping. *Proceedings of the 2001 SIAM International Conference on Data
  Mining*, 1–11. https://doi.org/10.1137/1.9781611972719.1
- Jeong, Y.-S., Jeong, M. K., & Omitaomu, O. A. (2011). Weighted dynamic time warping for time series classification. *Pattern Recognition*, 44(9), 2231–2240. https://doi.org/10.1016/j.patcog.2010.09.022
- Herrmann, M., & Webb, G. I. (2023). Amercing: An intuitive and effective constraint for dynamic time warping. *Pattern Recognition*, 137, 109333. https://doi.org/10.1016/j.patcog.2023.109333 — ADTW (arXiv:2111.13314).
- Cuturi, M. & Blondel, M. (2017). Soft-DTW: a Differentiable Loss Function for Time-Series. In *Proceedings of the 34th International Conference on Machine Learning*, PMLR 70, 894–903. https://proceedings.mlr.press/v70/cuturi17a.html — Defines the differentiable soft-DTW value and gradient used for soft-DTW barycenters.
- Blondel, M., Mensch, A., & Vert, J.-P. (2021). Differentiable Divergences Between Time Series. *AISTATS 2021*, PMLR 130, 3853–3861. https://proceedings.mlr.press/v130/blondel21a.html — The Soft-DTW divergence that clustering under `softdtw` uses.
- Itakura, F. (1975). Minimum Prediction Residual Principle Applied to Speech Recognition. *IEEE TASSP*, 23(1), 67-72.

## Clustering and k-Medoids

- Kaufman, L. & Rousseeuw, P. J. (1987). Clustering by Means of Medoids. In *Statistical Data Analysis Based on the L1-Norm*, North-Holland, 405-416. — Original PAM paper.
- Kaufman, L. & Rousseeuw, P. J. (1990). *Finding Groups in Data: An Introduction to Cluster Analysis*. Wiley. — PAM (Ch. 2), CLARA (Ch. 3).
- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *J. Comput. Appl. Math.*, 20, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7
- Davies, D. L. & Bouldin, D. W. (1979). A Cluster Separation Measure. *IEEE TPAMI*, PAMI-1(2), 224–227. https://doi.org/10.1109/TPAMI.1979.4766909 — DB index; M_ij = 0 limit follows from monotonicity in M plus axiom 3 (`scores.cpp`).
- Caliński, T. & Harabasz, J. (1974). A dendrite method for cluster analysis. *Communications in Statistics*, 3(1), 1–27. https://doi.org/10.1080/03610927408827101 — CH index with realised k in both (k-1) and (N-k).
- Dunn, J. C. (1974). Well-Separated Clusters and Optimal Fuzzy Partitions. *J. Cybernetics*, 4(1), 95–104. https://doi.org/10.1080/01969727408546059 — Dunn index (min inter / max intra).
- Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193–218. https://doi.org/10.1007/BF01908075 — Adjusted Rand Index (`dtwc/scores.cpp`).
- Vinh, N. X., Epps, J., & Bailey, J. (2010). Information Theoretic Measures for Clusterings Comparison: Variants, Properties, Normalization and Correction for Chance. *Journal of Machine Learning Research*, 11, 2837–2854. http://jmlr.org/papers/v11/vinh10a.html — Normalized Mutual Information (`dtwc/scores.cpp`).
- Arthur, D., & Vassilvitskii, S. (2007). k-means++: The Advantages of Careful Seeding. In *Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA '07)*, 1027–1035 — $D^2$ seeding (`dtwc/algorithms/barycenter.cpp` `barycenter_kmeans`); `init::Kmeanspp` (`dtwc/initialisation.cpp`, `core::kmedoids_pp` in `distance_sampling_weights.hpp`) adapts k-means++ to linear distance weights $D$ (`k-median++`).
- Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129–137. https://doi.org/10.1109/TIT.1982.1056489 — Iterative assignment-and-update centroid/medoid refinement (`cluster_by_kmedoids_lloyd`, `barycenter_kmeans`).
- Park, H.-S., & Jun, C.-H. (2009). A simple and fast algorithm for K-medoids clustering. *Expert Systems with Applications*, 36(2), 3336–3341. https://doi.org/10.1016/j.eswa.2008.01.039 — Alternating/Lloyd-style k-medoids update step (`Problem.cpp`).
- Lance, G. N., & Williams, W. T. (1967). A general theory of classificatory sorting strategies: 1. Hierarchical systems. *The Computer Journal*, 9(4), 373–380. https://doi.org/10.1093/comjnl/9.4.373 — Agglomerative linkage update recurrences (`hierarchical.cpp`).
- Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *Journal of the American Statistical Association*, 58(301), 236–244. https://doi.org/10.1080/01621459.1963.10500845 — Ward minimum-variance linkage (`hierarchical.cpp`).
- Torgerson, W. S. (1952). Multidimensional scaling: I. Theory and method. *Psychometrika*, 17(4), 401–419. https://doi.org/10.1007/BF02288916 — Classical multidimensional scaling (`Result::plot` in Python/MATLAB).
- Gower, J. C. (1966). Some distance properties of latent root and vector methods used in multivariate analysis. *Biometrika*, 53(3–4), 325–338. https://doi.org/10.1093/biomet/53.3-4.325 — Principal coordinate analysis (`Result::plot` in Python/MATLAB).
- Day, W. H. E. & Edelsbrunner, H. (1984). Efficient algorithms for agglomerative hierarchical clustering methods. *Journal of Classification*, 1(1), 7–24. https://doi.org/10.1007/BF01890115 — The per-row nearest-neighbour cache of the hierarchical clustering (`hierarchical.cpp`).
- Schubert, E. & Rousseeuw, P. J. (2021). Fast and eager k-medoids clustering: O(k) runtime improvement of the PAM, CLARA, and CLARANS algorithms. *Information Systems*, 101, 101804. https://doi.org/10.1016/j.is.2021.101804; arXiv:2008.05171 (https://arxiv.org/abs/2008.05171). — Canonical FasterPAM/FasterCLARA paper; the 2019 SISAP paper (arXiv:1810.05691) is its conference precursor.
- Ng, R. T. & Han, J. (2002). CLARANS: A Method for Clustering Objects for Spatial Data Mining. *IEEE TKDE*, 14(5), 1003-1016.
- Charikar, M., Guha, S., Tardos, E., & Shmoys, D. B. (2002). A constant-factor approximation algorithm for the k-median problem. *Journal of Computer and System Sciences*, 65(1), 129-149.
- Li, S. & Svensson, O. (2013). Approximating k-median via pseudo-approximation. *STOC 2013*.
- Duran-Mateluna, C., Ales, Z., & Elloumi, S. (2023).
  An efficient Benders decomposition for the p-median problem. *European
  Journal of Operational Research*, 308(1), 84–96.
  https://doi.org/10.1016/j.ejor.2022.11.033

## MIP Formulation of Clustering (`dtwc/mip/`, `Method::MIP` / `Method::LRCore`)

- Balinski, M. L. (1965). “Integer Programming: Methods, Uses, Computations.” *Management Science*, 12(3), 253-313. https://doi.org/10.1287/mnsc.12.3.253 — **[confirmed]** Introduced the disaggregated linking inequalities now commonly written `x[i,j] <= y[i]` (or `A[i,j] <= A[i,i]` in DTWC++'s diagonal specialization). DTWC++ uses these inequalities together with assignment and cardinality rows; Balinski alone is not credited here with the first complete discrete p-median MILP.
- ReVelle, C. S. & Swain, R. W. (1970). “Central Facilities Location.” *Geographical Analysis*, 2(1), 30-42. https://doi.org/10.1111/j.1538-4632.1970.tb00142.x — **[confirmed]** Source of the classical complete discrete p-median assignment/cardinality/linking MILP specialized by DTWC++; later p-median histories credit this as the first integer-linear formulation.
- Vinod, H. D. (1969). “Integer Programming and the Theory of Grouping.” *Journal of the American Statistical Association*, 64(326), 506-519. https://doi.org/10.1080/01621459.1969.10500990 — **[confirmed]** Early statistics-side integer-programming treatment of partitional clustering. The author-page abstract confirms formulations for partitioning n elements into m mutually exclusive groups and the string-property result for the one-dimensional minimum-within-group-sum-of-squares case. Cite this for optimization-based clustering history, not for DTWC++'s exact diagonal p-median constraint matrix.
- Marín, A. & Pelegrín, M. (2020). “p-Median Problems.” In *Location Science*, 25-50. https://doi.org/10.1007/978-3-030-32177-2_2 — Historical attribution source used to distinguish the Hakimi p-median origins, Balinski linking inequalities, ReVelle-Swain complete MILP, and Vinod clustering application.
- Cornuéjols, G., Fisher, M. L., & Nemhauser, G. L. (1977). Location of Bank Accounts to Optimize Float: An Analytic Study of Exact and Approximate Algorithms. *Management Science*, 23(8), 789–810. https://doi.org/10.1287/mnsc.23.8.789 — The Lagrangian formulation LR-core's root bound relaxes ([LR-core](content/math/lr-core.md)).
- Erlenkotter, D. (1978). A Dual-Based Procedure for Uncapacitated Facility Location. *Operations Research*, 26(6), 992–1009. https://doi.org/10.1287/opre.26.6.992 — The second-nearest warm start of LR-core's root multipliers (`μ_j = d_(2)(j)`) and the client-floor tightening of its branch-and-bound (`lagrangian_root.cpp`).
- Geoffrion, A. M. (1974). Lagrangean relaxation for integer programming. In *Approaches to Integer Programming*, *Mathematical Programming Studies*, 2, 82–114. Springer. https://doi.org/10.1007/BFb0120690 — Cited with Cornuéjols et al. (1977) for Theorem 3.1 of [LR-core](content/math/lr-core.md) (Lagrangian dual bound equals LP relaxation bound) and in `lagrangian_root.hpp`.
- Beasley, J. E. (1993). Lagrangean heuristics for location problems. *European Journal of Operational Research*, 65(3), 383–399. https://doi.org/10.1016/0377-2217(93)90118-7 — Reduced-cost candidate variable fixing in LR-core (`lagrangian_root.cpp`, [LR-core](content/math/lr-core.md)).
- Hoffman, A. J., & Kruskal, J. B. (1956). Integral boundary points of convex polyhedra. In *Linear Inequalities and Related Systems*, *Annals of Mathematics Studies*, 38, 223–246. Princeton University Press — Total unimodularity integrality theorem ([LR-core](content/math/lr-core.md)).
- Ghouila-Houri, A. (1962). Caractérisation des matrices totalement unimodulaires. *Comptes Rendus de l'Académie des Sciences*, 254, 1192–1194 — Bicoloring characterization of total unimodularity ([LR-core](content/math/lr-core.md)).
- Polyak, B. T. (1969). Minimization of unsmooth functionals. *USSR Computational Mathematics and Mathematical Physics*, 9(3), 14–29. https://doi.org/10.1016/0041-5553(69)90061-5 — Polyak step-size rule for Lagrangian subgradient optimization (`lagrangian_root.cpp`, [LR-core](content/math/lr-core.md)).
- Camerini, P. M., Fratta, L., & Maffioli, F. (1975). On improving relaxation methods by modified gradient techniques. *Mathematical Programming Studies*, 3, 26–34. https://doi.org/10.1007/BFb0120697 — Deflected subgradient direction (`lagrangian_root.cpp`, [LR-core](content/math/lr-core.md)).
- Barahona, F., & Anbil, R. (2000). The volume algorithm: producing primal solutions with a subgradient method. *Mathematical Programming*, 87(3), 385–399. https://doi.org/10.1007/s101070050002 — Exponential-moving primal iterate averaging (`lagrangian_root.cpp`, [LR-core](content/math/lr-core.md), [Solvers guide](content/guides/solvers.md)).
- Huangfu, Q., & Hall, J. A. J. (2018). Parallelizing the dual revised simplex method. *Mathematical Programming Computation*, 10(1), 119–142. https://doi.org/10.1007/s12532-017-0130-5 — Primary solver citation for HiGHS (`dtwc/mip/mip_Highs.cpp`).
- Gurobi Optimization, LLC. *Gurobi Optimizer Reference Manual*. https://www.gurobi.com — Optional proprietary MIP solver backend (`dtwc/mip/mip_Gurobi.cpp`).
- Awasthi, P., Bandeira, A. S., Charikar, M., Krishnaswamy, R., Villar, S., & Ward, R. (2015). Relax, No Need to Round: Integrality of Clustering Formulations. *Proceedings of the 2015 Conference on Innovations in Theoretical Computer Science (ITCS '15)*, 191–200. https://doi.org/10.1145/2688073.2688116; arXiv:1408.4045 — Its abstract: the k-median LP relaxation recovers the clusters as its integral optimum for points drawn in unit balls whose centres are more than 2 + ε apart. [LR-core](content/math/lr-core.md) cites it for the root certifying on well-separated clusters.

## Cross-Language Binding Design

- Andersson, J. A. E., Gillis, J., Horn, G., Rawlings, J. B., & Diehl, M. (2019). CasADi: a software framework for nonlinear optimization and optimal control. *Mathematical Programming Computation*, 11(1), 1-36. — Design philosophy for cross-language API consistency (same class/method names across C++/Python/MATLAB).

## MATLAB MEX

- MathWorks. "`mexErrMsgIdAndTxt`." MATLAB Documentation.
  https://www.mathworks.com/help/matlab/apiref/mexerrmsgidandtxt.html — The
  official page states that MATLAB terminates the MEX file and returns control
  to the prompt; it does not claim that C++ stack unwinding is skipped.
- MathWorks. "Create C++ MEX Functions with C Matrix API."
  https://www.mathworks.com/help/matlab/matlab_external/creating-c-mex-files.html
  — Its destructor guidance states that an error which makes an object leave
  scope causes MATLAB to call the C++ destructor.
- MathWorks. "Interleaved Complex API" (R2018a+). https://www.mathworks.com/help/matlab/matlab_external/matlab-support-for-interleaved-complex.html

## CUDA Architecture & Precision

- NVIDIA. "CUDA C++ Programming Guide" (CUDA 13.0 archive).
  https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html
  — Compute capability, warp primitives, and shared-memory behavior.
- NVIDIA. "`cudaDeviceProp` Reference" (CUDA 13.0 archive).
  https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/structcudaDeviceProp.html
  — Runtime GPU property queries.

## GPU DTW and GPU Dynamic Programming

- Schmidt, B., & Hundt, C. (2020). *cuDTW++: Ultra-Fast Dynamic Time Warping on CUDA-Enabled GPUs*. In *Euro-Par 2020: Parallel Processing*, LNCS 12247, 597-612. Springer. https://doi.org/10.1007/978-3-030-57675-2_37 — Algorithmic concepts for warp-intrinsic / register-tiled DTW and memory-traffic reduction from this paper and the accompanying Apache-2.0 cuDTW repository (`https://github.com/asbschmidt/cuDTW`) informed the CUDA/Metal GPU backend design; DTWC++ kernels are independently implemented with no code copied from upstream cuDTW.
- Schmidt, B., Kallenborn, F., Chacon, A., et al. (2024). *CUDASW++4.0: ultra-fast GPU-based Smith-Waterman protein sequence database search*. *BMC Bioinformatics*, 25, 342. https://doi.org/10.1186/s12859-024-05965-6 - Informed length binning, batch partitioning, warp-shuffle communication, mixed-precision ideas, and Hopper follow-up concepts.
- Latta-Lin, D., & Padilla Munoz, S. I. (2024). *Optimizing sDTW for AMD GPUs*. arXiv:2403.06931. https://doi.org/10.48550/arXiv.2403.06931 - Informed tuning of values-per-thread/reference-width ownership and architecture-aware wavefront design.
- The versioned CUDA 13.0 programming guide is recorded once in the
  architecture section above; it also informed warp-shuffle, shared-memory
  carveout, and dynamic shared-memory opt-in work.
- NVIDIA. *Hopper Tuning Guide*. https://docs.nvidia.com/cuda/archive/12.1.0/hopper-tuning-guide/index.html - Informed DPX, TMA, distributed shared memory, and Hopper-specific performance ceilings.

## Literature survey

### k-medoids and scalable clustering

- Schubert, E. & Lenssen, L. (2022). Fast k-medoids Clustering in Rust and Python. *Journal of Open Source Software*, 7(75), 4183. https://joss.theoj.org/papers/10.21105/joss.04183 — Reference FasterPAM/LAB implementation; parallel rayon variant.
- Tiwari, M., Zhang, M. J., Mayclin, J., Thrun, S., Piech, C., & Shomorony, I. (2020). BanditPAM: Almost Linear Time k-Medoids Clustering via Multi-Armed Bandits. *NeurIPS 2020*. arXiv:2006.06856 — O(n log n) per iteration under distributional assumptions; wins only when distances are computed on demand.
- Tiwari, M., et al. (2023). BanditPAM++: Faster k-medoids Clustering. *NeurIPS 2023*. arXiv:2310.18844 — "O(k) faster than BanditPAM"; 10x on CIFAR10.
- de Mathelin, A., Cecchi, N. E., Deheeger, F., Mougeot, M., & Vayatis, N. (2025). OneBatchPAM: A Fast and Frugal K-Medoids Algorithm. *Proceedings of the AAAI Conference on Artificial Intelligence*, 39(15), 16172–16180. https://doi.org/10.1609/aaai.v39i15.33776; arXiv:2501.19285 (https://arxiv.org/abs/2501.19285) — Uses one batch of size m ≪ n, reducing dissimilarity work and memory to O(mn). Its m = O(log n) sufficient-size statement holds with the theorem's D/Δ, iteration-count, and failure-probability quantities fixed. While the paper presents literal +∞ sampled-diagonal replacement, debiasing, and Voronoi NNIW separately, DTWC++ uses finite-table-maximum normalization with unit normalized self-cost (`1`) paired with count/mean NNIW weights (matching Loog 2012) so candidate evaluations stay finite during swaps; the unit self-cost applies only to a strict sample (batch smaller than N), since a batch that is the whole data set has an exact diagonal and no sampling bias to correct. The authors' public reference repositories (`antoinedemathelin/obpam`, `antoinedemathelin/onebatch`) carry no permissive licence file and were inspected only as bibliographic references during literature comparison (no code included).
- Loog, M. (2012). Nearest neighbor-based importance weighting. *2012 IEEE International Workshop on Machine Learning for Signal Processing*, 1–6. https://doi.org/10.1109/MLSP.2012.6349714; author preprint: https://arxiv.org/abs/2102.02291 — NNeW weights each sampled point by the number of targets in its Voronoi cell. Dividing all counts by their mean preserves proportionality while setting mean weight to one.
- Lenssen, L. & Schubert, E. (2024). Medoid Silhouette clustering with automatic cluster number selection (FasterMSC, DynMSC). *Information Systems*, 120, 102290. https://doi.org/10.1016/j.is.2023.102290 (arXiv:2309.03751).
- Begum, N., Ulanova, L., Wang, J., & Keogh, E. (2015). Accelerating Dynamic Time Warping Clustering with a Novel Admissible Pruning Strategy. *Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 49–58. https://doi.org/10.1145/2783258.2783286; extended version: Begum, N., Ulanova, L., Dau, H. A., Wang, J., & Keogh, E. (2016), arXiv:1612.00637 — envelope UB/LB pruning of the pairwise matrix, results identical to brute force. Density kernel is the hard CUTOFF count ρ(i)=|{j: d(i,j)<dc}| (Table 1; the only kernel a bound-based binary test can prune); cases A–D (Table 5): UB<dc⇒neighbour, LB>dc⇒not, else exact. δ(highest-density)=max of the others' δ (Table 2, differs from Rodriguez–Laio's max_j d). Theorem 1: identical labels to brute-force DP_DTW. Used by `Method::TADPole`.
- Rodriguez, A. & Laio, A. (2014). Clustering by fast search and find of density peaks. *Science*, 344(6191), 1492–1496. https://doi.org/10.1126/science.1242072 — density-peaks core underlying TADPole: local density ρ, separation δ = min distance to a higher-density point, centers = high ρ·δ, single-pass assignment to the nearest higher-density neighbour.
- Paparrizos, J. & Gravano, L. (2015). k-Shape: Efficient and Accurate Clustering of Time Series. *SIGMOD 2015* (journal: *TODS* 2017). https://www.paparrizos.org/papers/PaparrizosSIGMOD15.pdf — FFT-based SBD distance, O(L log L).
- Holder, C., Middlehurst, M., & Bagnall, A. (2024). A Review and Evaluation of Elastic Distance Functions for Time Series Clustering. *Knowledge and Information Systems*, 66, 765–809. https://doi.org/10.1007/s10115-023-01952-0 (arXiv:2205.15181) — MSM best, TWE second; DTW+k-medoids not significantly better than Euclidean; k-medoids > k-means for all nine elastic distances.
- Holder, C., & Bagnall, A. (2026). Rock the KASBA: Blazingly Fast and Accurate Time Series Clustering. *Data Mining and Knowledge Discovery*, 40(2). https://doi.org/10.1007/s10618-026-01189-9 (arXiv:2411.17838).
- Van Craenendonck, T., Meert, W., Dumančić, S., & Blockeel, H. (2018). COBRAS-TS: A new approach to Semi-Supervised Clustering of Time Series. *Discovery Science 2018*. arXiv:1805.00779.

### Barycenters / DTW averaging

- Petitjean, F., Ketterlin, A., & Gançarski, P. (2011). A global averaging method for dynamic time warping, with applications to clustering (DBA). *Pattern Recognition*, 44(3), 678–693. https://doi.org/10.1016/j.patcog.2010.09.013
- Schultz, D. & Jain, B. J. (2018). Nonsmooth analysis and subgradient methods for averaging in dynamic time warping spaces. *Pattern Recognition*, 74, 340–358. https://doi.org/10.1016/j.patcog.2017.08.012; arXiv:1701.06393 (https://arxiv.org/abs/1701.06393) — Analyzes DBA as majorize-minimize and proposes stochastic subgradient (SSG) averaging. The squared-DTW component gradient is `2(Vz−Wx)`; Algorithm 3 absorbs the constant two into η but retains path-valence matrix V. DTWC++ applies that raw direction and caps the single scalar step at `1/(2 max V_ii)`, the selected fixed-path quadratic's inverse gradient-Lipschitz constant, to remain stable on unequal-length resampling without coordinate preconditioning.

### Lower bounds, pruning, fast exact DTW (additions)

- Wu, R. & Keogh, E. (2022). FastDTW is approximate and Generally Slower than the Algorithm it Approximates. *IEEE TKDE*, 34(8), 3779-3785 (also ICDE 2021). arXiv:2003.11246 — verbatim: "In any realistic data mining application, the approximate FastDTW is much slower than the exact DTW." Do not add FastDTW.
- Herrmann, M. & Webb, G. I. (2021). Early abandoning and pruning for elastic distances including dynamic time warping (EAPruned). *Data Mining and Knowledge Discovery* 35(6). arXiv:2102.05221 — covers DTW, CDTW, WDTW, ERP, MSM, TWE; reference C++ impl: https://github.com/MonashTS/tempo (GPL — NOT ported). DTW-specific precursor: Herrmann & Webb (2020), Early Abandoning PrunedDTW, arXiv:2010.05371. **Exact-mode use:** seed the prune with UB = the cost of ONE concrete warping path (the diagonal/L-path); every optimal-path cell has partial-cost ≤ DTW ≤ UB, so pruning cells above UB is provably exact. The headline ~2.88× is NN-search with a tightening cutoff; exact all-pairs (diagonal UB, no NN cutoff) prunes only near-diagonal pairs — data-cohesion-dependent, not a flat multiplier. Composes with a Sakoe-Chiba band but a tight band already excises the prunable region. DTWC++ has no EAPruned kernel.
- Silva, D. F. & Batista, G. E. A. P. A. (2016). Speeding Up All-Pairwise Dynamic Time Warping Matrix Calculation (PrunedDTW). *SIAM SDM 2016*.
- Tan, C. W., Petitjean, F., & Webb, G. I. (2019). Elastic bands across the path: A new framework and method to lower bound DTW (LB_Enhanced). *Proceedings of the 2019 SIAM International Conference on Data Mining*, 522–530. DOI `10.1137/1.9781611975673.59`; author preprint arXiv:1808.09617 (https://arxiv.org/pdf/1808.09617). **[confirmed from the SIAM record and complete preprint]** Theorem 3.1 supplies the elastic-cut crossing construction; Eq. 3.7 and Theorem 3.2 establish admissibility from disjoint selected sets. The paper explicitly calls `LB_Enhanced^1` uniformly tighter than LB_Keogh. DTWC++ has no LB_Enhanced bound.
- Webb, G. I. & Petitjean, F. (2021). Tight lower bounds for Dynamic Time Warping (LB_Petitjean, LB_Webb). *Pattern Recognition*, 115, 107895. DOI `10.1016/j.patcog.2021.107895`; accepted preprint arXiv:2102.07076 (https://arxiv.org/pdf/2102.07076). **[confirmed from the journal record and complete preprint]** Theorem 2 and Eqs. 26–43 give the four-point bridge/correction condition and case partition; Algorithm 2 defines full LB_Webb with `MinLRPaths`, while the later `LB_Webb_NoLR` formula applies the bridge and corrections over all indices. The paper proves LB_Webb always at least LB_Keogh. Its Wafer table reports NoLR tightness 0.96904 versus full Webb 0.96891, so omitting `MinLRPaths` does not have a universal loosening direction.
- Ratanamahatana, C. A. & Keogh, E. (2004). Everything you know about Dynamic Time Warping is Wrong. *KDD Workshop on Mining Temporal and Sequential Data* — narrow bands (~10%) typically match or beat full DTW.
- Tan, C. W., Herrmann, M., & Webb, G. I. (2021). Ultra fast warping window optimization for Dynamic Time Warping (UltraFastWWSearch). *IEEE ICDM 2021*.
- Mueen, A., Chavoshi, N., Abu-El-Rub, N., et al. (2016). AWarp: Fast Warping Distance for Sparse Time Series. *IEEE ICDM 2016* — exact on binary series, orders of magnitude faster on sparse data.
- Froese, V., et al. (2022). Fast Exact Dynamic Time Warping on Run-Length Encoded Time Series. *Algorithmica*.
- Chao, Z., Xiao, B., Li, Z., Qi, Z., Liu, X., & Wang, H. (2026). A New Lower Bounding Paradigm and Tighter Lower Bounds for Elastic Similarity Measures. arXiv:2603.14899 (https://arxiv.org/abs/2603.14899). — BGLB for elastic measures. Not implemented in DTWC++.
- Shen, D., & Chi, M. (2023). TC-DTW: Accelerating Multivariate Dynamic Time Warping Through Triangle Inequality and Point Clustering. *Information Sciences*, 621, 611–626. https://doi.org/10.1016/j.ins.2022.11.082 (arXiv:2101.07731).
- Tang, Y., et al. (2015). Cache-Oblivious Wavefront: Improving Parallelism of Recursive Dynamic Programming Algorithms without Losing Cache-Efficiency. *PPoPP 2015*.

### Distance variants (additions)

- Stefan, A., Athitsos, V., & Das, G. (2013). The Move-Split-Merge Metric for Time Series (MSM). *IEEE TKDE*, 25(6), 1425–1438. https://doi.org/10.1109/TKDE.2012.88 — `dtwc::core::msm_distance` matches aeon 1.5.0 (split/merge cost `C(new,a,b)=c` if a≤new≤b else c+min(|new−a|,|new−b|); default c=1.0, window=None).
- Zhao, J. & Itti, L. (2018). shapeDTW: Shape Dynamic Time Warping. *Pattern Recognition*, 74, 171-184. arXiv:1606.01601.
- Shapira Weber, R., & Freifeld, O. (2026). SoftDTW-CUDA-Torch: Memory-Efficient GPU-Accelerated Soft Dynamic Time Warping for PyTorch. arXiv:2602.17206 (https://arxiv.org/abs/2602.17206).

## Software, Benchmarks, and Utilities

- Kumtepeli, V., Perriment, R., & Howey, D. A. (2024). DTW-C++: Fast dynamic time warping and clustering of time series data. *Journal of Open Source Software*, 9(101), 6881. https://doi.org/10.21105/joss.06881
- Dau, H. A., Bagnall, A., Kamgar, K., Yeh, C.-C. M., Zhu, Y., Gharghabi, S., Ratanamahatana, C. A., & Keogh, E. (2019). The UCR time series archive. *IEEE/CAA Journal of Automatica Sinica*, 6(6), 1293–1305. https://doi.org/10.1109/JAS.2019.1911747 — Source of the 128-dataset UCR archive benchmark suite.
- Lemire, D. (2019). Fast Random Integer Generation in an Interval. *ACM Transactions on Modeling and Computer Simulation*, 29(1), Article 3. https://doi.org/10.1145/3230636 — Unbiased fast integer ranging used in `dtwc/core/portable_random.hpp`.

### Ecosystem

- Apache Arrow. The Arrow C Data Interface.
  https://arrow.apache.org/docs/format/CDataInterface.html — Stable C structs
  and release semantics for zero-copy interchange.
- Apache Arrow. The Arrow PyCapsule Interface.
  https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html
  — Standard `__arrow_c_array__` / `__arrow_c_stream__` export protocol.
- Apache Arrow. *Install Apache Arrow*. https://arrow.apache.org/install/ — official Ubuntu apt-repository bootstrap and the `libarrow-dev` / `libparquet-dev` package names that the Ubuntu CI job installs.
- Battery Intelligence Lab. DTWC++ repository (`main` / `v2.0`).
  https://github.com/Battery-Intelligence-Lab/dtw-cpp — Upstream repository and release tags (`examples/cpp/example_project/CMakeLists.txt` pins a specific release commit for standalone C++ consumer builds).
- scikit-learn. Developing scikit-learn estimators (incl. `__sklearn_tags__`, sklearn >= 1.6). https://scikit-learn.org/stable/developers/develop.html
- conda-forge. Contributing packages (staged-recipes). https://conda-forge.org/docs/maintainer/adding_pkgs/
- cibuildwheel. Supported platforms (incl. Pyodide/WASM target). https://cibuildwheel.pypa.io/en/stable/platforms/
- Microsoft STL. *VS 2022 Changelog*, VS 2022 17.10 mutex compatibility
  note. https://github.com/microsoft/STL/wiki/VS-2022-Changelog#vs-2022-1710
  — **[confirmed]** Microsoft warns that mixing
  binaries built by different supported toolsets requires a Redistributable at
  least as new as the newest toolset component, names null dereferences in
  mutex machinery as the failure mode, and documents
  `_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR` as an escape hatch. An independent
  investigation localizes the R2024b crash to this representation mismatch; the
  macro itself remains runtime-unconfirmed in DTWC++.

## First-Order LP / PDLP

- Applegate, D., Díaz, M., Hinder, O., Lu, H., Lubin, M., O'Donoghue, B., & Schudy, W. (2021). *Practical Large-Scale Linear Programming using Primal-Dual Hybrid Gradient*. NeurIPS 2021. arXiv:2106.04756 — the PDLP method (PDHG on the LP saddle point; core op is matrix-vector, hence GPU-friendly).
- Lu, H., et al. (2023). *cuPDLP-C: A Strengthened Implementation of cuPDLP for Linear Programming by C language*. arXiv:2312.14832 — the C/CUDA implementation HiGHS vendors as `solver="pdlp"`.
- HiGHS. ERGO-Code/HiGHS v1.16.0 release and versioned/tagged source:
  https://github.com/ERGO-Code/HiGHS/releases/tag/v1.16.0,
  https://github.com/ERGO-Code/HiGHS/tree/v1.16.0/highs/pdlp, and tagged
  CMake configuration
  https://github.com/ERGO-Code/HiGHS/blob/v1.16.0/CMakeLists.txt — The HiGHS
  release DTWC++ fetches as its MIP solver; DTWC++ does not use its PDLP solver,
  and the build keeps the upstream `CUPDLP_GPU` option (its GPU path) off.

## Multivariate DTW (independent DTW)

- Shokoohi-Yekta, M., Hu, B., Jin, H., Wang, J., & Keogh, E. (2017).
  *Generalizing DTW to the multi-dimensional case requires an adaptive approach*.
  *Data Mining and Knowledge Discovery*, 31(1), 1–31.
  https://doi.org/10.1007/s10618-016-0455-0 — DTW_I (independent,
  per-channel sum) versus DTW_D (dependent, shared path); neither dominates.
- TC-DTW is recorded once in the lower-bounds section above. Its
  bound-tightening route remains deferred and is orthogonal to the DTW_I
  distance deliverable.

## Arrow ingest

- The canonical Arrow C Data and PyCapsule specifications are recorded in the
  ecosystem section above; they define the ABI/protocol used by the zero-copy
  ingest route.
- Apache Arrow nanoarrow 0.8.0 (Apache-2.0), tagged release:
  https://github.com/apache/arrow-nanoarrow/releases/tag/apache-arrow-nanoarrow-0.8.0
  — Dependency-free C reader/builder vendored as the namespaced amalgamation
  `dtwc/extern/nanoarrow/nanoarrow.{h,c}`
  (`NANOARROW_NAMESPACE=DtwcNanoarrow`), with its IPC extension
  (`nanoarrow_ipc.{h,c}`) and the flatcc runtime (`flatcc.c`, `flatcc/`), the
  Arrow IPC reader of every build (`dtwc/io/arrow_ipc.cpp`): the release
  archive's own `ci/scripts/bundle.py --symbol-namespace DtwcNanoarrow
  --with-ipc --with-flatcc`.

## PMU counters for benchmarks

- libpfm4 (MIT), perfmon2 project: http://perfmon2.sourceforge.net/ — helper
  library that translates symbolic event names into `perf_event_open`
  configurations. Linux-only by construction: `perf_event_open(2)` is a Linux
  system call, so macOS (use `xctrace`/Instruments) and hosts that do not expose
  the PMU to guests cannot serve it.
- Google Benchmark v1.10.0, `BENCHMARK_ENABLE_LIBPFM`:
  https://github.com/google/benchmark/blob/v1.10.0/CMakeLists.txt#L43 — the option;
  `CMakeLists.txt:344` runs `find_package(PFM REQUIRED)`, so a missing libpfm4
  stops the configure rather than dropping the feature. `cmake/Modules/FindPFM.cmake`
  searches for `libpfm` and `perfmon/pfmlib.h`. `src/CMakeLists.txt` links
  `PFM::libpfm` and defines `HAVE_LIBPFM` only when `PFM_FOUND`.
- Google Benchmark v1.10.0, `src/perf_counters.cc:304-319` — the no-`HAVE_LIBPFM`
  stub: `kSupported = false`, `Initialize()` returns false, and `Create()` logs
  `"Performance counters not supported."` for a non-empty request, then returns
  `NoCounters()`. The benchmark still runs, still writes JSON, and still exits 0.
- Google Benchmark v1.10.0, `src/benchmark_runner.cc:328-330` — the only runtime
  guard, and it does not work: `BM_CHECK` (`src/check.h:84-98`) fires when its
  argument is **false** (only where `NDEBUG` is not defined), and the argument is
  `FLAGS_benchmark_perf_counters.empty() || (num_counters() == 0)`, which is false
  precisely when counters were requested *and* successfully created. The attached
  message, "Perf counters were requested but could not be set up.", describes the
  opposite case. It is additionally unreachable for benchmarks that leave
  `aggregation_report_mode()` at `ARM_Unspecified`.
