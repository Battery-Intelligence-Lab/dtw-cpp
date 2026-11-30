"""
@file _mip.py
@brief Method.MIP with highspy (a dependency of dtwcpp), for an extension that links no
       HiGHS (the wheel).
@details
    C++ builds the compact p-median model as arrays (dtwc::mip::build_p_median_model,
    the model dtwc_cl and MATLAB hand to their linked HiGHS); highspy reads them as
    NumPy views, and C++ decodes the solution into labels and medoids. dtwcpp.cluster()'s
    run (dtwc::run) calls solve(); Problem.cluster's override (__init__.py) calls cluster().
@author Volkan Kumtepeli
@date 06 Oct 2026
"""

def solve(prob):
    """The solver ``dtwcpp.cluster()``'s run hands its highspy case to (C++
    ``dtwc::ExternalSolver``, given where the extension links no HiGHS): Method.MIP on the
    HiGHS solver goes to :func:`cluster`, as Problem.cluster's override tests it; anything
    else is ``InvalidInput``. ``prob`` is the run's own Problem; the ClusteringResult the
    route returns, published on it, is the run's."""
    from dtwcpp import InvalidInput, Method, Solver
    if prob.method == Method.MIP and prob.solver == Solver.HiGHS:
        return cluster(prob)
    raise InvalidInput(f"dtwcpp._mip.solve: {prob.method} on {prob.solver} has no highspy route; "
                       "only mip on HiGHS does.")


def cluster(prob):
    """``Problem.cluster()`` for Method.MIP on the HiGHS solver: solve prob's model with highspy.

    The MIPSettings that apply are mapped as C++ maps them for linked HiGHS (``mip_gap``,
    ``time_limit_sec``, ``verbose_solver``, the FastPAM ``warm_start`` as the MIP start),
    and HiGHS runs serially (one thread, ``parallel`` off), as in C++: the medoids found do not
    depend on the machine, and its own threads slowed its solves. An installed highspy that cannot be
    imported is ``SolverError``, saying to reinstall dtwcpp, which requires highspy; a solve
    that does not reach optimality is ``SolverError``.
    """
    import numpy as np

    from dtwcpp import SolverError, _dtwcpp_core
    try:
        import highspy
    except ImportError as error:  # absent, or present and failing to import: the message says which
        raise SolverError(f"method 'mip' solves with highspy, which dtwcpp requires and which cannot be "
                          f"imported ({error}): reinstall dtwcpp. Method 'lrcore' is exact without it.") from None

    n = int(prob.size)
    k = int(prob.n_clusters())
    settings = prob.mip_settings
    _dtwcpp_core._validate_mip(prob)

    if n >= 1 and k == 1:
        return _dtwcpp_core.fast_pam(prob, 1, 0, prob.random_seed)
    if n >= 1 and k == n:
        res = _dtwcpp_core.ClusteringResult()
        res.medoid_indices = list(range(n))
        res.labels = list(range(n))
        res.converged = True
        prob.fill_distance_matrix()  # throws on an infeasible band before anything is published
        prob.set_result(res)
        res.total_cost = prob.find_total_cost()
        return res

    model = _dtwcpp_core._mip_model(prob)  # checks k, N and the settings; fills the matrix
    if settings.warm_start and model.start.size == model.col_cost.size and float(np.dot(model.col_cost, model.start)) == 0.0:
        return _dtwcpp_core._mip_set_solution(prob, model.start)

    highs = highspy.Highs()
    options = {"output_flag": settings.verbose_solver, "mip_rel_gap": settings.mip_gap,
               "mip_abs_gap": 0.0, "threads": 1, "parallel": "off"}
    if settings.time_limit_sec > 0:
        options["time_limit"] = float(settings.time_limit_sec)
    for name, value in options.items():  # a rejected option must not leave HiGHS's default
        if highs.setOptionValue(name, value) == highspy.HighsStatus.kError:
            raise SolverError(f"highspy rejected option '{name}' = {value!r}; continuing would "
                              "silently run a different solver configuration.")
    status = highs.passModel(
        model.num_col, model.num_row, model.a_value.size, int(highspy.MatrixFormat.kColwise),
        int(highspy.ObjSense.kMinimize), 0.0, model.col_cost, model.col_lower, model.col_upper,
        model.row_lower, model.row_upper, model.a_start, model.a_index, model.a_value,
        model.integrality)
    if status != highspy.HighsStatus.kOk:
        raise SolverError(f"highspy rejected the MIP model (passModel returned {status}).")
    if settings.warm_start:
        start = highspy.HighsSolution()
        start.col_value = model.start
        start.value_valid = True
        if highs.setSolution(start) == highspy.HighsStatus.kError:
            raise SolverError("highspy rejected the warm-start solution (setSolution returned an error).")
        del start
    del model  # HiGHS holds its own copy now: the model's N^2-sized arrays go before the solve

    # HiGHS keeps one scheduler per calling thread and refuses a run whose thread
    # count differs from it: the run starts from none and leaves none.
    highspy.Highs.resetGlobalScheduler(True)
    try:
        status = highs.run()
    finally:
        highspy.Highs.resetGlobalScheduler(True)
    if status == highspy.HighsStatus.kError:  # kWarning is a stop on a limit: the model status below says which
        raise SolverError(f"highspy failed to solve the MIP (run returned {status}).")
    model_status = highs.getModelStatus()
    if model_status != highspy.HighsModelStatus.kOptimal:
        raise SolverError("highspy MIP did not solve to optimality. Model status: "
                          + highs.modelStatusToString(model_status))
    return _dtwcpp_core._mip_set_solution(prob, np.asarray(highs.getSolution().col_value))
