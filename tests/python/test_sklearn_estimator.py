## @file test_sklearn_estimator.py
## @brief DTWClustering: the scikit-learn contract (raw series and metric="precomputed"), and the distance it fits and predicts with, against a Problem configured alike.
## @author Volkan Kumtepeli
## @date 10 Jul 2026
"""DTWClustering: the scikit-learn contract (raw series and metric="precomputed"),
and the distance it fits and predicts with, against a Problem configured alike."""

import os
import subprocess
import sys
import numpy as np
import pytest

import dtwcpp
from dtwcpp import DTWClustering
from dtwcpp._dtwcpp_core import MVMode


def separated_series():
    low = [np.array([0.0, 1.0, 2.0, 1.0]) + i * 0.01 for i in range(5)]
    high = [np.array([50.0, 51.0, 52.0, 51.0]) + i * 0.01 for i in range(5)]
    return np.asarray(low + high)


def test_score_reads_the_fitted_medoids_and_never_refits():
    X = separated_series()
    estimator = DTWClustering(n_clusters=2).fit(X)
    medoids = estimator.medoid_indices_.copy()
    other = X[:3] + 0.5
    assert estimator.score(other) == pytest.approx(
        -np.min(estimator.transform(other), axis=1).sum())
    np.testing.assert_array_equal(estimator.medoid_indices_, medoids)


def test_default_seed_matches_tier1_seed_contract():
    X = (np.array([0.0, 0.01, -0.02, 0.03])[None, :]
         + np.arange(8.0)[:, None])
    tier1 = dtwcpp.cluster(X, k=3, method="pam")
    estimator = DTWClustering(n_clusters=3).fit(X)

    assert dtwcpp.DEFAULT_RANDOM_SEED == 42
    np.testing.assert_array_equal(estimator.medoid_indices_, tier1.medoids)
    np.testing.assert_array_equal(estimator.labels_, tier1.labels)
    assert estimator.inertia_ == tier1.cost == 24.0


def test_precomputed_fit_and_rectangular_query_both_work():
    X = separated_series()
    D = dtwcpp.compute_distance_matrix(X.tolist())
    estimator = DTWClustering(n_clusters=2, metric="precomputed").fit(D)

    transformed = estimator.transform(D)
    assert transformed.shape == (10, 2)
    np.testing.assert_array_equal(estimator.predict(D), estimator.labels_)

    query = D[:3, :]  # M-by-N: distances from 3 queries to all fit samples
    assert estimator.transform(query).shape == (3, 2)
    np.testing.assert_array_equal(
        estimator.transform(query), query[:, estimator.medoid_indices_]
    )


def test_precomputed_accepts_a_matrix_symmetric_to_rounding():
    D = dtwcpp.compute_distance_matrix(separated_series().tolist())
    D[1, 0] = np.nextafter(D[0, 1], np.inf)
    estimator = DTWClustering(n_clusters=2, metric="precomputed").fit(D)
    assert estimator.labels_.shape == (10,)


def test_multivariate_float32_data_keeps_its_channels():
    rng = np.random.default_rng(3)
    series = rng.normal(size=(6, 5, 2))
    series[3:] += 6.0
    data = dtwcpp.Data.from_float32(series.reshape(6, -1).tolist(), [str(i) for i in range(6)], ndim=2)
    est = DTWClustering(n_clusters=2).fit(data)
    assert est.cluster_centers_[0].ndim == 2
    np.testing.assert_array_equal(est.predict(data), est.labels_)


def test_univariate_dataset_and_data_are_queries_as_they_are_fit_inputs():
    ds = dtwcpp.load(separated_series())
    est = DTWClustering(n_clusters=2).fit(ds)
    np.testing.assert_array_equal(est.predict(ds), est.labels_)
    np.testing.assert_array_equal(est.predict(ds.as_data()), est.labels_)
    with pytest.raises(ValueError, match="X has 7 features"):
        est.transform([np.ones(est.n_features_in_), np.ones(7)])


def test_sklearn_common_estimator_contract():
    pytest.importorskip("sklearn")
    from sklearn.utils.estimator_checks import check_estimator

    check_estimator(DTWClustering(n_clusters=2))


def test_precomputed_native_pairwise_tag():
    pytest.importorskip("sklearn", minversion="1.6")
    from sklearn.utils import get_tags

    precomputed = DTWClustering(n_clusters=2, metric="precomputed")
    raw = DTWClustering(n_clusters=2)

    assert precomputed.__sklearn_tags__().input_tags.pairwise is True
    assert get_tags(precomputed).input_tags.pairwise is True
    assert raw.__sklearn_tags__().input_tags.pairwise is False
    assert get_tags(raw).input_tags.pairwise is False


def test_grid_search_slices_precomputed_matrix_on_both_axes():
    pytest.importorskip("sklearn", minversion="1.6")
    from sklearn.model_selection import GridSearchCV, KFold

    positions = np.array([0.0, 0.2, 0.4, 10.0, 10.2, 10.4])
    distances = np.abs(positions[:, None] - positions[None, :])
    search = GridSearchCV(
        DTWClustering(metric="precomputed", random_state=7),
        {"n_clusters": [2]},
        cv=KFold(n_splits=3, shuffle=True, random_state=11),
        error_score="raise",
    )

    search.fit(distances)

    assert search.best_estimator_.n_samples_fit_ == distances.shape[0]
    assert np.isfinite(search.best_score_)


@pytest.mark.parametrize(
    "matrix,message",
    [
        (np.ones((2, 3)), "square"),
        (np.array([[0.0, 1.0], [2.0, 0.0]]), "symmetric"),
        (np.array([[1.0, 0.0], [0.0, 1.0]]), "zero diagonal"),
        (np.array([[0.0, -1.0], [-1.0, 0.0]]), "non-negative"),
    ],
)
def test_precomputed_validation(matrix, message):
    with pytest.raises(ValueError, match=message):
        DTWClustering(n_clusters=1, metric="precomputed").fit(matrix)


def test_precomputed_onebatch_is_rejected_loudly():
    with pytest.raises(ValueError, match="requires raw series"):
        DTWClustering(
            n_clusters=1, metric="precomputed", method="onebatch"
        ).fit(np.zeros((2, 2)))


SQUARED_FIXTURE = np.asarray(
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 2.0],
        [0.0, 0.0, 3.0],
        [0.0, 0.0, 4.0],
        [0.0, 2.0, 2.0],
    ]
)


def _configured_problem(estimator, series):
    """Build an independent production-Problem oracle for estimator semantics."""
    problem = dtwcpp.Problem("estimator_pair_oracle")
    problem.set_data(
        [np.asarray(sample, dtype=float).tolist() for sample in series],
        [str(i) for i in range(len(series))],
    )
    problem.set_band(estimator.band)
    problem.missing_strategy = {
        "error": dtwcpp.MissingStrategy.Error,
        "zero_cost": dtwcpp.MissingStrategy.ZeroCost,
        "arow": dtwcpp.MissingStrategy.AROW,
        "interpolate": dtwcpp.MissingStrategy.Interpolate,
    }[estimator.missing_strategy]
    params = dtwcpp.DTWVariantParams()
    params.variant = {
        "standard": dtwcpp.DTWVariant.Standard,
        "ddtw": dtwcpp.DTWVariant.DDTW,
        "wdtw": dtwcpp.DTWVariant.WDTW,
        "adtw": dtwcpp.DTWVariant.ADTW,
        "softdtw": dtwcpp.DTWVariant.SoftDTW,
        "msm": dtwcpp.DTWVariant.MSM,
        "twe": dtwcpp.DTWVariant.TWE,
    }[estimator.variant]
    params.wdtw_g = estimator.wdtw_g
    params.adtw_penalty = estimator.adtw_penalty
    params.sdtw_gamma = estimator.sdtw_gamma
    params.msm_c = estimator.msm_c
    params.twe_nu = estimator.twe_nu
    params.twe_lambda = estimator.twe_lambda
    params.mv_mode = (
        MVMode.Independent if estimator.mv_mode == "independent" else MVMode.Dependent
    )
    problem.set_variant_params(params)
    return problem


def _configured_problem_distance(estimator, x, y):
    """Return one distance from an independent production-Problem oracle."""
    problem = _configured_problem(estimator, [x, y])
    problem.fill_distance_matrix()
    return problem.dist_by_ind(0, 1)


def test_cpu_squared_metric_controls_training_objective():
    squared = dtwcpp.compute_distance_matrix(
        SQUARED_FIXTURE.tolist(), metric="squared_euclidean"
    )
    oracle_problem = dtwcpp.Problem("squared_oracle")
    oracle_problem.set_data(
        SQUARED_FIXTURE.tolist(), [str(i) for i in range(len(SQUARED_FIXTURE))]
    )
    oracle_problem.set_distance_matrix(squared)
    oracle = dtwcpp.fast_pam(
        oracle_problem, 2, max_iter=100, seed=dtwcpp.DEFAULT_RANDOM_SEED
    )
    assert oracle.medoid_indices.tolist() == [4, 1]
    assert oracle.total_cost == 5.0

    estimator = dtwcpp.DTWClustering(
        n_clusters=2, metric="squared_euclidean", device="cpu"
    ).fit(SQUARED_FIXTURE)

    np.testing.assert_array_equal(estimator.medoid_indices_, oracle.medoid_indices)
    np.testing.assert_array_equal(estimator.labels_, oracle.labels)
    assert estimator.inertia_ == oracle.total_cost
    np.testing.assert_array_equal(estimator.predict(SQUARED_FIXTURE), oracle.labels)


@pytest.mark.parametrize(
    ("variant", "params", "x", "center_1", "center_2"),
    [
        (
            "msm",
            {"msm_c": 0.7},
            [0.0, 0.0, 0.0],
            [0.0, 3.0, 3.0],
            [1.0, 1.0, 3.0],
        ),
        (
            "twe",
            {"twe_nu": 0.1, "twe_lambda": 0.8},
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 3.0],
            [0.0, 2.0, 0.0],
        ),
    ],
)
def test_predict_uses_msm_and_twe(variant, params, x, center_1, center_2):
    estimator = dtwcpp.DTWClustering(n_clusters=2, variant=variant, **params)
    estimator.cluster_centers_ = [
        np.asarray(center_1, dtype=float),
        np.asarray(center_2, dtype=float),
    ]
    oracle_distances = [
        _configured_problem_distance(estimator, x, center)
        for center in estimator.cluster_centers_
    ]
    standard_distances = [
        dtwcpp.distance.dtw(x, center)
        for center in estimator.cluster_centers_
    ]
    assert int(np.argmin(oracle_distances)) == 0
    assert int(np.argmin(standard_distances)) == 1

    assert estimator.predict([x]).tolist() == [0]


@pytest.mark.parametrize("missing_strategy", ["zero_cost", "arow", "interpolate"])
def test_predict_uses_configured_missing_strategy(missing_strategy):
    x = [0.0, 1.0, 2.0]
    centers = [[0.0, np.nan, 100.0], [1.0, 1.0, 1.0]]
    estimator = dtwcpp.DTWClustering(
        n_clusters=2, missing_strategy=missing_strategy
    )
    estimator.cluster_centers_ = [np.asarray(c, dtype=float) for c in centers]
    oracle_distances = [
        _configured_problem_distance(estimator, x, center)
        for center in estimator.cluster_centers_
    ]
    assert all(np.isfinite(oracle_distances))
    assert int(np.argmin(oracle_distances)) == 1

    assert estimator.predict([x]).tolist() == [1]


@pytest.mark.parametrize(
    ("kwargs", "series"),
    [
        (
            {},
            [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 1],
             [10, 10, 10, 10], [10, 10, 10, 11], [10, 10, 11, 11]],
        ),
        (
            {"variant": "ddtw"},
            [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 1],
             [10, 10, 10, 10], [10, 10, 10, 11], [10, 10, 11, 11]],
        ),
        (
            {"variant": "wdtw", "wdtw_g": 0.2},
            [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 1],
             [10, 10, 10, 10], [10, 10, 10, 11], [10, 10, 11, 11]],
        ),
        (
            {"variant": "adtw", "adtw_penalty": 0.7},
            [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 1],
             [10, 10, 10, 10], [10, 10, 10, 11], [10, 10, 11, 11]],
        ),
        (
            {"mv_mode": "independent"},
            [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 1],
             [10, 10, 10, 10], [10, 10, 10, 11], [10, 10, 11, 11]],
        ),
        (
            # The flat medoid's sdtw(m, m) is far below the rough one's: the raw value
            # would put the last series with the flat group, the divergence with the rough.
            {"variant": "softdtw"},
            [[0] * 6, [0.05] + [0] * 5, [0, 0.05] + [0] * 4,
             [0, 3] * 3, [0.05, 3] + [0, 3] * 2, [0, 2.95] + [0, 3] * 2, [0, 2] * 3],
        ),
        (
            {"variant": "msm", "msm_c": 0.7},
            [[0, 0, 0], [0, 3, 3], [1, 1, 3]],
        ),
        (
            {"variant": "twe", "twe_nu": 0.1, "twe_lambda": 0.8},
            [[0, 0, 0], [0, 0, 3], [0, 2, 0]],
        ),
        *[
            (
                {"missing_strategy": strategy},
                [
                    [0, np.nan, 0],
                    [0, 0, 0],
                    [0, 0.1, 0],
                    [10, np.nan, 10],
                    [10, 10, 10],
                    [10, 10.1, 10],
                ],
            )
            for strategy in ("zero_cost", "arow", "interpolate")
        ],
    ],
)
def test_training_predict_matches_configured_problem_nearest(kwargs, series):
    estimator = dtwcpp.DTWClustering(n_clusters=2, **kwargs).fit(series)
    oracle = _configured_problem(estimator, series)
    oracle.fill_distance_matrix()
    expected = []
    for sample_index in range(len(series)):
        distances = [
            oracle.dist_by_ind(sample_index, int(medoid_index))
            for medoid_index in estimator.medoid_indices_
        ]
        expected.append(int(np.argmin(distances)))

    np.testing.assert_array_equal(estimator.labels_, expected)
    np.testing.assert_array_equal(estimator.predict(series), expected)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"metric": "unknown"}, "metric"),
        ({"mv_mode": "sideways"}, "mv_mode"),
        ({"variant": "unknown"}, "variant"),
        ({"missing_strategy": "unknown"}, "missing_strategy"),
        ({"variant": "msm", "metric": "squared_euclidean"}, "metric"),
        ({"variant": "msm", "missing_strategy": "zero_cost"}, "missing strategy"),
    ],
)
def test_invalid_semantics_are_refused_by_cpp(kwargs, message):
    """C++ reads the settings (the name tables, core::validate) before the
    series reach the Problem."""
    with pytest.raises(ValueError, match=message):
        dtwcpp.DTWClustering(n_clusters=2, **kwargs).fit(SQUARED_FIXTURE)


@pytest.mark.parametrize(
    ("settings", "series"),
    [
        (
            {"variant": "ddtw", "metric": "squared_euclidean"},
            [[0, 1, 3, 6], [0, 1, 2, 4], [5, 5, 6, 6], [5, 6, 6, 7]],
        ),
        (
            {"missing_strategy": "zero_cost", "metric": "squared_euclidean"},
            [[0, np.nan, 1, 0], [0, 1, 1, 0], [9, 9, np.nan, 8], [9, 8, 8, 8]],
        ),
    ],
)
def test_fit_computes_every_metric_cpp_computes(settings, series):
    """DDTW and the missing-data strategies take a metric in C++, so the fitted
    cost is the sum of each series' distance.dtw to its medoid."""
    estimator = dtwcpp.DTWClustering(n_clusters=2, **settings).fit(series)
    medoids = [series[m] for m in estimator.medoid_indices_]
    cost = sum(
        dtwcpp.distance.dtw(s, medoids[label], **settings)
        for s, label in zip(series, estimator.labels_)
    )
    assert estimator.inertia_ == pytest.approx(cost, rel=1e-12)


@pytest.mark.parametrize("gamma", [0.25, 2.5])
def test_softdtw_gamma_controls_fit_and_transform_divergence(gamma):
    series = [[0.0, 0.2, 0.0, 0.1], [0.1, 0.0, 0.2, 0.0], [3.0, 3.3, 3.0, 3.1], [3.1, 3.0, 3.2, 3.0]]
    est = DTWClustering(n_clusters=2, variant="softdtw", sdtw_gamma=gamma).fit(series)
    oracle = _configured_problem(est, series)
    oracle.fill_distance_matrix()

    expected_transform = np.array([
        [oracle.dist_by_ind(i, int(m)) for m in est.medoid_indices_]
        for i in range(len(series))
    ])
    np.testing.assert_allclose(est.transform(series), expected_transform, atol=1e-12)
    assert est.inertia_ == pytest.approx(
        sum(oracle.dist_by_ind(i, int(est.medoid_indices_[est.labels_[i]])) for i in range(len(series))),
        rel=1e-12,
    )


@pytest.mark.parametrize("bad_gamma", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_sdtw_gamma_is_rejected(bad_gamma):
    with pytest.raises(dtwcpp.InvalidInput, match="Soft-DTW gamma"):
        DTWClustering(n_clusters=2, variant="softdtw", sdtw_gamma=bad_gamma).fit(SQUARED_FIXTURE)


def test_precomputed_raises_invalid_input_and_rng_precision_params():
    with pytest.raises(dtwcpp.InvalidInput, match="requires raw series"):
        DTWClustering(n_clusters=2, method="onebatch", metric="precomputed").fit(np.zeros((3, 3)))
    with pytest.raises(dtwcpp.InvalidInput, match="square distance matrix"):
        DTWClustering(n_clusters=2, metric="precomputed").fit(np.zeros((3, 2)))

    series = [[0.0, 0.1, 0.2], [0.1, 0.2, 0.3], [5.0, 5.1, 5.2], [5.1, 5.2, 5.3]]
    est = DTWClustering(
        n_clusters=2,
        random_state=np.random.RandomState(7),
        dtype="float32",
        matrix_dtype="float32",
    ).fit(series)
    assert len(est.labels_) == 4


@pytest.mark.parametrize("mv_mode", ["dependent", "independent"])
def test_multivariate_fit_transform_predict_and_score(mv_mode):
    # Two separated 2-channel clusters of shape (6, 5, 2)
    base_a = np.array([[0.0, 10.0], [0.1, 10.1], [0.2, 9.9], [0.0, 10.0], [0.1, 10.2]])
    base_b = np.array([[20.0, -5.0], [20.1, -5.1], [19.9, -4.9], [20.0, -5.0], [20.2, -5.1]])
    X = np.stack([base_a + i * 0.01 for i in range(3)] + [base_b + i * 0.01 for i in range(3)], axis=0)
    ds = dtwcpp.load(X, ndim=2)

    est = DTWClustering(n_clusters=2, mv_mode=mv_mode).fit(ds)
    assert est._ndim_ == 2
    assert est.n_features_in_ == 5
    assert [c.shape for c in est.cluster_centers_] == [(5, 2), (5, 2)]

    D = est.transform(X)
    expected = dtwcpp.distance.cdist(X, np.stack(est.cluster_centers_, axis=0), ndim=2, mv_mode=mv_mode)
    np.testing.assert_allclose(D, expected, atol=1e-12)
    np.testing.assert_array_equal(est.predict(X), est.labels_)
    assert est.score(X) == pytest.approx(-np.min(expected, axis=1).sum())

    # transform(est.cluster_centers_) (list of 2-D arrays) and Data / Dataset queries
    np.testing.assert_allclose(est.transform(est.cluster_centers_),
                               dtwcpp.distance.cdist(np.stack(est.cluster_centers_, axis=0),
                                                     np.stack(est.cluster_centers_, axis=0),
                                                     ndim=2, mv_mode=mv_mode),
                               atol=1e-12)
    np.testing.assert_allclose(est.transform(ds.as_data()), expected, atol=1e-12)
    np.testing.assert_allclose(est.transform(ds), expected, atol=1e-12)

    # Ragged multivariate fit (n_features_in_ is None) -> ragged transform matches Data(..., ndim=2) + cdist
    ragged_train = [
        base_a[:4], base_a, np.vstack([base_a, [[0.2, 10.1]]]),
        base_b[:4], base_b, np.vstack([base_b, [[20.1, -5.2]]]),
    ]
    ragged_q = [base_a[:4], base_b]
    est_ragged = DTWClustering(n_clusters=2, mv_mode=mv_mode).fit(
        dtwcpp.Data([r.reshape(-1) for r in ragged_train], [str(i) for i in range(len(ragged_train))], ndim=2)
    )
    assert est_ragged.n_features_in_ is None
    q_data = dtwcpp.Data([q.reshape(-1) for q in ragged_q], ["q0", "q1"], ndim=2)
    c_data = dtwcpp.Data([c.reshape(-1) for c in est_ragged.cluster_centers_], ["c0", "c1"], ndim=2)
    np.testing.assert_allclose(est_ragged.transform(ragged_q),
                               dtwcpp.distance.cdist(q_data, c_data, mv_mode=mv_mode),
                               atol=1e-12)

    # Channel mismatch raises ValueError
    with pytest.raises(ValueError, match="channels|ndim"):
        est.transform(np.zeros((2, 5, 3)))


def test_method_defaults_to_auto_and_a_precomputed_matrix_runs_pam():
    model = DTWClustering(n_clusters=2)
    assert model.method == "auto" and model.dtype is None and "ram_limit" not in model.get_params()
    D = dtwcpp.compute_distance_matrix(SQUARED_FIXTURE)
    auto = DTWClustering(n_clusters=2, metric="precomputed").fit(D)
    pam = DTWClustering(n_clusters=2, method="pam", metric="precomputed").fit(D)
    np.testing.assert_array_equal(auto.medoid_indices_, pam.medoid_indices_)
    assert auto.method == "auto"  # the parameter is not rewritten


def test_a_float32_dataset_is_fitted_in_its_own_precision():
    data = dtwcpp.load(np.array([[0.0, 1.0], [0.0, 2.0], [9.0, 9.0]]), dtype="float32")
    assert len(DTWClustering(n_clusters=2).fit(data).labels_) == 3
    with pytest.raises(dtwcpp.InvalidInput, match="dtype"):
        DTWClustering(n_clusters=2, dtype="float64").fit(data)


def test_a_univariate_fit_refuses_a_multivariate_query():
    model = DTWClustering(n_clusters=2).fit(np.arange(40.0).reshape(4, 10))
    query = dtwcpp.load(np.zeros((4, 5, 2)), ndim=2)  # 5 steps of 2 channels: 10 values flattened
    for q in (query, query.as_data()):
        with pytest.raises(ValueError, match="2 channels"):
            model.predict(q)


def test_the_not_fitted_error_without_sklearn_has_its_bases():
    code = ("import sys; sys.modules['sklearn'] = None\n"
            "from dtwcpp._clustering import NotFittedError\n"
            "assert issubclass(NotFittedError, ValueError) and issubclass(NotFittedError, AttributeError)\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
