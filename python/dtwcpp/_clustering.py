"""
@file _clustering.py
@brief DTWClustering: the sklearn-compatible DTW k-medoids estimator.
@details
    fit() hands C++ one Problem, configured by a Config exactly as
    dtwcpp.cluster() is and clustered through a Problem, in RAM:
    Problem.cluster() runs the method, its n_init seeded restarts on one
    distance matrix. metric="precomputed" takes the
    sklearn convention: fit reads an N x N distance matrix, predict and
    transform an M x N one.
@author Volkan Kumtepeli
@date 28 Mar 2026
"""

import numpy as np
from dtwcpp import distance
from dtwcpp._api import _float64
from dtwcpp._dtwcpp_core import DEFAULT_RANDOM_SEED

try:  # scikit-learn is an optional dependency of the base wheel.
    from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin
    from sklearn.exceptions import NotFittedError
except ImportError:
    class BaseEstimator:
        """Minimal sklearn-compatible base when sklearn is not installed."""
        def get_params(self, deep=True):
            return {key: value for key, value in self.__dict__.items()
                    if not key.endswith("_") and not key.startswith("_")}

        def set_params(self, **params):
            for key, value in params.items():
                setattr(self, key, value)
            return self

    class ClusterMixin:
        pass

    class TransformerMixin:
        def fit_transform(self, X, y=None, **fit_params):
            return self.fit(X, y, **fit_params).transform(X)

    class NotFittedError(RuntimeError):
        pass


# The methods that cluster the distance matrix they are given; onebatch, clara
# and tadpole compute the distances they need from the series (C++ chooses
# auto's method by N, so auto is not among them).
_READS_THE_MATRIX = ("pam", "kmedoids", "mip", "lrcore", "hierarchical")


def _precomputed_matrix(X, *, square=False, n_train=None):
    from dtwcpp import InvalidInput

    if type(X).__module__.startswith("scipy.sparse"):
        raise TypeError("Sparse input is not supported; provide a dense array.")
    matrix = _float64(X)
    if matrix.ndim != 2:
        raise InvalidInput("precomputed distances must be a 2D array")
    if square and matrix.shape[0] != matrix.shape[1]:
        raise InvalidInput("fit with metric='precomputed' requires a square distance matrix")
    if n_train is not None and matrix.shape[1] != n_train:
        raise InvalidInput(
            f"precomputed query matrix must have {n_train} columns; got {matrix.shape[1]}")
    if not np.isfinite(matrix).all():
        raise InvalidInput("Input contains NaN or inf")
    if np.any(matrix < 0.0):
        raise InvalidInput("precomputed distances must be non-negative")
    if square:
        if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
            raise InvalidInput("precomputed training distance matrix must be symmetric")
        if not np.allclose(np.diag(matrix), 0.0, rtol=0.0, atol=1e-12):
            raise InvalidInput("precomputed training distance matrix must have a zero diagonal")
        matrix = 0.5 * (matrix + matrix.T)  # symmetric to the tolerance above; C++ asks for exactly
    return np.ascontiguousarray(matrix)


def _is_soft_dtw(variant):
    """Whether ``variant`` names Soft-DTW, as C++ reads the name (either spelling, any case)."""
    from dtwcpp import _dtwcpp_core
    config = _dtwcpp_core.Config()
    config.variant = variant
    return config.variant == "softdtw"


class DTWClustering(ClusterMixin, TransformerMixin, BaseEstimator):
    """K-medoids clustering with DTW distance, sklearn-compatible.

    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters.
    method : str, default="pam"
        Any ``dtwcpp.cluster`` method: ``"pam"`` (FastPAM, Schubert &
        Rousseeuw 2021), ``"onebatch"``, ``"clara"``, ``"kmedoids"``,
        ``"mip"``, ``"lrcore"``, ``"hierarchical"``, ``"tadpole"`` or
        ``"auto"``. With ``metric="precomputed"`` the methods that compute their
        own distances (onebatch, clara, tadpole) are refused.
    variant : str, default="standard"
        DTW variant: ``"standard"``, ``"ddtw"``, ``"wdtw"``, ``"adtw"``,
        ``"softdtw"``, ``"msm"`` or ``"twe"``.
    band : int, default=-1
        Sakoe-Chiba band width. ``-1`` for full (unconstrained) DTW.
    max_iter : int, default=100
        Iteration limit of the method, at least 1.
    n_init : int, default=1
        Seeded restarts (PAM, kmedoids): restart ``i`` uses the seed
        ``random_state + i`` and the lowest cost is kept, on one distance matrix.
    wdtw_g, adtw_penalty, sdtw_gamma, msm_c, twe_nu, twe_lambda : float
        The variant parameters (each read only by its variant).
    mv_mode : str, default="dependent"
        Multivariate combination mode when ``ndim > 1``: ``"dependent"``
        (DTW_D) or ``"independent"`` (DTW_I).
    missing_strategy : str, default="error"
        NaN handling: ``"error"``, ``"zero_cost"``, ``"arow"`` or
        ``"interpolate"``.
    metric : str, default="l1"
        Pointwise cost, ``"l1"``, ``"euclidean"`` or ``"squared_euclidean"``
        (Standard DTW and DDTW), or ``"precomputed"``: X is a distance matrix.
    batch_size : int, default=-1
        OneBatchPAM's batch size (-1: automatic).
    random_state : int, np.random.RandomState, np.random.Generator, or None, default=None
        The seed or NumPy RNG; ``None`` is :data:`dtwcpp.DEFAULT_RANDOM_SEED` (42),
        the default of every language.
    device : str or None, default=None
        ``"cpu"``, ``"gpu"``, ``"gpu:N"``, ``"cuda"``/``"cuda:N"``,
        ``"cpu+gpu"``/``"cpu+gpu:N"`` or ``"hpc"``; ``None`` is
        :func:`dtwcpp.device`. ``"hpc"`` runs the fit on a SLURM cluster and
        sets ``labels_`` only.
    fallback : bool, default=False
        A GPU request that cannot be honoured (no GPU backend or device, a
        variant, missing-data strategy, precision or number of features the
        kernels lack, a method with no GPU path) computes on the CPU, with one
        line on stderr saying why, instead of raising :class:`dtwcpp.DeviceError`.
        ``True`` with ``device="hpc"``, which runs remotely, raises
        :class:`dtwcpp.InvalidInput`.
    dtype : str, default="float64"
        Series storage precision (``"float64"`` or ``"float32"``).
    matrix_dtype : str, default="float64"
        Distance matrix storage precision (``"float64"`` or ``"float32"``).
    ram_limit : int or str, default=0
        Memory budget in bytes or size string such as ``"8G"`` (``0`` = automatic).

    Attributes
    ----------
    labels_, medoid_indices_ : int64 arrays
    cluster_centers_ : list of ndarray, the medoid series (None if precomputed)
    inertia_ : float, the total distance of the series to their medoids
    n_iter_ : int
    """

    def __init__(self, n_clusters=3, method="pam", variant="standard", band=-1,
                 max_iter=100, n_init=1, wdtw_g=0.05, adtw_penalty=1.0,
                 sdtw_gamma=1.0, msm_c=1.0, twe_nu=0.001, twe_lambda=1.0,
                 mv_mode="dependent", missing_strategy="error", metric="l1",
                 batch_size=-1, random_state=None, device=None, fallback=False,
                 dtype="float64", matrix_dtype="float64", ram_limit=0):
        self.n_clusters = n_clusters
        self.method = method
        self.variant = variant
        self.band = band
        self.max_iter = max_iter
        self.n_init = n_init
        self.wdtw_g = wdtw_g
        self.adtw_penalty = adtw_penalty
        self.sdtw_gamma = sdtw_gamma
        self.msm_c = msm_c
        self.twe_nu = twe_nu
        self.twe_lambda = twe_lambda
        self.mv_mode = mv_mode
        self.missing_strategy = missing_strategy
        self.metric = metric
        self.batch_size = batch_size
        self.random_state = random_state
        self.device = device
        self.fallback = fallback
        self.dtype = dtype
        self.matrix_dtype = matrix_dtype
        self.ram_limit = ram_limit

    def _precomputed(self):
        return self.metric == "precomputed"

    def _distance(self):
        """The distance settings, by the names distance.dtw and dtwc_cl take."""
        return {
            "variant": self.variant, "band": self.band, "metric": self.metric,
            "missing_strategy": self.missing_strategy, "wdtw_g": self.wdtw_g,
            "adtw_penalty": self.adtw_penalty, "sdtw_gamma": self.sdtw_gamma,
            "msm_c": self.msm_c, "twe_nu": self.twe_nu, "twe_lambda": self.twe_lambda,
        }

    def _config(self, device):
        """The C++ Config of this estimator; C++ reads and checks every value.
        ``device`` None leaves the CPU (an hpc fit computes remotely)."""
        from dtwcpp import _dtwcpp_core
        from dtwcpp._api import _set_key
        config = _dtwcpp_core.Config()
        if self.random_state is None:
            seed = DEFAULT_RANDOM_SEED
        elif isinstance(self.random_state, np.random.RandomState):
            seed = int(self.random_state.randint(0, 2**31 - 1))
        elif isinstance(self.random_state, np.random.Generator):
            seed = int(self.random_state.integers(0, 2**31 - 1))
        else:
            seed = self.random_state
        settings = {
            "n_clusters": self.n_clusters, "method": self.method, "max_iter": self.max_iter,
            "n_init": self.n_init, "batch_size": self.batch_size,
            "seed": seed,
            "mv_mode": self.mv_mode,
            "matrix_dtype": self.matrix_dtype,
            "ram_limit": self.ram_limit,
            **self._distance(),
        }
        if device is not None:
            settings["device"] = device
            settings["fallback"] = self.fallback
        if self._precomputed():
            del settings["metric"]  # the distances are given, not computed
        for key, value in settings.items():
            _set_key(config, key, value)
        return config

    def fit(self, X, y=None):
        """Fit DTW k-medoids; ``y`` is accepted and ignored."""
        import dtwcpp
        from dtwcpp import _dtwcpp_core, _resolve_device
        from dtwcpp._api import _to_data, _validate_config_values
        if not isinstance(self.fallback, (bool, np.bool_)):  # not a truth value for _resolve_device or the hpc branch
            raise TypeError(f"fallback must be a bool, got {type(self.fallback).__name__}")
        device = self.device if self.device is not None else dtwcpp.device()
        # Validate parameter values (dtype, config bounds, domain constraints) on CPU before device lookup.
        if not isinstance(self.dtype, str):
            raise TypeError(f"dtype must be a string such as 'float32', got {type(self.dtype).__name__}")
        _dtwcpp_core._dtype(self.dtype)
        config = self._config(None)
        _validate_config_values(config)

        backend, _ = _resolve_device(device, bool(self.fallback))
        if backend == "hpc" and self.fallback:  # the fit is remote: no local CPU to fall back to
            raise dtwcpp.InvalidInput(
                f"DTWClustering(device='{device}') computes on the cluster, so fallback (a GPU request that "
                "runs on this machine's CPU) has nothing to apply to; leave fallback at False.")
        if backend != "hpc":
            config.device = device
            config.fallback = bool(self.fallback)
        prob = _dtwcpp_core.Problem("dtw_clustering")
        _dtwcpp_core.apply(config, prob)
        if self._precomputed() and config.method not in _READS_THE_MATRIX:
            raise dtwcpp.InvalidInput(
                f"method='{self.method}' requires raw series: it computes the distances "
                "it needs, so with metric='precomputed' choose one that reads the given "
                f"matrix ({', '.join(_READS_THE_MATRIX)}).")
        if self._precomputed():
            matrix = _precomputed_matrix(X, square=True)
            # The series are never read: every pair is in the matrix.
            data = _to_data(np.zeros((matrix.shape[0], 1), dtype=np.float64), dtype=self.dtype)
        else:  # NaN and inf are C++'s to judge, by the missing-data strategy
            data = _to_data(X, dtype=self.dtype)

        if backend == "hpc":
            from dtwcpp import _hpc
            from dtwcpp._api import load
            if self._precomputed():
                raise dtwcpp.InvalidInput(
                    "DTWClustering(device='hpc') clusters raw series; a precomputed "
                    "matrix is clustered locally (device='cpu').")
            hpc_keys = ["method", "max_iter", "n_init", "batch_size", "seed", "mv_mode",
                        *self._distance()]
            if config.matrix_dtype != "float64":
                hpc_keys.append("matrix_dtype")
            if config.ram_limit != 0:
                hpc_keys.append("ram_limit")
            self.labels_ = _hpc.cluster_on_hpc(
                load(data), config, tuple(hpc_keys), device=device)
            # Labels only: predict and transform have no medoids to read.
            self.medoid_indices_ = None
            self.cluster_centers_ = None
            self.inertia_ = None
            self.n_iter_ = None
            return self

        prob.set_data(data)
        if self._precomputed():
            prob.set_distance_matrix(matrix)
        result = prob.cluster()

        self.labels_ = result.labels
        self.medoid_indices_ = result.medoid_indices
        self.inertia_ = float(result.total_cost)
        self.n_iter_ = int(result.iterations)
        n_samples = data.size
        self.n_samples_fit_ = n_samples
        if self._precomputed():
            self.cluster_centers_ = None
            self.n_features_in_ = self.n_samples_fit_
        else:
            self._ndim_ = int(data.ndim)
            if self._ndim_ > 1:
                self.cluster_centers_ = [
                    np.asarray(data.series(i), dtype=np.float64).reshape(-1, self._ndim_)
                    for i in self.medoid_indices_
                ]
            else:
                self.cluster_centers_ = [
                    np.asarray(data.series(i), dtype=np.float64)
                    for i in self.medoid_indices_
                ]
            lengths = {data.series_length(i) for i in range(n_samples)}
            self.n_features_in_ = lengths.pop() if len(lengths) == 1 else None
            self._fit_distance_ = {**self._distance(), "mv_mode": self.mv_mode}
        return self

    def transform(self, X):
        """Distances from each sample of X to each medoid (M x k): under Soft-DTW
        the divergence the fit clustered on, not cdist's raw value."""
        fitted = "medoid_indices_" if self._precomputed() else "cluster_centers_"
        if getattr(self, fitted, None) is None:
            raise NotFittedError(
                "DTWClustering is not fitted locally; call fit before using this method")
        if self._precomputed():
            matrix = _precomputed_matrix(X, n_train=self.n_samples_fit_)
            return matrix[:, self.medoid_indices_]
        # The distance the medoids were fitted under; medoids set by hand take
        # the current settings.
        from dtwcpp import _dtwcpp_core
        from dtwcpp._api import Dataset, _float64, _series, _to_data
        settings = dict(getattr(self, "_fit_distance_", None) or {**self._distance(), "mv_mode": self.mv_mode})
        ndim = int(getattr(self, "_ndim_", 1))
        if isinstance(X, Dataset):
            X = X.as_data()
        if ndim > 1:
            if isinstance(X, _dtwcpp_core.Data):
                query_data = _to_data(X, dtype="float64")
                if query_data.ndim != ndim:
                    raise ValueError(
                        f"X has {query_data.ndim} channels, but DTWClustering is "
                        f"expecting {ndim} channels as input.")
            elif isinstance(X, (list, tuple)) and len(X) > 0 and np.asarray(X[0]).ndim == 2:
                flat_queries = []
                for idx, item in enumerate(X):
                    arr = _float64(item)
                    if arr.ndim != 2:
                        raise ValueError(
                            f"Expected 2-D multivariate series (timesteps, {ndim}), "
                            f"got element {idx} with shape {arr.shape}.")
                    if arr.shape[1] != ndim:
                        raise ValueError(
                            f"X series {idx} has {arr.shape[1]} channels, but "
                            f"DTWClustering is expecting {ndim} channels as input.")
                    if arr.shape[0] == 0:
                        raise ValueError(f"series {idx} is empty; every series needs at least one value.")
                    flat_queries.append(np.ascontiguousarray(arr, dtype=np.float64).reshape(-1))
                query_data = _dtwcpp_core.Data.from_numpy_list(
                    flat_queries, [str(i) for i in range(len(flat_queries))], ndim, "float64"
                )
            else:
                query_data = _to_data(X, ndim=ndim, dtype="float64")

            n_features = getattr(self, "n_features_in_", None)
            if n_features is not None:
                for i in range(query_data.size):
                    if query_data.series_length(i) != n_features:
                        raise ValueError(
                            f"X has {query_data.series_length(i)} features, but DTWClustering is expecting "
                            f"{n_features} features as input.")

            center_rows = []
            for center in self.cluster_centers_:
                c_arr = np.asarray(center, dtype=np.float64)
                if c_arr.ndim == 2:
                    if c_arr.shape[1] != ndim:
                        raise ValueError(
                            f"cluster center has {c_arr.shape[1]} channels, expected {ndim}.")
                    c_arr = np.ascontiguousarray(c_arr, dtype=np.float64).reshape(-1)
                elif c_arr.ndim == 1:
                    c_arr = np.ascontiguousarray(c_arr, dtype=np.float64)
                else:
                    raise ValueError(f"Expected 1-D or 2-D cluster center, got {c_arr.ndim}-D.")
                center_rows.append(c_arr)
            center_data = _dtwcpp_core.Data.from_numpy_list(
                center_rows, [str(i) for i in range(len(center_rows))], ndim, "float64"
            )
            return distance.cdist(query_data, center_data, device="cpu", **settings)

        if isinstance(X, _dtwcpp_core.Data):
            queries = [np.asarray(X.series(i), dtype=np.float64) for i in range(X.size)]
        else:
            queries, _ = _series(X)
        n_features = getattr(self, "n_features_in_", None)
        bad = next((row.size for row in queries if row.size != n_features), None)
        if n_features is not None and bad is not None:
            raise ValueError(
                f"X has {bad} features, but DTWClustering is expecting "
                f"{n_features} features as input.")
        D = distance.cdist(queries, self.cluster_centers_, device="cpu", **settings)
        if _is_soft_dtw(settings["variant"]):
            # A Problem clusters Soft-DTW's divergence, sdtw(x, m) - (sdtw(x, x) + sdtw(m, m)) / 2,
            # never negative; cdist returns sdtw(x, m).
            dtw_settings = {k: v for k, v in settings.items() if k != "mv_mode"}
            def self_term(s):
                return distance.dtw(s, s, **dtw_settings)
            D -= (np.array([self_term(q) for q in queries])[:, None]
                  + np.array([self_term(m) for m in self.cluster_centers_])[None, :]) / 2
            D[D < 0] = 0.0  # rounding; a NaN stays NaN
        return D

    def predict(self, X):
        """The nearest medoid of each sample of X."""
        return np.argmin(self.transform(X), axis=1).astype(np.int64, copy=False)

    def fit_predict(self, X, y=None):
        return self.fit(X, y).labels_

    def score(self, X, y=None):
        """Negative total distance of X to its nearest medoids (larger is better).

        The fitted medoids score X; nothing is refitted.
        """
        return -float(np.min(self.transform(X), axis=1).sum())

    def __sklearn_tags__(self):
        """Native sklearn >= 1.6 tags, with a fallback for older versions."""
        try:
            tags = super().__sklearn_tags__()
        except AttributeError:  # sklearn < 1.6 or the dependency-free stub
            return {"requires_y": False, "pairwise": self._precomputed(),
                    "allow_nan": False, "non_deterministic": False}
        tags.input_tags.two_d_array = True
        tags.input_tags.allow_nan = False
        tags.input_tags.pairwise = self._precomputed()
        tags.requires_fit = True
        tags.non_deterministic = False
        return tags

    def _more_tags(self):  # sklearn < 1.6
        return {"pairwise": self._precomputed(), "requires_y": False}
