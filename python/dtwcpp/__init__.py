"""
@file __init__.py
@brief DTWC++ — Fast Dynamic Time Warping and Clustering.
@author Volkan Kumtepeli
@date 28 Mar 2026
"""

from dtwcpp._dtwcpp_core import (
    # Enums
    Method,
    Solver,
    DTWVariant,
    MissingStrategy,
    GpuPrecision,
    Linkage,
    MVMode,
    # Structs
    DTWVariantParams,
    ClusteringResult,
    Data,
    MIPSettings,
    DendrogramStep,
    Dendrogram,
    HierarchicalOptions,
    BarycenterMethod,
    BarycenterOptions,
    BarycenterClusteringOptions,
    BarycenterClusteringResult,
    # Classes
    Problem,
    # Arrow C Data / stream ingest: no Python list conversion, no pyarrow
    data_from_arrow_c_array,
    # Error taxonomy
    DtwcError,
    InvalidInput,
    UndefinedScore,
    SolverError,
    DeviceError,
    IOError,
    DEFAULT_RANDOM_SEED,
    soft_dtw_gradient,
    # Algorithms
    fast_pam,
    fast_clara,
    one_batch_pam,
    dtw_barycenter,
    barycenter_kmeans,
    build_dendrogram,
    cut_dendrogram,
    # Scores
    score,
    silhouette,
    davies_bouldin,
    dunn,
    inertia,
    calinski_harabasz,
    adjusted_rand,
    normalized_mutual_info,
    # Utils
    derivative_transform,
    z_normalize,
    # Checkpointing
    save_checkpoint,
    load_checkpoint,
    CheckpointOptions,
    # The files dtwc_cl writes, for a clustered Problem
    write_result_files,
)

from dtwcpp._dtwcpp_core import device as _core_device
# The one device grammar, dtwc::detail::parse_device: a name becomes
# (canonical name, GPU ordinal), so "CUDA:3" -> ("gpu", 3).
from dtwcpp._dtwcpp_core import parse_device as _parse_device

from dtwcpp._dtwcpp_core import (
    gpu_available,
    gpu_info,
    OPENMP_AVAILABLE,
    openmp_max_threads,
    HIGHS_AVAILABLE,
    __version__,
)


def _resolve_device(device, fallback=False):
    """Resolve a requested device to ``(backend, ordinal)``, failing loudly.

    ``backend`` is ``"cpu"``, ``"gpu"``, ``"cpu+gpu"`` or ``"hpc"``. The name is
    parsed by the C++ grammar, where ``cuda`` is a spelling of ``gpu``; ``gpu``
    needs a GPU this build's backend finds, and ``cpu+gpu`` on a CUDA build
    likewise, raising ``DeviceError`` without one unless ``fallback`` leaves
    that to C++, which then runs the request on the CPU. On a build without
    CUDA, ``cpu+gpu`` is refused by C++ in the same words in every language.
    """
    if not isinstance(device, str):
        raise InvalidInput(f"device must be a string, got {type(device).__name__}")
    if device.strip().lower() in _HPC_NAMES:
        return ("hpc", 0)
    backend, device_id = _parse_device(device)
    if (backend == "gpu" or (backend == "cpu+gpu" and gpu_info().startswith("CUDA:"))) and not fallback and not gpu_available():
        raise DeviceError(
            f"[dtwc] device='{backend}' requested but no GPU is available ({gpu_info()}). "
            "This request will not silently fall back to CPU."
        )
    return (backend, device_id)


# ``hpc`` / ``hpc:gpu`` submit a whole run to a SLURM cluster, which only
# Python and slurm_remote.sh do (C++ refuses the name), so Python records the
# selection itself; the ``.env`` file and the SSH login are checked at submit
# time, so declaring the device never blocks on the network. Every local
# selection lives in C++ (``dtwc::device``), so there is no Python copy of it
# to drift from.
_HPC_NAMES = ("hpc", "hpc:gpu")
_HPC_SELECTED = ""


def _current_device():
    """Canonical name of the active default device."""
    return _HPC_SELECTED or _core_device()


def device(device=None):
    """Get or set the global default device, PyTorch-style.

    Call with no argument to read the current default; pass a name to set it.
    Accepts ``"cpu"``, ``"gpu"``, ``"gpu:N"``, ``"cuda"``, ``"cuda:N"``,
    ``"cpu+gpu"`` (FastCLARA's assignment pass and the distance matrix's fill
    split between the CPU and a CUDA GPU), ``"cpu+gpu:N"``, ``"hpc"`` or
    ``"hpc:gpu"``. A local selection is stored in C++ and the
    CANONICAL name that ``dtwc::device()`` reports is returned, so
    ``"cuda:0"`` comes back as ``"gpu"`` exactly as it does in C++ and MATLAB.
    An explicit ``device=`` argument always overrides this global default. The
    default has no ``fallback``: that is an option of one call (``cluster``,
    ``cdist``, ``DTWClustering``, ``Problem``), which runs a GPU request that
    cannot be honoured on the CPU.

    Examples
    --------
    >>> dtwcpp.device("cuda:0")  # subsequent ops require an available GPU
    'gpu'
    >>> dtwcpp.device()          # read the current default
    'gpu'
    """
    global _HPC_SELECTED
    if device is None:
        return _current_device()
    backend, _ = _resolve_device(device)   # the C++ grammar, then the GPU; no fallback
    if backend == "hpc":
        _HPC_SELECTED = device.strip().lower()   # credentials checked at submit time
        return _HPC_SELECTED
    canonical = _core_device(device)       # dtwc::device(): sets it, canonicalises
    _HPC_SELECTED = ""                     # update only after successful validation
    return canonical


def compute_distance_matrix(
    series,
    band=-1,
    metric="l1",
    *,
    device=None,
    matrix_dtype="float64",
    ndim=None,
    dtype=None,
    fallback=False,
):
    """Compute pairwise DTW distance matrix.

    Parameters
    ----------
    series : Dataset, Data, 2-D/3-D array, list of 1-D series, DataFrame, or Arrow array
        Any form listed here, including a :class:`Dataset` from :func:`load`; a file
        path is not taken (:func:`cdist` reads one).
    band : int, default=-1
        Sakoe-Chiba band width (-1 = full DTW).
    metric : str, default='l1'
        Distance metric: 'l1', 'euclidean' or 'squared_euclidean'.
    device : str or None, default=None
        Computation device: 'cpu', 'gpu', 'gpu:N', 'cuda', 'cuda:N', 'cpu+gpu' or
        'cpu+gpu:N' (the fill on both devices, CUDA only). ``None`` uses
        the global default set via :func:`device` (itself 'cpu' unless changed).
        ``'hpc'`` is rejected here — it offloads the whole job, not just the
        matrix; use the high-level clustering path instead.
    matrix_dtype : str, default='float64'
        The matrix's value type and the array's dtype: 'float64', or 'float32'
        (half the memory, each distance rounded to a float).
    ndim : int or None, default=None
        Number of channels per timestep for multivariate series (None: a
        Dataset/Data/Arrow IPC file's own ndim, else 1).
    dtype : str or None, default=None
        Series storage precision ('float64' or 'float32'; None: a Dataset/Data's
        own dtype, else 'float64').
    fallback : bool, default=False
        A GPU request that cannot be honoured computes on the CPU (printing one
        line on stderr) instead of raising :class:`DeviceError`.

    Returns
    -------
    numpy.ndarray of shape (N, N), of dtype ``matrix_dtype``

    Raises
    ------
    DeviceError
        For ``device='hpc'``, or a GPU request that cannot be honoured.
    InvalidInput
        For an unknown metric, a NaN or +-inf value, an empty series, a band below
        -1, or a band narrower than the length difference between the shortest and
        longest series (no warping path fits that pair); the same checks as
        ``Problem.fill_distance_matrix``, which computes the matrix on every device.
    """
    import numpy as _np
    from dtwcpp import _dtwcpp_core
    from dtwcpp._api import _set_key, _to_data

    if isinstance(band, (_np.bool_, bool)) or not isinstance(band, (int, _np.integer)):
        raise TypeError(f"band must be an integer, got {type(band).__name__}")
    if not isinstance(fallback, (bool, _np.bool_)):
        raise TypeError(f"fallback must be a bool, got {type(fallback).__name__}")

    # Validate distance/matrix parameters on CPU before checking device availability.
    _set_key(_dtwcpp_core.Config(), "band", band)  # a band no int holds is refused by name
    probe = Problem("compute_distance_matrix")
    probe.matrix_dtype = matrix_dtype
    probe.set_distance(band=int(band), metric=metric)
    data = _to_data(series, ndim=ndim, dtype=dtype)

    if device is None:
        device = _current_device()
    backend, _ = _resolve_device(device, bool(fallback))
    if backend == "hpc":
        raise DeviceError(
            "device='hpc' offloads the entire clustering job to a cluster and is "
            "not a local compute backend. Use DTWClustering(device='hpc').fit(X) "
            "or examples/python/09_device_clustering.py hpc."
        )
    # A Problem's fill on `device`: the CPU, or for 'gpu' this build's backend
    # (CUDA, else Metal) and the GPU index of `device`, never the CPU (unless fallback=True).
    prob = Problem("compute_distance_matrix", device=device, fallback=bool(fallback))
    prob.matrix_dtype = matrix_dtype
    prob.set_distance(band=int(band), metric=metric)
    prob.set_data(data)
    return prob.distance_matrix()


# Unified high-level interface:
#   PyTorch-style: device() -> load() -> cluster() -> result.plot()
from dtwcpp._api import (
    Dataset,
    load,
    cluster,
    Result,
)

# Pure-Python I/O utilities (CSV always available; HDF5/Parquet optional)
from dtwcpp.io import (
    save_dataset_csv,
    load_dataset_csv,
    save_dataset_hdf5,
    load_dataset_hdf5,
    save_dataset_parquet,
    load_dataset_parquet,
)

_set_data = Problem.set_data


def _problem_set_data(self, series, names=None, ndim=None, dtype=None):
    """Set the time series: a :class:`Data`, a 2-D array (one series per row), a
    3-D ``(n_series, n_steps, ndim)`` array when ``ndim > 1``, a list of 1-D
    arrays or lists (series of any lengths), a pandas DataFrame (one series per
    row, named by its index) or an Arrow array. ``names`` default to the series'
    ordinals; ``ndim > 1`` reads each row as interleaved multivariate steps;
    ``dtype`` (``"float64"`` or ``"float32"``) sets the storage precision; left at
    None, they are 1 and ``"float64"`` for raw series. A :class:`Data` carries its
    own names, ndim and dtype and takes none of the three; a :class:`Dataset`
    (from :func:`load`) keeps the ndim and dtype it was made with, and an ``ndim``
    or ``dtype`` that contradicts them raises InvalidInput."""
    if isinstance(series, Data):
        if names is not None or ndim is not None or dtype is not None:
            raise TypeError("Problem.set_data: a Data carries its own names, ndim and dtype; "
                            "pass names, ndim and dtype with raw series only.")
        return _set_data(self, series)
    from dtwcpp._api import _to_data
    return _set_data(self, _to_data(series, names=names, ndim=ndim, dtype=dtype))


Problem.set_data = _problem_set_data

_cluster = Problem.cluster


def _problem_cluster(self):
    """Cluster the series into n_clusters by Problem.method and return the
    ClusteringResult; the labels and medoids are published on the Problem too.
    The defaults are Method.Kmedoids (Lloyd's k-medoids) and n_clusters = 1.
    dtwcpp.cluster() takes k and uses method 'auto' (PAM on a GPU and for up to
    5000 series, else CLARA): set method = Method.Auto for that. An extension that links no HiGHS
    (the wheel) solves Method.MIP on the HiGHS solver with highspy, a dependency of
    dtwcpp (dtwcpp.cluster()'s run reaches the same route through dtwcpp._mip.solve)."""
    if self.method == Method.MIP and self.solver == Solver.HiGHS and not HIGHS_AVAILABLE:
        from dtwcpp import _mip
        return _mip.cluster(self)
    return _cluster(self)


Problem.cluster = _problem_cluster

_soft_dtw_gradient = soft_dtw_gradient


def soft_dtw_gradient(x, y, gamma=1.0):
    from dtwcpp._api import _float64
    return _soft_dtw_gradient(_float64(x), _float64(y), gamma)


soft_dtw_gradient.__doc__ = _soft_dtw_gradient.__doc__

from . import distance
from .distance import cdist
from . import test


def __getattr__(name):
    if name == "DTWClustering":
        from dtwcpp._clustering import DTWClustering
        globals()["DTWClustering"] = DTWClustering
        return DTWClustering
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals().keys()) | set(__all__))


__all__ = [
    "Method", "Solver", "DTWVariant",
    "MissingStrategy", "GpuPrecision",
    "Linkage", "MVMode",
    "DTWVariantParams", "ClusteringResult", "Data",
    "MIPSettings", "DendrogramStep", "Dendrogram",
    "HierarchicalOptions",
    "BarycenterMethod", "BarycenterOptions", "BarycenterClusteringOptions",
    "BarycenterClusteringResult",
    "Problem", "data_from_arrow_c_array",
    "DtwcError", "InvalidInput", "UndefinedScore", "SolverError", "DeviceError",
    "DEFAULT_RANDOM_SEED",
    "soft_dtw_gradient",
    "fast_pam", "fast_clara", "one_batch_pam",
    "dtw_barycenter", "barycenter_kmeans",
    "build_dendrogram", "cut_dendrogram",
    "score", "silhouette", "davies_bouldin", "dunn", "inertia", "calinski_harabasz",
    "adjusted_rand", "normalized_mutual_info",
    "derivative_transform", "z_normalize",
    "compute_distance_matrix", "cdist",
    "device",
    "Dataset", "load", "cluster", "Result",
    "distance",
    "gpu_available", "gpu_info",
    "OPENMP_AVAILABLE", "openmp_max_threads", "HIGHS_AVAILABLE",
    "save_checkpoint", "load_checkpoint",
    "CheckpointOptions",
    "write_result_files",
    "DTWClustering",
    "save_dataset_csv", "load_dataset_csv",
    "save_dataset_hdf5", "load_dataset_hdf5",
    "save_dataset_parquet", "load_dataset_parquet",
    "test",
]
