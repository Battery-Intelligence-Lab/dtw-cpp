"""
@file test_device.py
@brief Tests for friendly device names ('gpu'/'hpc') and the global device() setter.
@author Volkan Kumtepeli
@date 30 Jun 2026
"""

import numpy as np
import pytest

import dtwcpp


_GPU_ALIAS_CANDIDATES = tuple(
    f"{prefix}{suffix}"
    for prefix in ("gpu", "cuda", "GPU", "CUDA")
    for suffix in (
        "",
        ":0",
        ":07",
        ":2147483647",
        ":",
        ":-1",
        ":+1",
        ": 1",
        ":1 ",
        ":1.0",
        ":1_0",
        ":2147483648",
        ":999999999999999999999999999999999999",
        ":\N{ARABIC-INDIC DIGIT ONE}",
    )
) + (
    " gpu:3 ",                 # C++ trim characters around a valid alias
    "\tCUDA:3\r\n",
    "\vgpu:3",                 # Python strip() characters C++ does not trim
    "gpu:3\v",
    "\fgpu",
    "gpu\N{NO-BREAK SPACE}",
)


@pytest.fixture(autouse=True)
def _reset_device():
    """Each test starts and ends with the default device restored to 'cpu'."""
    dtwcpp.device("cpu")
    yield
    dtwcpp.device("cpu")


def _series(n=5, length=20, seed=42):
    rng = np.random.default_rng(seed)
    return [list(rng.standard_normal(length)) for _ in range(n)]


def _cpp_gpu_alias_result(name):
    """Ask the live C++ dtwc::device whether *name* belongs to its GPU alias grammar.

    A CPU-only build raises the GPU-not-built DeviceError even for a syntactically
    valid alias, so that error is an accepted parse result.  Unknown-name errors
    are rejected parse results.  This keeps C++ as the acceptance oracle instead
    of copying its valid-alias list into the Python test.
    """
    core = dtwcpp._dtwcpp_core
    try:
        canonical = core.device(name)
    except dtwcpp.DeviceError as exc:
        message = str(exc)
        if message.startswith("[dtwc] unknown device '"):
            return False, message, None
        if message.startswith("[dtwc] device='gpu' requested"):
            return True, message, None
        raise AssertionError(f"Unexpected C++ device error for {name!r}: {message}") from exc
    else:
        assert canonical.startswith("gpu")
        return True, None, core.parse_device(name)[1]
    finally:
        core.device("cpu")


class TestGpuAlias:
    @pytest.mark.parametrize("name", _GPU_ALIAS_CANDIDATES)
    def test_python_gpu_alias_grammar_matches_live_cpp(self, name):
        """Python accepts/rejects the same GPU spellings as dtwc::device and
        names each accepted one ``gpu``: ``cuda`` is an alias of ``gpu``."""
        cpp_accepts, cpp_error, cpp_ordinal = _cpp_gpu_alias_result(name)

        if not cpp_accepts:
            with pytest.raises(dtwcpp.DeviceError) as py_error:
                dtwcpp._parse_device(name)
            assert str(py_error.value) == cpp_error
            return

        backend, ordinal = dtwcpp._parse_device(name)
        normalized = name.strip(" \t\r\n").lower()
        assert backend == "gpu"
        assert ordinal == (int(normalized.partition(":")[2]) if ":" in normalized else 0)
        if cpp_ordinal is not None:
            assert ordinal == cpp_ordinal

    def test_cuda_is_gpu_keeps_its_ordinal_and_never_falls_back_to_cpu(self, monkeypatch):
        """``cuda`` is an alias of ``gpu`` (this build's backend, CUDA else
        Metal); the ordinal survives, and with no GPU the request raises a loud
        DeviceError, never the CPU."""
        monkeypatch.setattr(dtwcpp, "gpu_available", lambda: True)
        assert dtwcpp._resolve_device("cuda:7") == ("gpu", 7)

        monkeypatch.setattr(dtwcpp, "gpu_available", lambda: False)
        with pytest.raises(dtwcpp.DeviceError, match="not silently fall back"):
            dtwcpp._resolve_device("cuda:7")

    @pytest.mark.parametrize("name", ["gpu", "GPU"])
    def test_gpu_computes_or_fails_loudly_without_device(self, name):
        """With a GPU, 'gpu'/'GPU' computes on it; without one, raises DeviceError."""
        if dtwcpp.gpu_available():
            assert dtwcpp.compute_distance_matrix(_series(), device=name).shape == (5, 5)
        else:
            with pytest.raises(dtwcpp.DeviceError, match="not silently fall back"):
                dtwcpp.compute_distance_matrix(_series(), device=name)


class TestGlobalDevice:
    def test_default_device_is_cpu(self):
        assert dtwcpp.device() == "cpu"

    def test_set_and_get_device(self):
        if not dtwcpp.gpu_available():
            with pytest.raises(dtwcpp.DeviceError):
                dtwcpp.device("gpu")
            assert dtwcpp.device() == "cpu"
        else:
            dtwcpp.device("gpu")
            assert dtwcpp.device() == "gpu"

    def test_invalid_device_rejected(self):
        with pytest.raises(dtwcpp.DeviceError, match="unknown device"):
            dtwcpp.device("tpu")
        assert dtwcpp.device() == "cpu"

    @pytest.mark.parametrize("name", ["gpu:", "gpu:abc", "gpu:-1", "cuda:", "cuda:abc", "cuda:-1"])
    def test_invalid_gpu_ordinal_rejected_cleanly(self, name):
        with pytest.raises(dtwcpp.DeviceError, match="unknown device"):
            dtwcpp.device(name)
        assert dtwcpp.device() == "cpu"

    def test_non_string_device_rejected_cleanly(self):
        with pytest.raises(dtwcpp.InvalidInput, match="device must be a string"):
            dtwcpp.device(1)

    def test_global_default_used_when_device_unset(self):
        """compute_distance_matrix with no device= uses the global default."""
        dtwcpp.device("cpu")
        assert dtwcpp.compute_distance_matrix(_series()).shape == (5, 5)


class TestCanonicalDeviceName:
    """device() returns the C++ canonical name (api.cpp canonical_device_name)."""

    def test_returns_the_cpp_canonical_name(self):
        from dtwcpp import _dtwcpp_core

        assert dtwcpp.device("cpu") == _dtwcpp_core.device("cpu") == "cpu"
        assert dtwcpp.device() == _dtwcpp_core.device() == "cpu"

    @pytest.mark.skipif(not dtwcpp.gpu_available(), reason="no GPU device available")
    @pytest.mark.parametrize(
        ("requested", "canonical"),
        [("cuda", "gpu"), ("cuda:0", "gpu"), ("gpu:0", "gpu"), ("GPU", "gpu")],
    )
    def test_gpu_aliases_canonicalise(self, requested, canonical):
        try:
            assert dtwcpp.device(requested) == canonical
        finally:
            dtwcpp.device("cpu")


class TestHpcDevice:
    def test_hpc_is_a_valid_global_device(self):
        dtwcpp.device("hpc")
        assert dtwcpp.device() == "hpc"

    def test_hpc_gpu_is_recorded_in_python_and_refused_by_cpp(self):
        """Python records hpc / hpc:gpu; the C++ grammar names Python instead."""
        try:
            assert dtwcpp.device("HPC:GPU") == "hpc:gpu"
            assert dtwcpp.device() == "hpc:gpu"
            assert dtwcpp._dtwcpp_core.device() == "cpu"  # C++ never saw it
            with pytest.raises(dtwcpp.DeviceError, match=r"dtwcpp\.device\(\"hpc\"\)"):
                dtwcpp._dtwcpp_core.device("hpc")
        finally:
            dtwcpp.device("cpu")
        assert dtwcpp.device() == "cpu"

    def test_compute_distance_matrix_rejects_hpc(self):
        """'hpc' is an execution location, not a local compute backend."""
        with pytest.raises(dtwcpp.DeviceError, match="hpc"):
            dtwcpp.compute_distance_matrix(_series(), device="hpc")


# ---------------------------------------------------------------------------
# Problem(device=...) and Problem.set_device(name)
# ---------------------------------------------------------------------------

# gpu_info() names this build's backend: "CUDA: ...", "Metal: ...", or none.
_GPU_BACKEND = dtwcpp.gpu_info().startswith(("CUDA:", "Metal:"))
_METAL_BUILD = dtwcpp.gpu_info().startswith("Metal:")
_GPU_LIVE = dtwcpp.gpu_available()
_METAL_LIVE = _METAL_BUILD and _GPU_LIVE


def _problem(device="cpu", series=None):
    series = _series(6, 40, seed=3) if series is None else series
    prob = dtwcpp.Problem("device_test", device=device)
    prob.set_data(series, [f"s{i}" for i in range(len(series))])
    return prob


def _float32_exact(matrix):
    return bool(np.all(matrix.astype(np.float32).astype(np.float64) == matrix))


class TestProblemDevice:
    def test_a_problem_computes_on_the_cpu_and_ignores_the_global_device(self):
        if _GPU_LIVE:
            dtwcpp.device("gpu")
        series = _series(6, 40, seed=3)
        prob = dtwcpp.Problem("named")
        prob.set_data(series, [f"s{i}" for i in range(len(series))])
        # A GPU computes in FP32 (Auto on a consumer GPU), so each of its distances
        # is a float32 value; the CPU's FP64 distances are not.
        assert not _float32_exact(prob.distance_matrix())

    @pytest.mark.parametrize("name", _GPU_ALIAS_CANDIDATES + ("cpu", " CPU ", "tpu", ""))
    def test_set_device_accepts_exactly_the_env_grammar(self, name):
        """Problem.set_device parses with the one C++ device grammar."""
        if name.strip(" \t\r\n").lower() == "cpu":
            cpp_accepts, cpp_error, cpp_ordinal = True, None, None
        else:
            cpp_accepts, cpp_error, cpp_ordinal = _cpp_gpu_alias_result(name)
        prob = dtwcpp.Problem()
        if not cpp_accepts or cpp_error is not None:
            with pytest.raises(dtwcpp.DeviceError) as caught:
                prob.set_device(name)
            assert str(caught.value) == cpp_error
            return
        if _METAL_BUILD and cpp_ordinal:  # Metal runs on GPU 0 only
            with pytest.raises(dtwcpp.DeviceError, match=f"GPU index = {cpp_ordinal} "):
                prob.set_device(name)
            return
        prob.set_device(name)

    def test_device_keyword_selects_this_builds_gpu_backend(self):
        if not _GPU_BACKEND:
            with pytest.raises(dtwcpp.DeviceError, match="no GPU backend compiled in"):
                dtwcpp.Problem("p", device="gpu")
            return
        if _METAL_BUILD:  # Metal runs on GPU 0 only
            with pytest.raises(dtwcpp.DeviceError, match="GPU index = 2 "):
                dtwcpp.Problem("p", device="gpu:2")
        else:
            dtwcpp.Problem("p", device="gpu:2")  # C++ test_problem_set_device pins the index

    def test_hpc_is_a_run_option_not_a_problem_device(self):
        with pytest.raises(dtwcpp.DeviceError, match="slurm_remote.sh"):
            dtwcpp.Problem(device="hpc")
        prob = dtwcpp.Problem()
        with pytest.raises(dtwcpp.DeviceError, match="slurm_remote.sh"):
            prob.set_device("hpc")

    @pytest.mark.skipif(not _METAL_LIVE, reason="needs a live Metal device")
    def test_gpu_problem_fills_through_metal(self):
        gpu = _problem("gpu").distance_matrix()
        cpu = _problem("cpu").distance_matrix()
        np.testing.assert_allclose(gpu, cpu, rtol=1e-4, atol=1e-3)
        # Metal computes in FP32, so each of its distances is a float32 value;
        # the CPU's FP64 distances are not. Proof the Metal route ran.
        assert _float32_exact(gpu)
        assert not _float32_exact(cpu)

    @pytest.mark.skipif(not _GPU_BACKEND, reason="needs a GPU backend compiled in")
    def test_wdtw_problem_on_gpu_raises_device_error(self):
        prob = _problem("gpu")
        prob.set_variant(dtwcpp.DTWVariant.WDTW)
        with pytest.raises(dtwcpp.DeviceError, match="variant = WDTW") as caught:
            prob.fill_distance_matrix()
        assert isinstance(caught.value, RuntimeError)
        assert not prob.is_distance_matrix_filled()

    def test_infeasible_band_raises_invalid_input(self):
        prob = _problem("cpu", series=[[0.0, 1.0, 2.0, 3.0], [0.0] * 10, [1.0] * 6])
        prob.band = 2
        with pytest.raises(dtwcpp.InvalidInput, match="smallest feasible band is 6"):
            prob.fill_distance_matrix()


# ---------------------------------------------------------------------------
# fallback: a GPU request that cannot be honoured runs on the CPU, loudly
# ---------------------------------------------------------------------------

class TestFallback:
    """``fallback=True`` runs a GPU request the build, the machine or the kernels cannot honour on the CPU, with one
    line on stderr; without it that request is a DeviceError. WDTW has no GPU kernel, and a build with no GPU backend
    has no GPU at all: the request below is refused on every build."""

    _REQUEST = {"device": "gpu", "variant": "wdtw"}

    def test_cluster_runs_the_refused_request_on_the_cpu_and_says_so(self, capfd):
        series = _series(8, 20)
        with pytest.raises(dtwcpp.DeviceError):
            dtwcpp.cluster(series, 2, **self._REQUEST)
        capfd.readouterr()
        result = dtwcpp.cluster(series, 2, fallback=True, **self._REQUEST)
        assert result.device == "cpu"
        written = capfd.readouterr().err
        assert written.startswith("[dtwc] gpu requested: ") and written.endswith("; running on cpu (fallback)\n")
        assert written.count("\n") == 1
        cpu = dtwcpp.cluster(series, 2, device="cpu", variant="wdtw")
        assert (result.labels == cpu.labels).all() and (result.medoids == cpu.medoids).all()
        assert result.cost == cpu.cost
        assert "device cpu (gpu requested; fallback: " in " ".join(result.report.split())

    def test_cdist_the_estimator_and_a_problem_take_the_same_word(self):
        series = _series(6, 20)
        with pytest.raises(dtwcpp.DeviceError):
            dtwcpp.cdist(series, **self._REQUEST)
        on_cpu = dtwcpp.cdist(series, device="cpu", variant="wdtw")
        assert np.array_equal(dtwcpp.cdist(series, fallback=True, **self._REQUEST), on_cpu)

        estimator = dtwcpp.DTWClustering(n_clusters=2, fallback=True, **self._REQUEST)
        reference = dtwcpp.DTWClustering(n_clusters=2, device="cpu", variant="wdtw")
        assert (estimator.fit(series).labels_ == reference.fit(series).labels_).all()

        problem = dtwcpp.Problem("fallback", device="gpu", fallback=True)  # kept on every build: a fill decides
        assert problem.fallback
        problem.set_data(series)
        problem.set_variant(dtwcpp.DTWVariant.WDTW)
        np.testing.assert_array_equal(problem.distance_matrix(), on_cpu)
        problem.set_device("cpu")
        assert not problem.fallback

    def test_hpc_has_nothing_to_fall_back_from(self):
        with pytest.raises(dtwcpp.InvalidInput, match="fallback"):
            dtwcpp.cluster(_series(), 2, device="hpc", fallback=True)
        with pytest.raises(dtwcpp.InvalidInput, match="fallback"):
            dtwcpp.DTWClustering(n_clusters=2, device="hpc", fallback=True).fit(_series())

    def test_a_fallback_that_is_not_a_bool_is_a_type_error_on_every_device(self):
        # Not a truth value: 0 and "" would pass as False, 1 and "yes" as True, hpc included.
        for device in ("cpu", "gpu", "hpc"):
            for value in (0, 1, "", "yes", None):
                estimator = dtwcpp.DTWClustering(n_clusters=2, device=device, fallback=value)
                with pytest.raises(TypeError, match="fallback must be a bool"):
                    estimator.fit(_series())
