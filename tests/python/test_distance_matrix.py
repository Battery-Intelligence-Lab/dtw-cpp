"""
@file test_distance_matrix.py
@brief Tests for the distance-matrix Python bindings.
@author Volkan Kumtepeli
@date 28 Mar 2026
"""

import math
import subprocess

import numpy as np
import pytest

import dtwcpp


class TestOwnedBufferHandover:
    """A10/G5: numpy arrays returned by the bindings own their buffer.

    The buffers used to be raw `new double[n*n]` handed to a capsule only
    afterwards, so anything throwing in between leaked the whole N^2 matrix,
    and the GPU paths built the array inside a `gil_scoped_acquire` nested in a
    live release. Both are now one `adopt_as_ndarray` call.
    """

    def test_matrix_outlives_every_other_reference(self):
        arr = dtwcpp.compute_distance_matrix(
            [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [9.0, 1.0, 5.0]]
        )
        import gc

        copy = arr.copy()
        gc.collect()
        assert arr.shape == (3, 3)
        np.testing.assert_array_equal(arr, copy)

    def test_empty_input_returns_empty_matrix(self):
        arr = dtwcpp.compute_distance_matrix([])
        assert arr.shape == (0, 0)

    def test_problem_distance_matrix_owns_its_data(self):
        prob = dtwcpp.Problem("owned")
        prob.set_data([[1.0, 2.0, 3.0], [2.0, 3.0, 5.0], [9.0, 1.0, 5.0]], ["a", "b", "c"])
        arr = prob.distance_matrix()
        expected = arr.copy()
        del prob
        import gc

        gc.collect()
        np.testing.assert_array_equal(arr, expected)
        assert arr[0, 1] == arr[1, 0] > 0.0


class TestMappedDistanceMatrix:
    """Problem.distance_matrix() reads a mapped matrix as it reads one in RAM.

    It raised "bad variant access" on a mapped Problem while the matrix was a
    std::variant of two classes.
    """

    SERIES = [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 2.0, 0.0, 2.0]]

    def _problem(self, name):
        prob = dtwcpp.Problem(name)
        prob.set_data(self.SERIES, [f"s{i}" for i in range(len(self.SERIES))])
        return prob

    def test_mapped_matrix_reads_as_the_heap_one(self, tmp_path):
        mapped = self._problem("mapped")
        try:
            mapped.use_mmap_distance_matrix(str(tmp_path / "mapped.dtwm"))
        except dtwcpp.IOError as error:
            if "DTWC_ENABLE_LLFIO" not in str(error):
                raise
            pytest.skip("this build has no memory-mapped support (DTWC_ENABLE_LLFIO=OFF)")
        in_ram = self._problem("in_ram")
        np.testing.assert_array_equal(mapped.distance_matrix(), in_ram.distance_matrix())
        assert (tmp_path / "mapped.dtwm").stat().st_size == 64 + 10 * 8

        # The file keeps the distances: a second Problem maps them without computing.
        reopened = self._problem("reopened")
        reopened.use_mmap_distance_matrix(str(tmp_path / "mapped.dtwm"))
        assert reopened.is_distance_matrix_filled()
        np.testing.assert_array_equal(reopened.distance_matrix(), in_ram.distance_matrix())

        with pytest.raises(dtwcpp.InvalidInput, match="memory-mapped"):
            reopened.set_distance_matrix(in_ram.distance_matrix())


class TestMatrixDtype:
    """matrix_dtype "float32" stores each distance rounded to a float, and the
    matrix comes back at that width (Volkan 2026-10-10: the stored width)."""

    SERIES = TestMappedDistanceMatrix.SERIES

    def _problem(self, name, matrix_dtype="float64"):
        prob = dtwcpp.Problem(name)
        prob.matrix_dtype = matrix_dtype
        prob.set_data(self.SERIES, [f"s{i}" for i in range(len(self.SERIES))])
        return prob

    def test_a_float32_matrix_exports_float32_each_distance_rounded_once(self):
        wide = self._problem("wide").distance_matrix()
        narrow_problem = self._problem("narrow", "f32")
        assert narrow_problem.matrix_dtype == "float32"
        narrow = narrow_problem.distance_matrix()
        assert wide.dtype == np.float64 and narrow.dtype == np.float32
        np.testing.assert_array_equal(narrow, wide.astype(np.float32))
        np.testing.assert_array_equal(
            dtwcpp.compute_distance_matrix(self.SERIES, matrix_dtype="float32"), narrow)

        # set_distance_matrix takes float32 and float64 arrays, stored at the matrix's width.
        for given in (narrow, wide):
            target = self._problem("target", "float32")
            target.set_distance_matrix(given)
            assert target.is_distance_matrix_filled()
            np.testing.assert_array_equal(target.distance_matrix(), narrow)

    def test_matrix_dtype_is_a_cluster_key(self):
        config = dtwcpp._dtwcpp_core.Config()
        config.matrix_dtype = "fp32"
        assert config.matrix_dtype == "float32"
        with pytest.raises(dtwcpp.InvalidInput, match="matrix_dtype"):
            config.matrix_dtype = "float16"

    def test_a_cache_of_the_other_width_is_refused_naming_the_fix(self, tmp_path):
        wide = self._problem("wide")
        try:
            wide.use_mmap_distance_matrix(str(tmp_path / "cache.dtwm"))
        except dtwcpp.IOError as error:
            if "DTWC_ENABLE_LLFIO" not in str(error):
                raise
            pytest.skip("this build has no memory-mapped support (DTWC_ENABLE_LLFIO=OFF)")
        wide.fill_distance_matrix()
        del wide
        narrow = self._problem("narrow", "float32")
        with pytest.raises(dtwcpp.InvalidInput, match="set matrix_dtype float64"):
            narrow.use_mmap_distance_matrix(str(tmp_path / "cache.dtwm"))


class TestProblemThreadSafety:
    """Threading policy (audit 2026-09-02, D1).

    A `Problem` is single-thread-only, exactly like the C++ class. Every
    binding releases the GIL around its native work so other Python threads
    keep running, and no binding takes a per-object lock: two threads calling
    methods on the SAME Problem race on its lazily-filled distance cache.
    The supported patterns are one Problem per thread, or
    `fill_distance_matrix()` first and read-only access afterwards.
    """

    @staticmethod
    def _series(n=12, length=24):
        return [
            [
                math.sin(0.3 * t + 0.17 * i) * (1.0 + 0.05 * i)
                for t in range(length)
            ]
            for i in range(n)
        ]

    def _problem(self, series):
        p = dtwcpp.Problem("gil_thread_safety")
        p.set_data(series, [f"s{i}" for i in range(len(series))])
        return p

    def test_prefilled_problem_reads_the_same_values_from_several_threads(self):
        """The supported concurrent pattern: fill first, then only read."""
        import threading

        series = self._series()
        n = len(series)
        pairs = [(i, j) for i in range(n) for j in range(n)]

        serial = self._problem(series)
        expected = [serial.dist_by_ind(i, j) for (i, j) in pairs]

        shared = self._problem(series)
        shared.fill_distance_matrix()  # no lazy mutation left to race on
        assert shared.is_distance_matrix_filled()

        n_threads = 8
        results = [None] * n_threads
        barrier = threading.Barrier(n_threads)

        def worker(slot):
            barrier.wait()  # maximise overlap
            results[slot] = [shared.dist_by_ind(i, j) for (i, j) in pairs]

        threads = [
            threading.Thread(target=worker, args=(k,)) for k in range(n_threads)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        for slot, got in enumerate(results):
            assert got is not None, f"thread {slot} did not finish"
            assert got == expected, f"thread {slot} disagreed with the serial run"

        assert all(math.isfinite(v) for v in expected)
        assert all(shared.dist_by_ind(i, i) == 0.0 for i in range(n))

    def test_dist_by_ind_releases_the_gil(self):
        """The policy is *consistent release*: no binding pins the GIL.

        A pure-Python ticker thread advances only while it holds the GIL, so
        a native call that kept the GIL would freeze it. `fill_distance_matrix`
        (known to release) calibrates the measurement, so the assertion does
        not depend on machine speed.

        Each measurement carries GIL hand-off noise, which only ever ADDS
        ticks, so the minimum over a few repeats is the discriminating
        statistic: a minimum well above zero means the ticker really ran
        inside the call.
        """
        import sys
        import threading
        import time

        # Long enough that one unbanded pair is tens of ms of native work.
        long_series = [
            [math.sin(0.01 * t) for t in range(3000)],
            [math.cos(0.011 * t) for t in range(3000)],
        ]

        ticks = 0
        stop = False

        def ticker():
            nonlocal ticks
            while not stop:
                ticks += 1

        def measure(call):
            problem = dtwcpp.Problem("gil_probe")
            problem.set_data(long_series, ["x", "y"])
            before = ticks
            call(problem)
            return ticks - before

        previous_interval = sys.getswitchinterval()
        sys.setswitchinterval(0.001)
        thread = threading.Thread(target=ticker, daemon=True)
        thread.start()
        try:
            time.sleep(0.05)  # let the ticker reach steady state
            lazy = min(measure(lambda p: p.dist_by_ind(0, 1)) for _ in range(5))
            control = min(
                measure(lambda p: p.fill_distance_matrix()) for _ in range(5)
            )
        finally:
            stop = True
            thread.join(timeout=5.0)
            sys.setswitchinterval(previous_interval)

        # Calibration: the known-releasing control really does let the ticker run.
        assert control > 1000, (
            "control fill_distance_matrix() did not let the ticker run "
            f"({control} ticks); the probe is not calibrated"
        )
        # dist_by_ind computes the same single pair and must release as well.
        assert lazy > control // 10, (
            f"dist_by_ind let the ticker advance only {lazy} ticks against "
            f"{control} for the releasing control -- it is holding the GIL"
        )


class TestCheckpointMetricFingerprint:
    """Audit 2026-09-02, item 3: the A5 metric fingerprint did not reach
    Python, so a SquaredL2 checkpoint was still accepted by a later L1 run."""

    SERIES = [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], [1.0, 1.0, 1.0, 1.0]]

    def _problem(self, filled=False, metric="l1"):
        # One name: the checkpoint is <directory>/<name>.dtwm.
        p = dtwcpp.Problem("ckpt")
        p.set_data(self.SERIES, ["a", "b", "c"])
        p.set_distance(metric=metric)
        if filled:
            p.fill_distance_matrix()
        return p

    def test_squared_l2_checkpoint_is_rejected_by_an_l1_load(self, tmp_path):
        directory = str(tmp_path / "ckpt_sq")
        dtwcpp.save_checkpoint(self._problem(filled=True, metric="squared_euclidean"), directory)

        # Default (L1) load must refuse the SquaredL2 fingerprint, loudly.
        target = self._problem()
        with pytest.raises(dtwcpp.InvalidInput, match="fingerprint mismatch"):
            dtwcpp.load_checkpoint(target, directory)
        assert not target.is_distance_matrix_filled()

        # The matching metric still loads, so the rejection is the fingerprint
        # and not a broken write.
        assert dtwcpp.load_checkpoint(self._problem(metric="squared_euclidean"), directory) is True

    def test_l1_checkpoint_round_trips_on_the_default_metric(self, tmp_path):
        directory = tmp_path / "ckpt_l1"  # a pathlib.Path names the directory as a str does
        source = self._problem(filled=True)
        dtwcpp.save_checkpoint(source, directory)

        target = self._problem()
        assert dtwcpp.load_checkpoint(target, directory) is True
        np.testing.assert_array_equal(target.distance_matrix(), source.distance_matrix())

    def test_squared_euclidean_checkpoint_round_trips(self, tmp_path, dtwc_cl):
        """The metric is the Problem's own, as in C++ save_checkpoint(prob, path) and dtwc_cl: a
        squared-Euclidean Problem's checkpoint was written L1-tagged from Python, which the C++ load refused."""
        source = self._problem(filled=True, metric="squared_euclidean")
        directory = str(tmp_path / "ckpt_sq_default")
        dtwcpp.save_checkpoint(source, directory)

        target = self._problem(metric="squared_euclidean")
        assert dtwcpp.load_checkpoint(target, directory) is True
        np.testing.assert_array_equal(target.distance_matrix(), source.distance_matrix())

        # The C++ writer's file loads into the same Problem the same way.
        csv = tmp_path / "ckpt.csv"
        np.savetxt(csv, self.SERIES, delimiter=",")
        cli_directory = str(tmp_path / "ckpt_cli")
        run = subprocess.run(
            [dtwc_cl, "-i", str(csv), "-k", "2", "-m", "pam", "--name", "ckpt", "-o", str(tmp_path / "ckpt_out"),
             "--metric", "squared_euclidean", "--checkpoint", cli_directory],
            capture_output=True, text=True)
        assert run.returncode == 0, run.stderr
        from_cli = self._problem(metric="squared_euclidean")
        assert dtwcpp.load_checkpoint(from_cli, cli_directory) is True
        np.testing.assert_array_equal(from_cli.distance_matrix(), source.distance_matrix())

    def test_an_absent_checkpoint_is_false(self, tmp_path):
        assert dtwcpp.load_checkpoint(self._problem(), str(tmp_path / "nothing")) is False


def test_compute_distance_matrix_reads_the_metric_from_the_cpp_table():
    """An unknown metric is refused, never run as L1."""
    with pytest.raises(dtwcpp.InvalidInput,
                       match=r"^unknown metric 'bogus'\. Valid: l1, euclidean, squared_euclidean\.$"):
        dtwcpp.compute_distance_matrix([[0.0, 3.0], [0.0, 1.0]], metric="bogus")


def test_a_band_narrower_than_the_length_difference_is_refused():
    """No warping path fits the pair: InvalidInput naming the smallest feasible band,
    not the 1.8e308 sentinel in the matrix."""
    series = [[0.0, 1.0, 2.0, 3.0], [0.0] * 10, [1.0] * 6]
    with pytest.raises(dtwcpp.InvalidInput, match="smallest feasible band is 6"):
        dtwcpp.compute_distance_matrix(series, band=2)
    assert dtwcpp.compute_distance_matrix(series, band=6).max() < 1e300


class TestNotComputed:
    """v1.0.0 wrote -1 for a pair it never computed; 2.0 marks one NaN. No distance
    is negative (Soft-DTW's is its divergence), so a negative entry is refused with
    the way to mark the pair, never clustered as a distance."""

    SERIES = [[0.0, 1.0, 3.0, 2.0], [1.0, 2.0, 0.0, 1.0], [4.0, 0.0, 2.0, 2.0]]

    def _problem(self):
        p = dtwcpp.Problem("not_computed")
        p.set_data(self.SERIES, ["a", "b", "c"])
        return p

    def _dtw(self, i, j):  # the oracle: the per-pair route, not the matrix fill
        return dtwcpp.distance.dtw(self.SERIES[i], self.SERIES[j])

    def test_set_distance_matrix_refuses_a_negative_entry_and_computes_a_nan_one(self):
        D = dtwcpp.compute_distance_matrix(self.SERIES)
        D[0, 1] = D[1, 0] = -1.0
        p = self._problem()
        p.fill_distance_matrix()
        before = p.distance_matrix()
        with pytest.raises(dtwcpp.InvalidInput, match=r"series 0 and 1 is -1.*Mark a pair still to compute with NaN\."):
            p.set_distance_matrix(D)
        assert p.is_distance_matrix_filled()  # the refusal left the Problem's own matrix as it was
        np.testing.assert_array_equal(p.distance_matrix(), before)

        D[D < 0] = np.nan
        p.set_distance_matrix(D)
        assert not p.is_distance_matrix_filled()
        assert p.dist_by_ind(0, 1) == self._dtw(0, 1)

    def test_read_distance_matrix_reads_a_v1_file_with_not_computed_negative(self, tmp_path):
        path = tmp_path / "v1.csv"
        path.write_bytes(b"0,-1,2.5\n-1,0,-1\n2.5,-1,0\n")
        p = self._problem()
        with pytest.raises(dtwcpp.InvalidInput, match='not_computed="negative"'):
            p.read_distance_matrix(path)

        p.read_distance_matrix(path, not_computed="negative")
        assert not p.is_distance_matrix_filled()
        assert p.dist_by_ind(0, 2) == 2.5  # the file's
        assert p.dist_by_ind(0, 1) == self._dtw(0, 1)
        assert p.dist_by_ind(1, 2) == self._dtw(1, 2)


def test_api_validation_and_representations():
    import inspect
    series = [[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0], [10.0, 11.0, 12.0, 13.0]]
    ds = dtwcpp.load(series, dtype="float32")
    D_ds = dtwcpp.compute_distance_matrix(ds)
    assert D_ds.shape == (3, 3)

    arr3d = np.arange(24, dtype=np.float64).reshape(3, 4, 2)
    D_3d = dtwcpp.compute_distance_matrix(arr3d, ndim=2, fallback=True)
    assert D_3d.shape == (3, 3)

    for bad in ({"a": 1}, "not_a_series", object()):
        with pytest.raises((dtwcpp.InvalidInput, TypeError), match="Unsupported input type"):
            dtwcpp.compute_distance_matrix(bad)

    with pytest.raises(dtwcpp.InvalidInput):
        dtwcpp.distance.cdist(series, band=-2, device="gpu")
    with pytest.raises(dtwcpp.InvalidInput):
        dtwcpp.cluster(series, k=2, band=-2, device="gpu")

    res = dtwcpp.cluster(series, k=2)
    for obj in (ds, res, ds.as_data(), dtwcpp.DTWVariantParams(),
                dtwcpp.BarycenterOptions(), dtwcpp.BarycenterClusteringOptions()):
        assert repr(obj)
        assert inspect.getdoc(obj)
