"""
@file test_example_helpers.py
@brief The helper modules beside the Python examples (examples/python/preprocess.py,
features.py and diagnose.py) on small inputs with known answers, and one run
through all three.
@author Volkan Kumtepeli
@date 09 Dec 2026
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import dtwcpp

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "python"


def _load(name):
    """A helper module by file: they sit beside the examples, not in the dtwcpp package."""
    spec = importlib.util.spec_from_file_location(f"example_{name}", _EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


preprocess = _load("preprocess")
features = _load("features")
diagnose = _load("diagnose")


# ---- preprocess ----

def test_strip_idle_drops_the_ends_below_the_threshold_by_absolute_value():
    kept = preprocess.strip_idle([0.0, 3.0, -50.0, 2.0, 100.0, -9.0, 0.0], threshold=10.0)
    np.testing.assert_array_equal(kept, [-50.0, 2.0, 100.0])  # the idle sample inside stays
    assert preprocess.strip_idle([0.0, 1.0, -2.0], threshold=10.0).size == 0


def test_decimate_zoh_keeps_the_first_sample_of_each_run():
    held = [1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 1.0]
    np.testing.assert_array_equal(preprocess.decimate_zoh(held), [1.0, 2.0, 1.0])
    np.testing.assert_array_equal(preprocess.decimate_zoh([7.0] * 5), [7.0])
    assert preprocess.decimate_zoh([]).size == 0


def test_derivative_is_the_first_difference():
    np.testing.assert_array_equal(preprocess.derivative([1.0, 3.0, 6.0]), [2.0, 3.0])
    assert preprocess.derivative([1.0]).size == 0


def test_sg_smooth_applies_the_quadratic_five_point_kernel():
    pytest.importorskip("scipy")
    impulse = np.zeros(9)
    impulse[4] = 35.0
    smoothed = preprocess.sg_smooth(impulse, window=5, poly=2)
    np.testing.assert_allclose(smoothed[2:7], [-3.0, 12.0, 17.0, 12.0, -3.0], atol=1e-9)
    short = [1.0, 2.0, 3.0]  # shorter than the window: returned as it is
    np.testing.assert_array_equal(preprocess.sg_smooth(short, window=5), short)


def test_power_signal_strips_decimates_differences_and_normalises():
    # Idle padding, then 10, 30 and 60, each held for three samples.
    raw = [0.0, 0.0] + [10.0] * 3 + [30.0] * 3 + [60.0] * 3 + [0.0]
    np.testing.assert_allclose(preprocess.power_signal(raw, idle_threshold=5.0), [-1.0, 1.0], atol=1e-12)
    levels = preprocess.power_signal(raw, idle_threshold=5.0, take_derivative=False, znorm=False)
    np.testing.assert_array_equal(levels, [10.0, 30.0, 60.0])
    unstripped = preprocess.power_signal(raw, idle_threshold=0.0, take_derivative=False, znorm=False)
    np.testing.assert_array_equal(unstripped, [0.0, 10.0, 30.0, 60.0, 0.0])
    assert preprocess.power_signal([0.0, 1.0, 2.0], idle_threshold=10.0).size == 0  # idle throughout


# ---- features ----

def test_summarise_computes_the_default_features():
    matrix, names = features.summarise([[0.0, 100.0, -100.0, 0.0], [5.0, 20.0]], standardise=False)
    assert names == ["mean", "std", "max", "min", "idle_fraction", "length", "abs_sum"]
    np.testing.assert_allclose(matrix[0], [0.0, np.sqrt(5000.0), 100.0, -100.0, 0.5, 4.0, 200.0])
    np.testing.assert_allclose(matrix[1], [12.5, 7.5, 20.0, 5.0, 0.5, 2.0, 25.0])


def test_summarise_standardises_columns_and_zeroes_constant_ones():
    matrix, names = features.summarise([[1.0, 2.0], [10.0, 20.0], [100.0, 200.0]])
    length = names.index("length")
    np.testing.assert_array_equal(matrix[:, length], 0.0)  # every series has two samples
    others = np.delete(matrix, length, axis=1)
    np.testing.assert_allclose(others.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(others.std(axis=0), 1.0, atol=1e-12)


def test_summarise_takes_custom_features_and_an_empty_list():
    series = [[1.0, 2.0, 3.0], [4.0, 5.0, 9.0]]
    matrix, names = features.summarise(series, features={"last": lambda s: s[-1]}, standardise=False)
    assert names == ["last"]
    np.testing.assert_array_equal(matrix, [[3.0], [9.0]])
    assert features.summarise([])[0].shape == (0, 7)


def test_summarise_refuses_a_series_with_a_nan():
    # Standardised, the NaN used to turn whole columns into zeros without a word.
    with pytest.raises(ValueError, match="series 0"):
        features.summarise([[10.0, np.nan, 30.0], [20.0, 30.0, 40.0], [100.0, 200.0, 300.0]])


# ---- diagnose ----

def test_cluster_sizes_and_medoid_idle_fractions():
    assert diagnose.cluster_sizes([0, 0, 1, 1, 1, 3]) == [2, 3, 0, 1]  # label 2 has no member
    assert diagnose.cluster_sizes([]) == []
    series = [[100.0, -200.0, 50.0], [0.0, 100.0, 0.0, 100.0], [0.0, 1.0, -2.0, 5.0]]
    assert diagnose.medoid_idle_fractions(series, [0, 1, 2], threshold=10.0) == [0.0, 0.5, 1.0]


def test_length_ratio_tells_a_length_proxy_from_mixed_lengths():
    ratio = diagnose.within_between_length_ratio
    assert ratio([100] * 5 + [200] * 5, [0] * 5 + [1] * 5) == pytest.approx(0.0, abs=1e-9)
    assert ratio([100, 200, 100, 200], [0, 0, 1, 1]) > 100  # all the variance is within clusters
    assert ratio([50, 50, 50, 50], [0, 0, 1, 1]) == 1.0  # one length: nothing to compare
    assert ratio([], []) == 1.0


def _flag_names(result):
    return [flag.split(":")[0] for flag in result["flags"]]


def test_diagnose_clusters_raises_each_flag_for_its_cause():
    active = [100.0] * 10
    halves = [0] * 4 + [1] * 4
    assert diagnose.diagnose_clusters([active] * 8, halves, [0, 4])["flags"] == []
    # One length for all: no length flag, however high the floor.
    assert diagnose.diagnose_clusters([active] * 8, halves, [0, 4], length_ratio_floor=2.0)["flags"] == []

    tiny = diagnose.diagnose_clusters([active] * 10, [0] * 9 + [1], [0, 9])
    assert _flag_names(tiny) == ["singleton"]

    idle = diagnose.diagnose_clusters([[0.0] * 10] + [active] * 7, halves, [0, 4])
    assert _flag_names(idle) == ["idle-medoid"]

    by_length = diagnose.diagnose_clusters([[100.0] * 5] * 4 + [[100.0] * 50] * 4, halves, [0, 4])
    assert _flag_names(by_length) == ["length-dominated"]

    lopsided = diagnose.diagnose_clusters([active] * 20, [0] * 19 + [1], None,
                                          singleton_size=0, degenerate_share=0.9)
    assert _flag_names(lopsided) == ["degenerate"]
    assert lopsided["medoid_idle"] == []  # no medoids given: that check is skipped

    assert diagnose.diagnose_clusters([], [], [])["flags"] == ["empty"]


# ---- the three together ----

def test_padded_held_signals_cluster_by_shape_and_raise_no_flag():
    """A rise-and-fall and a fall-and-rise profile, each at four magnitudes, hold lengths and idle
    paddings: after power_signal only the shape is left, so the two profiles are the two clusters."""
    rise_fall = np.array([100.0, 300.0, 500.0, 300.0, 100.0])
    fall_rise = np.array([500.0, 300.0, 100.0, 300.0, 500.0])
    variants = [(1.0, 2, 1, 2), (2.0, 3, 2, 1), (0.5, 4, 3, 3), (3.0, 2, 1, 1)]  # scale, hold, pads
    raw = [np.concatenate([np.zeros(before), np.repeat(scale * profile, hold), np.zeros(after)])
           for profile in (rise_fall, fall_rise) for scale, hold, before, after in variants]

    shapes = [preprocess.power_signal(signal) for signal in raw]
    for shape in shapes[:4]:
        np.testing.assert_allclose(shape, [1.0, 1.0, -1.0, -1.0], atol=1e-12)

    result = dtwcpp.cluster(shapes, 2)
    labels = [int(label) for label in result.labels]
    assert len(set(labels[:4])) == 1 and len(set(labels[4:])) == 1 and labels[0] != labels[4]

    checks = diagnose.diagnose_clusters(raw, labels, [int(medoid) for medoid in result.medoids])
    assert checks["flags"] == []
