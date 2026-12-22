"""
@file test_utils.py
@brief Tests for utility functions and enums.
@author Volkan Kumtepeli
@date 28 Mar 2026
"""

import math

import numpy as np
import pytest

import dtwcpp


class TestZNormalize:
    """Tests for dtwcpp.z_normalize."""

    def test_mean_zero(self):
        """z-normalized data has mean approximately 0."""
        zn = dtwcpp.z_normalize([10, 20, 30, 40, 50])
        assert np.mean(zn) == pytest.approx(0.0, abs=1e-12)

    def test_stddev_one(self):
        """z-normalized data has population stddev approximately 1."""
        zn = dtwcpp.z_normalize([10, 20, 30, 40, 50])
        assert np.std(zn, ddof=0) == pytest.approx(1.0, abs=1e-12)

    def test_already_normalized(self):
        """z-normalizing already-normalized data is idempotent."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        zn1 = dtwcpp.z_normalize(x)
        zn2 = dtwcpp.z_normalize(zn1)
        np.testing.assert_allclose(zn1, zn2, atol=1e-12)

    def test_numpy_input(self):
        """z_normalize accepts numpy arrays."""
        x = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        zn = dtwcpp.z_normalize(x)
        assert np.mean(zn) == pytest.approx(0.0, abs=1e-12)


class TestDerivativeTransform:
    """Tests for dtwcpp.derivative_transform."""

    def test_known_values(self):
        """derivative_transform([1,3,5,2,4]) matches expected output."""
        dt = dtwcpp.derivative_transform([1, 3, 5, 2, 4])
        # From smoke test: [2.0, 2.0, 0.75, -1.75, 2.0]
        expected = [2.0, 2.0, 0.75, -1.75, 2.0]
        np.testing.assert_allclose(dt, expected, atol=1e-10)

    def test_constant_series(self):
        """Derivative of a constant series is all zeros."""
        dt = dtwcpp.derivative_transform([5.0, 5.0, 5.0, 5.0])
        np.testing.assert_allclose(dt, [0.0, 0.0, 0.0, 0.0], atol=1e-10)


class TestEnums:
    """Tests for enum types."""

    def test_dtw_variant_members(self):
        """DTWVariant has expected members."""
        assert hasattr(dtwcpp.DTWVariant, "Standard")
        assert hasattr(dtwcpp.DTWVariant, "DDTW")
        assert hasattr(dtwcpp.DTWVariant, "WDTW")
        assert hasattr(dtwcpp.DTWVariant, "ADTW")
        assert hasattr(dtwcpp.DTWVariant, "SoftDTW")

    def test_method_enum(self):
        """Method enum has Kmedoids."""
        assert hasattr(dtwcpp.Method, "Kmedoids")

    def test_exported_names_are_the_ones_a_setting_takes(self):
        """Device and MetricType have no public setter; MVMode sets DTWVariantParams.mv_mode.
        IOError stays an attribute, out of a star import that would shadow the builtin."""
        for name in ("Device", "device_to_string", "MetricType"):
            assert not hasattr(dtwcpp, name) and name not in dtwcpp.__all__
        assert "IOError" not in dtwcpp.__all__ and issubclass(dtwcpp.IOError, OSError)
        params = dtwcpp.DTWVariantParams()
        params.mv_mode = dtwcpp.MVMode.Independent
        assert "MVMode" in dtwcpp.__all__ and params.mv_mode == dtwcpp.MVMode.Independent

    def test_dtw_variant_params_defaults(self):
        """DTWVariantParams has sensible defaults."""
        params = dtwcpp.DTWVariantParams()
        assert params.variant == dtwcpp.DTWVariant.Standard

    def test_dtw_variant_params_set_fields(self):
        """DTWVariantParams fields can be set."""
        params = dtwcpp.DTWVariantParams()
        params.variant = dtwcpp.DTWVariant.ADTW
        params.adtw_penalty = 2.5
        assert params.variant == dtwcpp.DTWVariant.ADTW
        assert params.adtw_penalty == pytest.approx(2.5)


def test_the_numeric_functions_return_float64_arrays():
    series = [[0.0, 1.0, 2.0], [0.0, 1.0, 3.0], [9.0, 8.0, 7.0], [9.0, 8.0, 6.0]]
    prob = dtwcpp.Problem("arrays")
    prob.set_data(series)
    prob.set_n_clusters(2)
    dtwcpp.fast_pam(prob, 2)
    options = dtwcpp.BarycenterClusteringOptions()
    options.n_clusters = 2
    values = [dtwcpp.silhouette(prob), dtwcpp.z_normalize(series[0]), dtwcpp.derivative_transform(series[0]),
              dtwcpp.soft_dtw_gradient(series[0], series[1]), dtwcpp.dtw_barycenter(prob, [0, 1], 3),
              *dtwcpp.barycenter_kmeans(prob, options).barycenters]
    for value in values:
        assert isinstance(value, np.ndarray) and value.dtype == np.float64 and value.ndim == 1
