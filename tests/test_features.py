"""Tests for src.features module."""

import numpy as np
import pytest

from src.features.statistical import compute_statistical_features
from src.features.gradient import compute_gradient_features
from src.features.spectral import compute_spectral_features


# Default feature lists matching config defaults
STAT_DEFAULT = ['mean', 'std', 'skewness', 'kurtosis', 'range']
GRAD_DEFAULT = ['grad_mean', 'grad_std', 'grad_max', 'laplacian_mean', 'laplacian_std', 'direction_entropy']
SPEC_DEFAULT = ['power_low', 'power_mid', 'power_high', 'spectral_slope']


class TestStatisticalFeatures:
    def test_statistical_features_shape(self, tiny_field):
        result = compute_statistical_features(tiny_field, features=STAT_DEFAULT)
        assert result.shape == (5,)
        assert result.dtype == np.float32

    def test_statistical_features_values(self):
        patch = np.full((32, 32), 7.0, dtype=np.float32)
        result = compute_statistical_features(patch, features=STAT_DEFAULT)
        assert np.isclose(result[0], 7.0, atol=1e-5), "mean should be 7.0"
        assert np.isclose(result[1], 0.0, atol=1e-5), "std should be 0.0"

    def test_statistical_features_subset(self, tiny_field):
        result = compute_statistical_features(tiny_field, features=['mean', 'std'])
        assert result.shape == (2,)


class TestGradientFeatures:
    def test_gradient_features_shape(self, tiny_field):
        result = compute_gradient_features(tiny_field, features=GRAD_DEFAULT)
        assert result.shape == (6,)
        assert result.dtype == np.float32

    def test_gradient_features_flat_field(self):
        patch = np.full((32, 32), 5.0, dtype=np.float32)
        result = compute_gradient_features(patch, features=GRAD_DEFAULT)
        assert np.isclose(result[0], 0.0, atol=1e-5), "grad_mean should be ~0 for constant field"


class TestSpectralFeatures:
    def test_spectral_features_shape(self, tiny_field):
        result = compute_spectral_features(tiny_field, features=SPEC_DEFAULT)
        assert result.shape == (4,)
        assert result.dtype == np.float32


class TestEdgeCases:
    def test_features_handle_nan(self):
        patch = np.ones((32, 32), dtype=np.float32)
        patch[5, 5] = np.nan
        patch[10, 15] = np.nan
        # Should not raise any exceptions
        compute_statistical_features(patch, features=STAT_DEFAULT)
        compute_gradient_features(patch, features=GRAD_DEFAULT)
        compute_spectral_features(patch, features=SPEC_DEFAULT)

    def test_all_features_finite(self, tiny_field):
        stat = compute_statistical_features(tiny_field, features=STAT_DEFAULT)
        grad = compute_gradient_features(tiny_field, features=GRAD_DEFAULT)
        spec = compute_spectral_features(tiny_field, features=SPEC_DEFAULT)
        combined = np.concatenate([stat, grad, spec])
        assert np.all(np.isfinite(combined)), "All feature values should be finite"
