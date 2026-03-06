"""Tests for structure tensor and Gabor feature extractors."""

import numpy as np
import pytest

from src.features.structural import (
    compute_structure_tensor_features,
    compute_gabor_features,
    STRUCTURE_TENSOR_FEATURES,
    GABOR_FEATURES,
    get_structure_tensor_dim,
    get_gabor_dim,
)


class TestStructureTensorDefaults:
    def test_default_shape_and_dtype(self, tiny_field):
        result = compute_structure_tensor_features(tiny_field)
        assert result.shape == (len(STRUCTURE_TENSOR_FEATURES),)
        assert result.dtype == np.float32

    def test_isotropic_field_low_anisotropy(self):
        rng = np.random.default_rng(123)
        patch = rng.normal(0, 1, (64, 64)).astype(np.float32)
        result = compute_structure_tensor_features(patch, features=['anisotropy'])
        assert result[0] < 0.5, "White noise should have low anisotropy"

    def test_anisotropic_field_high_anisotropy(self):
        # Horizontal stripes: strong gradient in y, none in x
        y = np.linspace(0, 4 * np.pi, 64)
        patch = np.tile(np.sin(y), (64, 1)).T.astype(np.float32)
        result = compute_structure_tensor_features(patch, features=['anisotropy'])
        assert result[0] > 0.5, "Horizontal stripes should have high anisotropy"

    def test_subset_features(self, tiny_field):
        subset = ['anisotropy', 'edge_strength']
        result = compute_structure_tensor_features(tiny_field, features=subset)
        assert result.shape == (2,)

    def test_constant_patch_no_nan_inf(self):
        patch = np.full((32, 32), 42.0, dtype=np.float32)
        result = compute_structure_tensor_features(patch)
        assert np.all(np.isfinite(result)), "Constant patch should produce finite values"

    def test_nan_handling(self):
        patch = np.ones((32, 32), dtype=np.float32)
        patch[5, 5] = np.nan
        patch[10, 15] = np.nan
        result = compute_structure_tensor_features(patch)
        assert np.all(np.isfinite(result)), "NaN in input should not propagate"


class TestGaborDefaults:
    def test_default_shape_and_dtype(self, tiny_field):
        result = compute_gabor_features(tiny_field)
        assert result.shape == (len(GABOR_FEATURES),)
        assert result.dtype == np.float32

    def test_oriented_pattern_positive_energy(self):
        # Vertical stripes
        x = np.linspace(0, 8 * np.pi, 64)
        patch = np.tile(np.sin(x), (64, 1)).astype(np.float32)
        result = compute_gabor_features(patch, features=['gabor_mean_energy'])
        assert result[0] > 0, "Vertical stripes should produce positive Gabor energy"

    def test_constant_patch_safe(self):
        patch = np.full((32, 32), 5.0, dtype=np.float32)
        result = compute_gabor_features(patch)
        assert np.all(np.isfinite(result)), "Constant patch should produce finite values"

    def test_nan_handling(self):
        patch = np.ones((32, 32), dtype=np.float32)
        patch[3, 7] = np.nan
        result = compute_gabor_features(patch)
        assert np.all(np.isfinite(result)), "NaN in input should not propagate"


class TestDimHelpers:
    def test_structure_tensor_dim_default(self):
        assert get_structure_tensor_dim() == len(STRUCTURE_TENSOR_FEATURES)

    def test_structure_tensor_dim_subset(self):
        assert get_structure_tensor_dim(['anisotropy', 'coherence']) == 2

    def test_gabor_dim_default(self):
        assert get_gabor_dim() == len(GABOR_FEATURES)

    def test_gabor_dim_subset(self):
        assert get_gabor_dim(['gabor_mean_energy']) == 1
