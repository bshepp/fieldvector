"""Tests for GLCM and LBP texture feature extractors."""

import numpy as np
import pytest

from src.features.texture import (
    compute_glcm_features,
    compute_lbp_features,
    get_glcm_dim,
    get_lbp_dim,
    GLCM_FEATURES,
    LBP_FEATURES,
)


class TestGLCMFeatures:
    def test_default_shape_dtype(self, tiny_field):
        """Default call returns float32 array with length matching GLCM_FEATURES."""
        result = compute_glcm_features(tiny_field)
        assert result.shape == (len(GLCM_FEATURES),)
        assert result.dtype == np.float32

    def test_uniform_patch_low_contrast(self):
        """A uniform (constant) patch should have contrast < 0.1."""
        patch = np.full((32, 32), 5.0, dtype=np.float32)
        result = compute_glcm_features(patch)
        idx = GLCM_FEATURES.index('glcm_contrast')
        assert result[idx] < 0.1, f"Contrast should be < 0.1 for uniform patch, got {result[idx]}"

    def test_noisy_patch_high_contrast(self):
        """A noisy patch should have contrast > 1.0."""
        rng = np.random.default_rng(99)
        patch = rng.uniform(0, 1, (32, 32)).astype(np.float32)
        result = compute_glcm_features(patch)
        idx = GLCM_FEATURES.index('glcm_contrast')
        assert result[idx] > 1.0, f"Contrast should be > 1.0 for noisy patch, got {result[idx]}"

    def test_uniform_patch_high_energy(self):
        """A uniform (constant) patch should have energy > 0.5."""
        patch = np.full((32, 32), 3.0, dtype=np.float32)
        result = compute_glcm_features(patch)
        idx = GLCM_FEATURES.index('glcm_energy')
        assert result[idx] > 0.5, f"Energy should be > 0.5 for uniform patch, got {result[idx]}"

    def test_subset_features(self, tiny_field):
        """Requesting a subset of features returns correct length."""
        subset = ['glcm_contrast', 'glcm_energy']
        result = compute_glcm_features(tiny_field, features=subset)
        assert result.shape == (2,)
        assert get_glcm_dim(subset) == 2

    def test_nan_handling(self):
        """Patches with NaN values should not produce NaN in output."""
        patch = np.ones((32, 32), dtype=np.float32)
        patch[5, 5] = np.nan
        patch[10, 15] = np.nan
        result = compute_glcm_features(patch)
        assert np.all(np.isfinite(result)), "All GLCM features should be finite even with NaN input"


class TestLBPFeatures:
    def test_default_shape_dtype(self, tiny_field):
        """Default call returns float32 array with length matching LBP_FEATURES."""
        result = compute_lbp_features(tiny_field)
        assert result.shape == (len(LBP_FEATURES),)
        assert result.dtype == np.float32

    def test_constant_patch_high_uniformity(self):
        """A constant patch should have uniformity > 0.8."""
        patch = np.full((32, 32), 7.0, dtype=np.float32)
        result = compute_lbp_features(patch)
        idx = LBP_FEATURES.index('lbp_uniformity')
        assert result[idx] > 0.8, f"Uniformity should be > 0.8 for constant patch, got {result[idx]}"

    def test_noisy_patch_higher_entropy(self):
        """A noisy patch should have higher LBP entropy than a uniform patch."""
        uniform_patch = np.full((32, 32), 5.0, dtype=np.float32)
        rng = np.random.default_rng(42)
        noisy_patch = rng.uniform(0, 1, (32, 32)).astype(np.float32)

        uniform_result = compute_lbp_features(uniform_patch)
        noisy_result = compute_lbp_features(noisy_patch)

        eidx = LBP_FEATURES.index('lbp_entropy')
        assert noisy_result[eidx] > uniform_result[eidx], (
            f"Noisy entropy ({noisy_result[eidx]}) should exceed uniform entropy ({uniform_result[eidx]})"
        )

    def test_nan_handling(self):
        """Patches with NaN values should not produce NaN in output."""
        patch = np.ones((32, 32), dtype=np.float32)
        patch[5, 5] = np.nan
        patch[10, 15] = np.nan
        result = compute_lbp_features(patch)
        assert np.all(np.isfinite(result)), "All LBP features should be finite even with NaN input"
