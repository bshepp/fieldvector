"""Tests for local complexity and lacunarity feature extractors."""

import numpy as np
import pytest

from src.features.local_complexity import (
    compute_local_complexity_features,
    compute_lacunarity_features,
    LOCAL_COMPLEXITY_FEATURES,
    LACUNARITY_FEATURES,
    get_local_complexity_dim,
    get_lacunarity_dim,
)


class TestLocalComplexityFeatures:
    def test_default_shape_dtype(self, tiny_field):
        result = compute_local_complexity_features(tiny_field)
        assert result.shape == (len(LOCAL_COMPLEXITY_FEATURES),)
        assert result.dtype == np.float32

    def test_constant_field_near_zero_variance(self):
        patch = np.full((32, 32), 5.0, dtype=np.float32)
        result = compute_local_complexity_features(patch)
        # local_var_mean is first feature
        local_var_mean = result[LOCAL_COMPLEXITY_FEATURES.index('local_var_mean')]
        assert local_var_mean < 0.01, f"Constant field should have near-zero local variance, got {local_var_mean}"

    def test_noisy_field_high_variance(self):
        rng = np.random.default_rng(123)
        patch = rng.normal(0, 10, (32, 32)).astype(np.float32)
        result = compute_local_complexity_features(patch)
        local_var_mean = result[LOCAL_COMPLEXITY_FEATURES.index('local_var_mean')]
        assert local_var_mean > 0.1, f"Noisy field should have high local variance, got {local_var_mean}"

    def test_nan_handling(self):
        patch = np.ones((32, 32), dtype=np.float32)
        patch[5, 5] = np.nan
        patch[10, 15] = np.nan
        result = compute_local_complexity_features(patch)
        assert np.all(np.isfinite(result)), "All features should be finite even with NaN input"


class TestLacunarityFeatures:
    def test_default_shape_dtype(self, tiny_field):
        result = compute_lacunarity_features(tiny_field)
        assert result.shape == (len(LACUNARITY_FEATURES),)
        assert result.dtype == np.float32

    def test_constant_field_lacunarity_near_one(self):
        patch = np.full((32, 32), 5.0, dtype=np.float32)
        result = compute_lacunarity_features(patch)
        lac_small = result[LACUNARITY_FEATURES.index('lacunarity_small')]
        lac_large = result[LACUNARITY_FEATURES.index('lacunarity_large')]
        assert abs(lac_small - 1.0) < 0.01, f"Constant field lacunarity_small should be ~1.0, got {lac_small}"
        assert abs(lac_large - 1.0) < 0.01, f"Constant field lacunarity_large should be ~1.0, got {lac_large}"

    def test_checkerboard_higher_than_constant(self):
        # Block checkerboard (8x8 blocks) — has spatial heterogeneity
        y, x = np.mgrid[0:64, 0:64]
        checker = ((y // 8 + x // 8) % 2).astype(np.float64)
        lac_checker = compute_lacunarity_features(checker)

        # Constant field — no heterogeneity at all
        constant = np.ones((64, 64), dtype=np.float64)
        lac_constant = compute_lacunarity_features(constant)

        idx_small = LACUNARITY_FEATURES.index('lacunarity_small')
        assert lac_checker[idx_small] > lac_constant[idx_small], \
            "Checkerboard should have higher lacunarity than constant field"

    def test_nan_handling(self):
        patch = np.ones((32, 32), dtype=np.float32)
        patch[5, 5] = np.nan
        patch[10, 15] = np.nan
        result = compute_lacunarity_features(patch)
        assert np.all(np.isfinite(result)), "All features should be finite even with NaN input"
