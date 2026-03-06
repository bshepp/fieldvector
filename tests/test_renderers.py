"""Tests for auto-detecting visualization renderers."""

import numpy as np
import pytest
from src.visualization.renderers import render_field, detect_field_type


class TestDetectFieldType:
    def test_signed_centered(self):
        field = np.random.default_rng(42).normal(0, 1, (64, 64))
        assert detect_field_type(field) == 'diverging'

    def test_unsigned_normal_range(self):
        field = np.random.default_rng(42).uniform(10, 50, (64, 64))
        assert detect_field_type(field) == 'sequential'

    def test_large_dynamic_range(self):
        field = np.ones((64, 64)) * 50.0
        field[0, 0] = 0.01
        field[0, 1] = 10000.0
        assert detect_field_type(field) == 'log_sequential'

    def test_constant_field(self):
        field = np.ones((64, 64)) * 5.0
        assert detect_field_type(field) == 'sequential'


class TestRenderField:
    def test_returns_rgb_uint8(self):
        field = np.random.default_rng(42).normal(0, 1, (64, 64))
        img = render_field(field)
        assert img.shape == (64, 64, 3)
        assert img.dtype == np.uint8

    def test_auto_mode(self):
        field = np.random.default_rng(42).normal(0, 1, (64, 64))
        img = render_field(field, mode='auto')
        assert img.shape == (64, 64, 3)

    def test_heatmap_mode(self):
        field = np.random.default_rng(42).uniform(0, 1, (64, 64))
        img = render_field(field, mode='heatmap')
        assert img.shape == (64, 64, 3)

    def test_diverging_mode(self):
        field = np.random.default_rng(42).normal(0, 1, (64, 64))
        img = render_field(field, mode='diverging')
        assert img.shape == (64, 64, 3)

    def test_hillshade_mode(self):
        field = np.random.default_rng(42).uniform(100, 200, (64, 64))
        img = render_field(field, mode='hillshade')
        assert img.shape == (64, 64, 3)

    def test_equalized_mode(self):
        field = np.random.default_rng(42).uniform(0, 1, (64, 64))
        img = render_field(field, mode='equalized')
        assert img.shape == (64, 64, 3)

    def test_custom_colormap(self):
        field = np.random.default_rng(42).uniform(0, 1, (64, 64))
        img = render_field(field, mode='heatmap', colormap='plasma')
        assert img.shape == (64, 64, 3)

    def test_unknown_mode_raises(self):
        field = np.random.default_rng(42).normal(0, 1, (64, 64))
        with pytest.raises(ValueError, match="Unknown render mode"):
            render_field(field, mode='nonexistent')

    def test_nan_handling(self):
        field = np.random.default_rng(42).normal(0, 1, (64, 64))
        field[10:20, 10:20] = np.nan
        img = render_field(field, mode='auto')
        assert img.shape == (64, 64, 3)
        assert img.dtype == np.uint8


class TestBackwardsCompat:
    def test_hillshade_import(self):
        """Existing imports should still work after package conversion."""
        from src.visualization import hillshade
        field = np.random.default_rng(42).uniform(0, 100, (64, 64))
        result = hillshade(field)
        assert result.shape == (64, 64)

    def test_render_field_import(self):
        from src.visualization import render_field as rf
        assert rf is render_field
