"""Tests for src.utils.io module."""

import numpy as np
import pytest

from src.utils.io import load_field, load_dem, save_field, get_field_info


class TestLoadField:
    def test_load_field_npy(self, tmp_path, tiny_field):
        """Save .npy, load it back, check array_equal."""
        path = tmp_path / "field.npy"
        np.save(path, tiny_field)
        loaded = load_field(str(path))
        np.testing.assert_array_equal(loaded, tiny_field)

    def test_load_field_npz(self, tmp_path, tiny_field):
        """Save .npz, load first array."""
        path = tmp_path / "field.npz"
        np.savez(path, elevation=tiny_field)
        loaded = load_field(str(path))
        np.testing.assert_array_equal(loaded, tiny_field)

    def test_load_field_unsupported(self, tmp_path):
        """.csv raises ValueError."""
        path = tmp_path / "field.csv"
        path.write_text("1,2,3")
        with pytest.raises(ValueError, match="Unsupported format"):
            load_field(str(path))


class TestSaveField:
    def test_save_field_npy(self, tmp_path, tiny_field):
        """Roundtrip save/load via save_field."""
        path = tmp_path / "out.npy"
        save_field(str(path), tiny_field)
        loaded = load_field(str(path))
        np.testing.assert_array_equal(loaded, tiny_field)


class TestGetFieldInfo:
    def test_get_field_info(self, tiny_field):
        """Check all dict keys and correct values."""
        info = get_field_info(tiny_field)
        assert info['shape'] == tiny_field.shape
        assert info['dtype'] == str(tiny_field.dtype)
        assert info['min'] == pytest.approx(float(np.nanmin(tiny_field)))
        assert info['max'] == pytest.approx(float(np.nanmax(tiny_field)))
        assert info['mean'] == pytest.approx(float(np.nanmean(tiny_field)))
        assert info['std'] == pytest.approx(float(np.nanstd(tiny_field)))
        assert info['has_nan'] is False
        assert info['range'] == pytest.approx(float(np.nanmax(tiny_field) - np.nanmin(tiny_field)))

    def test_get_field_info_with_nan(self, tiny_field):
        """Field with NaN has has_nan=True."""
        field = tiny_field.copy()
        field[0, 0] = np.nan
        info = get_field_info(field)
        assert info['has_nan'] is True


class TestLoadDemAlias:
    def test_load_dem_alias(self):
        """load_dem is load_field."""
        assert load_dem is load_field
