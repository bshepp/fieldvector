"""Tests for src.tiling module."""

import numpy as np
import pytest

from src.tiling import (
    Patch,
    tile_field,
    tile_dem,
    get_patch_at_coords,
    patches_to_metadata,
    get_tiling_info,
)


class TestTileFieldBasic:
    def test_tile_field_basic(self, small_field):
        """128x128 field with patch_size=64 produces 4 patches, each 64x64."""
        patches = tile_field(small_field, patch_size=64)
        assert len(patches) == 4
        for p in patches:
            assert p.data.shape == (64, 64)

    def test_tile_field_with_overlap(self, small_field):
        """128x128 field, patch_size=64, overlap=32 -> 3x3 = 9 patches."""
        patches = tile_field(small_field, patch_size=64, overlap=32)
        assert len(patches) == 9
        rows = {p.row for p in patches}
        cols = {p.col for p in patches}
        assert rows == {0, 1, 2}
        assert cols == {0, 1, 2}

    def test_tile_field_nan_filtering(self, rng):
        """Patch that is mostly NaN should be skipped."""
        field = rng.normal(0, 1, (128, 128)).astype(np.float32)
        # Fill top-left 64x64 region with NaN (> 80% invalid)
        field[:64, :64] = np.nan
        patches = tile_field(field, patch_size=64, min_valid_fraction=0.8)
        # The top-left patch should be excluded
        for p in patches:
            assert not (p.row == 0 and p.col == 0)
        # Remaining 3 patches should survive
        assert len(patches) == 3

    def test_tile_field_pad_partial(self, rng):
        """100x100 field with patch_size=64 pads edge patches to 64x64."""
        field = rng.normal(0, 1, (100, 100)).astype(np.float32)
        patches = tile_field(field, patch_size=64, pad_partial=True)
        assert len(patches) > 0
        for p in patches:
            assert p.data.shape == (64, 64)
        # Should have edge patches (2x2 grid)
        assert len(patches) == 4


class TestPatch:
    def test_patch_center(self, small_field):
        """Verify center property returns midpoint of patch region."""
        patches = tile_field(small_field, patch_size=64)
        p = patches[0]
        expected_center = (p.y_start + 32, p.x_start + 32)
        assert p.center == expected_center


class TestGetPatchAtCoords:
    def test_get_patch_at_coords(self, small_field):
        """Find patch at known coordinates."""
        patches = tile_field(small_field, patch_size=64)
        # Coordinate (10, 10) should be in the first patch (row=0, col=0)
        result = get_patch_at_coords(patches, 10, 10, patch_size=64)
        assert result is not None
        assert result.row == 0
        assert result.col == 0

        # Coordinate outside all patches returns None
        result_none = get_patch_at_coords(patches, 200, 200, patch_size=64)
        assert result_none is None


class TestPatchesMetadata:
    def test_patches_to_metadata(self, small_field):
        """Check dict keys and values."""
        patches = tile_field(small_field, patch_size=64)
        meta = patches_to_metadata(patches)
        assert isinstance(meta, dict)
        assert len(meta) == len(patches)
        for p in patches:
            assert p.id in meta
            entry = meta[p.id]
            assert entry['row'] == p.row
            assert entry['col'] == p.col
            assert entry['y_start'] == p.y_start
            assert entry['x_start'] == p.x_start
            assert entry['center'] == p.center
            assert entry['shape'] == p.data.shape


class TestGetTilingInfo:
    def test_get_tiling_info(self):
        """Check returned dict fields for a simple case."""
        info = get_tiling_info((128, 128), patch_size=64, overlap=0)
        assert info['field_shape'] == (128, 128)
        assert info['patch_size'] == 64
        assert info['overlap'] == 0
        assert info['stride'] == 64
        assert info['n_rows'] == 2
        assert info['n_cols'] == 2
        assert info['total_patches'] == 4
        assert 'coverage' in info


class TestTileDemAlias:
    def test_tile_dem_alias(self):
        """tile_dem is tile_field."""
        assert tile_dem is tile_field
