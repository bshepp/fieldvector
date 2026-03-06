"""Tests for the HNSW index module."""

import numpy as np
import pytest

from src.index import FieldIndex, TerrainIndex, build_index


@pytest.fixture
def sample_embeddings():
    """10 random 8-dim embeddings (seeded)."""
    return np.random.default_rng(42).normal(0, 1, (10, 8)).astype(np.float32)


@pytest.fixture
def sample_metadata():
    """Metadata dict for 10 patches."""
    return {i: {"y_start": i * 64, "x_start": 0, "row": i, "col": 0} for i in range(10)}


@pytest.fixture
def built_index(sample_embeddings, sample_metadata):
    """A FieldIndex that has already been built."""
    idx = FieldIndex(dim=8)
    idx.build(sample_embeddings, sample_metadata)
    return idx


# -------------------------------------------------------------------
# Tests
# -------------------------------------------------------------------


def test_build_index(sample_embeddings, sample_metadata):
    """Building an index sets is_built to True."""
    idx = build_index(sample_embeddings, sample_metadata)
    assert idx.is_built is True


def test_query_by_id(built_index):
    """Querying by id=0 returns results that include the query patch itself."""
    results = built_index.query_by_id(0, k=5)
    assert len(results) > 0
    returned_ids = [r[0] for r in results]
    assert 0 in returned_ids


def test_query_returns_sorted(built_index):
    """Query results are ordered by ascending distance."""
    results = built_index.query_by_id(0, k=10)
    distances = [r[1] for r in results]
    assert distances == sorted(distances)


def test_save_load_roundtrip(built_index, tmp_path):
    """Saving and loading an index preserves query results."""
    save_path = str(tmp_path / "test_index")
    built_index.save(save_path)

    loaded = FieldIndex.load(save_path)
    assert loaded.is_built is True

    original_results = built_index.query_by_id(0, k=5)
    loaded_results = loaded.query_by_id(0, k=5)

    original_ids = [r[0] for r in original_results]
    loaded_ids = [r[0] for r in loaded_results]
    assert original_ids == loaded_ids


def test_get_stats(built_index):
    """get_stats returns a dict with the expected keys."""
    stats = built_index.get_stats()
    expected_keys = {"n_patches", "embedding_dim", "space", "M", "normalized", "is_built"}
    assert expected_keys.issubset(stats.keys())
    assert stats["n_patches"] == 10
    assert stats["embedding_dim"] == 8
    assert stats["is_built"] is True


def test_build_empty_raises():
    """Building with 0 embeddings raises ValueError."""
    idx = FieldIndex(dim=8)
    with pytest.raises(ValueError, match="0 embeddings"):
        idx.build(
            np.empty((0, 8), dtype=np.float32),
            {},
        )


def test_terrain_index_alias():
    """TerrainIndex is the same class as FieldIndex."""
    assert TerrainIndex is FieldIndex
