"""Tests for the embedding computation module."""

import numpy as np
import pytest

from src.embedding import (
    compute_embedding,
    compute_embedding_from_config,
    compute_embeddings_batch,
    compute_embeddings_batch_from_config,
    get_embedding_dim,
)
from src.config import SignatureConfig, StatisticalConfig, GradientConfig, SpectralConfig


class FakePatch:
    """Minimal patch-like object carrying a .data attribute."""

    def __init__(self, data: np.ndarray):
        self.data = data


@pytest.fixture
def patch_64(rng):
    """64x64 random patch."""
    return rng.normal(0, 1, (64, 64)).astype(np.float32)


@pytest.fixture
def stat_only_config():
    """Config with only statistical features enabled."""
    return SignatureConfig(
        statistical=StatisticalConfig(enabled=True),
        gradient=GradientConfig(enabled=False),
        spectral=SpectralConfig(enabled=False),
    )


# -------------------------------------------------------------------
# Tests
# -------------------------------------------------------------------


def test_compute_embedding_shape(patch_64):
    """Default embedding of a 64x64 patch has shape (8,)."""
    emb = compute_embedding(patch_64)
    assert emb.shape == (8,)


def test_compute_embedding_dtype(patch_64):
    """Embedding dtype is float32."""
    emb = compute_embedding(patch_64)
    assert emb.dtype == np.float32


def test_compute_embedding_from_config(patch_64, stat_only_config):
    """Custom config with only statistical features produces correct dim."""
    expected_dim = stat_only_config.get_total_dim()  # 5
    emb = compute_embedding_from_config(patch_64, stat_only_config)
    assert emb.shape == (expected_dim,)
    assert emb.dtype == np.float32


def test_compute_embeddings_batch(rng):
    """Batch embedding of 3 patches returns shape (3, 8)."""
    patches = [FakePatch(rng.normal(0, 1, (64, 64)).astype(np.float32)) for _ in range(3)]
    result = compute_embeddings_batch(patches, verbose=False)
    assert result.shape == (3, 8)
    assert result.dtype == np.float32


def test_get_embedding_dim(stat_only_config):
    """get_embedding_dim returns 8 for default and matches custom config."""
    assert get_embedding_dim() == 8
    assert get_embedding_dim(stat_only_config) == stat_only_config.get_total_dim()


def test_embedding_deterministic(patch_64):
    """Same input produces identical output across two calls."""
    emb1 = compute_embedding(patch_64)
    emb2 = compute_embedding(patch_64)
    np.testing.assert_array_equal(emb1, emb2)
