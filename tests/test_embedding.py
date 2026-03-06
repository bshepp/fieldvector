"""Tests for the embedding computation module."""

import numpy as np
import pytest
from src.embedding import (
    compute_embedding, compute_embedding_from_config,
    compute_embeddings_batch, compute_embeddings_batch_from_config,
    get_embedding_dim
)
from src.config import SignatureConfig, StatisticalConfig, GradientConfig, TextureConfig, StructuralConfig


class FakePatch:
    def __init__(self, data):
        self.data = data


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def patch_64(rng):
    return rng.normal(0, 1, (64, 64)).astype(np.float32)


class TestComputeEmbedding:
    def test_default_shape(self, patch_64):
        """Default config includes stat+gradient+structural+texture."""
        result = compute_embedding(patch_64)
        expected_dim = get_embedding_dim()
        assert result.shape == (expected_dim,)

    def test_dtype(self, patch_64):
        result = compute_embedding(patch_64)
        assert result.dtype == np.float32

    def test_fast_config(self, patch_64):
        """Fast config = statistical + gradient only."""
        config = SignatureConfig(
            statistical=StatisticalConfig(enabled=True),
            gradient=GradientConfig(enabled=True),
            texture=TextureConfig(enabled=False),
            structural=StructuralConfig(enabled=False),
        )
        result = compute_embedding_from_config(patch_64, config)
        assert result.shape == (config.get_total_dim(),)

    def test_deterministic(self, patch_64):
        a = compute_embedding(patch_64)
        b = compute_embedding(patch_64)
        np.testing.assert_array_equal(a, b)


class TestBatch:
    def test_batch_shape(self, rng):
        patches = [FakePatch(rng.normal(0, 1, (64, 64))) for _ in range(3)]
        result = compute_embeddings_batch(patches, verbose=False)
        expected_dim = get_embedding_dim()
        assert result.shape == (3, expected_dim)


class TestDim:
    def test_default_dim(self):
        dim = get_embedding_dim()
        config = SignatureConfig()
        assert dim == config.get_total_dim()

    def test_custom_dim(self):
        config = SignatureConfig(
            statistical=StatisticalConfig(enabled=True),
            gradient=GradientConfig(enabled=False),
            texture=TextureConfig(enabled=False),
            structural=StructuralConfig(enabled=False),
        )
        assert get_embedding_dim(config) == len(config.statistical.features)
