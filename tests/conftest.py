"""Shared fixtures for FieldVector tests."""

import numpy as np
import pytest


@pytest.fixture
def rng():
    """Seeded random number generator."""
    return np.random.default_rng(42)


@pytest.fixture
def small_field(rng):
    """128x128 synthetic field with smooth gradient + noise."""
    y, x = np.mgrid[0:128, 0:128]
    return (y * 0.5 + x * 0.3 + rng.normal(0, 5, (128, 128))).astype(np.float32)


@pytest.fixture
def tiny_field(rng):
    """32x32 minimal field for fast tests."""
    return rng.normal(100, 20, (32, 32)).astype(np.float32)
