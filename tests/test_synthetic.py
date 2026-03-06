"""Tests for synthetic field generators."""

import numpy as np
import pytest

from src.synthetic.registry import (
    GENERATOR_REGISTRY,
    register_generator,
    generate,
    list_generators,
    GeneratorInfo,
)


class TestRegistry:
    """Tests for the generator registry."""

    def test_register_generator(self):
        """Registered generators appear in the registry."""
        assert "gaussian_random" in GENERATOR_REGISTRY
        assert isinstance(GENERATOR_REGISTRY["gaussian_random"], GeneratorInfo)

    def test_generate_returns_ndarray(self):
        """generate() returns a numpy ndarray."""
        result = generate("white_noise", size=32, seed=0)
        assert isinstance(result, np.ndarray)

    def test_generate_correct_shape(self):
        """generate() returns array with correct shape."""
        result = generate("white_noise", size=64, seed=0)
        assert result.shape == (64, 64)

    def test_unknown_name_raises(self):
        """generate() raises ValueError for unknown generator name."""
        with pytest.raises(ValueError, match="Unknown generator"):
            generate("nonexistent_generator_xyz")

    def test_list_generators(self):
        """list_generators() returns dict of names to descriptions."""
        gens = list_generators()
        assert isinstance(gens, dict)
        assert "gaussian_random" in gens
        assert "white_noise" in gens

    def test_deterministic_with_seed(self):
        """Generators with seed produce identical results."""
        a = generate("white_noise", size=32, seed=42)
        b = generate("white_noise", size=32, seed=42)
        np.testing.assert_array_equal(a, b)

    def test_different_seeds_differ(self):
        """Different seeds produce different results."""
        a = generate("white_noise", size=32, seed=1)
        b = generate("white_noise", size=32, seed=2)
        assert not np.array_equal(a, b)


class TestGaussianRandom:
    def test_shape(self):
        result = generate("gaussian_random", size=64, seed=0)
        assert result.shape == (64, 64)

    def test_smoother_than_white_noise(self):
        """Correlated field should have smaller gradient magnitudes on average."""
        corr = generate("gaussian_random", size=128, correlation_length=10, seed=0)
        wn = generate("white_noise", size=128, seed=0)
        grad_corr = np.mean(np.abs(np.diff(corr, axis=0)))
        grad_wn = np.mean(np.abs(np.diff(wn, axis=0)))
        assert grad_corr < grad_wn


class TestPerlin:
    def test_shape(self):
        result = generate("perlin", size=64, seed=0)
        assert result.shape == (64, 64)

    def test_smoother_than_white_noise(self):
        p = generate("perlin", size=128, seed=0)
        wn = generate("white_noise", size=128, seed=0)
        grad_p = np.mean(np.abs(np.diff(p, axis=0)))
        grad_wn = np.mean(np.abs(np.diff(wn, axis=0)))
        assert grad_p < grad_wn


class TestGradient:
    def test_shape(self):
        result = generate("gradient", size=64)
        assert result.shape == (64, 64)

    def test_rows_equal_for_horizontal(self):
        """Horizontal gradient (angle=0) should have identical rows."""
        g = generate("gradient", size=32, angle=0.0, slope=1.0)
        for i in range(1, g.shape[0]):
            np.testing.assert_array_almost_equal(g[i], g[0])

    def test_slope_affects_range(self):
        g1 = generate("gradient", size=32, angle=0.0, slope=1.0)
        g2 = generate("gradient", size=32, angle=0.0, slope=2.0)
        assert np.ptp(g2) > np.ptp(g1)


class TestSine2D:
    def test_shape(self):
        result = generate("sine_2d", size=64)
        assert result.shape == (64, 64)

    def test_amplitude(self):
        s = generate("sine_2d", size=128, amplitude=2.0, frequency=0.05)
        assert np.max(np.abs(s)) <= 2.0 + 1e-10

    def test_rows_equal_for_horizontal(self):
        """Horizontal sine (angle=0) should have identical rows."""
        s = generate("sine_2d", size=64, angle=0.0, frequency=0.1)
        for i in range(1, s.shape[0]):
            np.testing.assert_array_almost_equal(s[i], s[0])


class TestSpots:
    def test_shape(self):
        result = generate("spots", size=64, seed=0)
        assert result.shape == (64, 64)

    def test_has_peaks(self):
        """Spots field should have distinct peaks above the background."""
        s = generate("spots", size=128, n_spots=10, spot_radius=5, seed=42)
        assert np.max(s) > 0.5  # peaks significantly above zero background

    def test_mostly_zero_background(self):
        """Most pixels should be near zero (background)."""
        s = generate("spots", size=128, n_spots=5, spot_radius=3, seed=0)
        near_zero = np.sum(np.abs(s) < 0.01)
        total = s.size
        assert near_zero > total * 0.5


class TestStepEdge:
    def test_shape(self):
        result = generate("step_edge", size=64)
        assert result.shape == (64, 64)

    def test_two_values(self):
        """Step edge should contain exactly two unique values."""
        s = generate("step_edge", size=64, angle=0.0, low_value=0.0, high_value=1.0)
        unique = np.unique(s)
        assert len(unique) == 2
        np.testing.assert_array_almost_equal(sorted(unique), [0.0, 1.0])


class TestCheckerboard:
    def test_shape(self):
        result = generate("checkerboard", size=64)
        assert result.shape == (64, 64)

    def test_two_values(self):
        c = generate("checkerboard", size=64, square_size=16)
        unique = np.unique(c)
        assert len(unique) == 2

    def test_alternates(self):
        """Adjacent squares should have different values."""
        c = generate("checkerboard", size=64, square_size=16, low_value=0.0, high_value=1.0)
        # Check that (0,0) and (16,0) differ
        assert c[0, 0] != c[16, 0]
        # Check that (0,0) and (0,16) differ
        assert c[0, 0] != c[0, 16]
        # Diagonal should be same
        assert c[0, 0] == c[16, 16]


class TestWhiteNoise:
    def test_shape(self):
        result = generate("white_noise", size=64, seed=0)
        assert result.shape == (64, 64)

    def test_mean_and_std(self):
        wn = generate("white_noise", size=256, mean=5.0, std=2.0, seed=0)
        assert abs(np.mean(wn) - 5.0) < 0.5
        assert abs(np.std(wn) - 2.0) < 0.5

    def test_uncorrelated(self):
        """White noise should have near-zero autocorrelation at lag 1."""
        wn = generate("white_noise", size=256, seed=0)
        row = wn[0]
        corr = np.corrcoef(row[:-1], row[1:])[0, 1]
        assert abs(corr) < 0.15
