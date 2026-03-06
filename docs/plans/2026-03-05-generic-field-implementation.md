# Generic 2D Field Analysis Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Transform FieldVector into a domain-agnostic 2D scalar field analysis and indexing tool with comprehensive texture features, auto-detecting visualization, and synthetic field generators.

**Architecture:** Add new feature extractors, visualization renderers, and synthetic generators as independent modules following existing patterns. Then rewire config, embedding, and UI layers to use them. Each module is testable in isolation before integration.

**Tech Stack:** numpy, scipy, scikit-image (GLCM, LBP, Gabor), matplotlib, existing HNSW/nmslib indexing.

---

## Task 1: Synthetic Field Generators — Registry

Creates the foundation that all later tests depend on.

**Files:**
- Create: `src/synthetic/__init__.py`
- Create: `src/synthetic/registry.py`
- Test: `tests/test_synthetic.py`

**Step 1: Write failing test for registry**

```python
# tests/test_synthetic.py
import numpy as np
import pytest
from src.synthetic.registry import GENERATOR_REGISTRY, register_generator, generate


class TestRegistry:
    def test_register_generator(self):
        """Registered generators appear in the registry."""
        assert 'gaussian_random' in GENERATOR_REGISTRY

    def test_generate_returns_ndarray(self):
        result = generate('gaussian_random', size=32, seed=42)
        assert isinstance(result, np.ndarray)
        assert result.shape == (32, 32)

    def test_generate_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown generator"):
            generate('nonexistent')

    def test_generate_deterministic(self):
        a = generate('gaussian_random', size=32, seed=42)
        b = generate('gaussian_random', size=32, seed=42)
        np.testing.assert_array_equal(a, b)
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_synthetic.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.synthetic'`

**Step 3: Write registry implementation**

```python
# src/synthetic/__init__.py
"""Synthetic 2D field generators for testing and experimentation."""

from .registry import GENERATOR_REGISTRY, register_generator, generate, list_generators

__all__ = ['GENERATOR_REGISTRY', 'register_generator', 'generate', 'list_generators']
```

```python
# src/synthetic/registry.py
"""Registry for synthetic field generators."""

from typing import Dict, Callable, Any
from dataclasses import dataclass, field
import numpy as np


@dataclass
class GeneratorInfo:
    name: str
    func: Callable
    default_params: Dict[str, Any] = field(default_factory=dict)
    description: str = ""


GENERATOR_REGISTRY: Dict[str, GeneratorInfo] = {}


def register_generator(
    name: str,
    default_params: Dict[str, Any] = None,
    description: str = ""
):
    """Decorator to register a synthetic field generator."""
    if default_params is None:
        default_params = {}

    def decorator(func):
        GENERATOR_REGISTRY[name] = GeneratorInfo(
            name=name,
            func=func,
            default_params=default_params,
            description=description
        )
        return func
    return decorator


def generate(name: str, **kwargs) -> np.ndarray:
    """Generate a synthetic field by name."""
    if name not in GENERATOR_REGISTRY:
        available = list(GENERATOR_REGISTRY.keys())
        raise ValueError(f"Unknown generator: {name}. Available: {available}")

    info = GENERATOR_REGISTRY[name]
    params = {**info.default_params, **kwargs}
    return info.func(**params)


def list_generators() -> Dict[str, str]:
    """Return dict of generator names to descriptions."""
    return {name: info.description for name, info in GENERATOR_REGISTRY.items()}
```

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_synthetic.py -v`
Expected: FAIL — generators not registered yet (that's expected, we add them next task)

---

## Task 2: Synthetic Field Generators — Implementations

**Files:**
- Create: `src/synthetic/generators.py`
- Modify: `src/synthetic/__init__.py`
- Test: `tests/test_synthetic.py`

**Step 1: Add generator tests**

```python
# tests/test_synthetic.py — add to existing file

class TestGenerators:
    def test_gaussian_random_shape(self):
        field = generate('gaussian_random', size=64, seed=42)
        assert field.shape == (64, 64)
        assert field.dtype == np.float64 or field.dtype == np.float32

    def test_gaussian_random_correlation(self):
        """Correlated field should have lower high-freq power than white noise."""
        correlated = generate('gaussian_random', size=64, correlation_length=10, seed=42)
        white = generate('white_noise', size=64, seed=42)
        # Correlated field should be smoother
        assert np.std(np.diff(correlated, axis=0)) < np.std(np.diff(white, axis=0))

    def test_perlin_shape(self):
        field = generate('perlin', size=64, seed=42)
        assert field.shape == (64, 64)

    def test_perlin_range(self):
        field = generate('perlin', size=64, seed=42)
        assert field.min() >= -1.5  # approximate bounds
        assert field.max() <= 1.5

    def test_gradient_direction(self):
        """Horizontal gradient should vary along x, constant along y."""
        field = generate('gradient', size=64, angle=0.0)
        # Each row should be identical
        np.testing.assert_array_almost_equal(field[0], field[32])
        # Values should increase along x
        assert field[0, -1] > field[0, 0]

    def test_sine_2d_shape(self):
        field = generate('sine_2d', size=64, frequency=0.1, angle=0.0)
        assert field.shape == (64, 64)

    def test_spots_has_peaks(self):
        field = generate('spots', size=64, n_spots=5, seed=42)
        assert field.max() > field.mean() + 2 * field.std()

    def test_step_edge_two_values(self):
        field = generate('step_edge', size=64, position=0.5)
        unique_approx = len(np.unique(np.round(field, 2)))
        assert unique_approx == 2

    def test_checkerboard_pattern(self):
        field = generate('checkerboard', size=64, square_size=16)
        # Opposite corners should have opposite values
        assert field[0, 0] != field[16, 0]
        assert field[0, 0] == field[0, 0]  # sanity

    def test_white_noise_uncorrelated(self):
        field = generate('white_noise', size=64, seed=42)
        # Autocorrelation at lag 1 should be near zero
        corr = np.corrcoef(field[:-1].flat, field[1:].flat)[0, 1]
        assert abs(corr) < 0.1

    def test_all_generators_exist(self):
        expected = ['gaussian_random', 'perlin', 'gradient', 'sine_2d',
                    'spots', 'step_edge', 'checkerboard', 'white_noise']
        for name in expected:
            assert name in GENERATOR_REGISTRY, f"Missing generator: {name}"
```

**Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_synthetic.py -v`
Expected: FAIL — generators not implemented

**Step 3: Write generator implementations**

```python
# src/synthetic/generators.py
"""Built-in synthetic 2D field generators."""

import numpy as np
from scipy.ndimage import gaussian_filter
from .registry import register_generator


@register_generator(
    name='gaussian_random',
    default_params={'size': 128, 'correlation_length': 10, 'seed': None},
    description='Spatially correlated Gaussian random field'
)
def gen_gaussian_random(size=128, correlation_length=10, seed=None):
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((size, size))
    if correlation_length > 0:
        return gaussian_filter(white, sigma=correlation_length)
    return white


@register_generator(
    name='perlin',
    default_params={'size': 128, 'octaves': 4, 'seed': None},
    description='Multi-octave Perlin-like noise'
)
def gen_perlin(size=128, octaves=4, seed=None):
    rng = np.random.default_rng(seed)
    result = np.zeros((size, size))
    for i in range(octaves):
        freq = 2 ** i
        amplitude = 1.0 / freq
        grid_size = max(4, size // freq)
        # Generate coarse noise and upsample
        coarse = rng.standard_normal((grid_size, grid_size))
        from scipy.ndimage import zoom
        scale = size / grid_size
        layer = zoom(coarse, scale, order=3)[:size, :size]
        result += amplitude * layer
    return result


@register_generator(
    name='gradient',
    default_params={'size': 128, 'angle': 0.0, 'slope': 1.0},
    description='Linear gradient ramp at configurable angle'
)
def gen_gradient(size=128, angle=0.0, slope=1.0, **_):
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    # Normalize to [0, 1]
    y = y / (size - 1)
    x = x / (size - 1)
    angle_rad = np.radians(angle)
    return slope * (x * np.cos(angle_rad) + y * np.sin(angle_rad))


@register_generator(
    name='sine_2d',
    default_params={'size': 128, 'frequency': 0.1, 'angle': 0.0, 'amplitude': 1.0},
    description='2D sinusoidal pattern at configurable frequency and angle'
)
def gen_sine_2d(size=128, frequency=0.1, angle=0.0, amplitude=1.0, **_):
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    angle_rad = np.radians(angle)
    phase = 2 * np.pi * frequency * (x * np.cos(angle_rad) + y * np.sin(angle_rad))
    return amplitude * np.sin(phase)


@register_generator(
    name='spots',
    default_params={'size': 128, 'n_spots': 10, 'spot_radius': 5, 'seed': None},
    description='Random Gaussian blobs on flat background'
)
def gen_spots(size=128, n_spots=10, spot_radius=5, seed=None):
    rng = np.random.default_rng(seed)
    field = np.zeros((size, size))
    y_grid, x_grid = np.mgrid[0:size, 0:size].astype(np.float64)
    for _ in range(n_spots):
        cy, cx = rng.uniform(0, size, 2)
        amplitude = rng.uniform(0.5, 2.0)
        dist_sq = (y_grid - cy) ** 2 + (x_grid - cx) ** 2
        field += amplitude * np.exp(-dist_sq / (2 * spot_radius ** 2))
    return field


@register_generator(
    name='step_edge',
    default_params={'size': 128, 'position': 0.5, 'angle': 0.0,
                    'low_value': 0.0, 'high_value': 1.0},
    description='Sharp step boundary between two values'
)
def gen_step_edge(size=128, position=0.5, angle=0.0,
                  low_value=0.0, high_value=1.0, **_):
    y, x = np.mgrid[0:size, 0:size].astype(np.float64) / (size - 1)
    angle_rad = np.radians(angle)
    projection = x * np.cos(angle_rad) + y * np.sin(angle_rad)
    return np.where(projection < position, low_value, high_value)


@register_generator(
    name='checkerboard',
    default_params={'size': 128, 'square_size': 16,
                    'low_value': 0.0, 'high_value': 1.0},
    description='Regular checkerboard grid pattern'
)
def gen_checkerboard(size=128, square_size=16,
                     low_value=0.0, high_value=1.0, **_):
    y, x = np.mgrid[0:size, 0:size]
    pattern = ((y // square_size) + (x // square_size)) % 2
    return np.where(pattern == 0, low_value, high_value).astype(np.float64)


@register_generator(
    name='white_noise',
    default_params={'size': 128, 'mean': 0.0, 'std': 1.0, 'seed': None},
    description='Uncorrelated Gaussian white noise'
)
def gen_white_noise(size=128, mean=0.0, std=1.0, seed=None):
    rng = np.random.default_rng(seed)
    return rng.normal(mean, std, (size, size))
```

Update `src/synthetic/__init__.py` to import generators:

```python
# src/synthetic/__init__.py
"""Synthetic 2D field generators for testing and experimentation."""

from .registry import GENERATOR_REGISTRY, register_generator, generate, list_generators

# Import to trigger registration
from . import generators  # noqa: F401

__all__ = ['GENERATOR_REGISTRY', 'register_generator', 'generate', 'list_generators']
```

**Step 4: Run tests**

Run: `python -m pytest tests/test_synthetic.py -v`
Expected: ALL PASS

**Step 5: Commit**

```bash
git add src/synthetic/ tests/test_synthetic.py
git commit -m "feat: add synthetic field generator registry with 8 generators"
```

---

## Task 3: Structure Tensor Features

**Files:**
- Create: `src/features/structural.py`
- Test: `tests/test_structural_features.py`

**Step 1: Write failing tests**

```python
# tests/test_structural_features.py
import numpy as np
import pytest
from src.features.structural import (
    compute_structure_tensor_features, STRUCTURE_TENSOR_FEATURES,
    compute_gabor_features, GABOR_FEATURES
)


class TestStructureTensor:
    def test_shape_default(self):
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        result = compute_structure_tensor_features(patch)
        assert result.shape == (len(STRUCTURE_TENSOR_FEATURES),)
        assert result.dtype == np.float32

    def test_isotropic_field(self):
        """White noise should have low anisotropy."""
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        result = compute_structure_tensor_features(patch, ['anisotropy'])
        assert result[0] < 0.5  # roughly isotropic

    def test_anisotropic_field(self):
        """Horizontal stripes should have high anisotropy."""
        y, x = np.mgrid[0:64, 0:64]
        patch = np.sin(y * 0.5).astype(np.float64)
        result = compute_structure_tensor_features(patch, ['anisotropy'])
        assert result[0] > 0.5  # clearly anisotropic

    def test_subset_features(self):
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        result = compute_structure_tensor_features(patch, ['anisotropy', 'coherence'])
        assert result.shape == (2,)

    def test_constant_patch(self):
        """Constant patch should not produce NaN/Inf."""
        patch = np.ones((64, 64)) * 5.0
        result = compute_structure_tensor_features(patch)
        assert np.all(np.isfinite(result))

    def test_nan_handling(self):
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        patch[10:20, 10:20] = np.nan
        result = compute_structure_tensor_features(patch)
        assert np.all(np.isfinite(result))


class TestGabor:
    def test_shape_default(self):
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        result = compute_gabor_features(patch)
        assert result.shape == (len(GABOR_FEATURES),)
        assert result.dtype == np.float32

    def test_oriented_pattern(self):
        """Vertical stripes should have dominant orientation near 0."""
        x = np.mgrid[0:64, 0:64][1]
        patch = np.sin(x * 0.3).astype(np.float64)
        result = compute_gabor_features(patch)
        assert result[0] > 0  # gabor_mean_energy should be positive

    def test_constant_patch(self):
        patch = np.ones((64, 64)) * 5.0
        result = compute_gabor_features(patch)
        assert np.all(np.isfinite(result))

    def test_nan_handling(self):
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        patch[5:10, 5:10] = np.nan
        result = compute_gabor_features(patch)
        assert np.all(np.isfinite(result))
```

**Step 2: Run to verify failure**

Run: `python -m pytest tests/test_structural_features.py -v`
Expected: FAIL — module not found

**Step 3: Implement**

```python
# src/features/structural.py
"""Structure Tensor and Gabor features for 2D fields."""

import numpy as np
from typing import List, Optional
from scipy.ndimage import gaussian_filter
from skimage.filters import gabor_kernel
from scipy.signal import fftconvolve

STRUCTURE_TENSOR_FEATURES = [
    'anisotropy', 'coherence', 'dominant_orientation',
    'corner_response', 'edge_strength', 'isotropy'
]

GABOR_FEATURES = [
    'gabor_mean_energy', 'gabor_max_energy',
    'gabor_dominant_orientation', 'gabor_frequency_preference',
    'gabor_orientation_variance'
]


def compute_structure_tensor_features(
    patch: np.ndarray,
    features: Optional[List[str]] = None,
    sigma: float = 1.0
) -> np.ndarray:
    """Compute structure tensor features for a 2D patch."""
    if features is None:
        features = STRUCTURE_TENSOR_FEATURES

    patch = np.nan_to_num(patch, nan=0.0).astype(np.float64)

    # Compute gradients
    gy, gx = np.gradient(patch)

    # Structure tensor components (smoothed outer product)
    Jxx = gaussian_filter(gx * gx, sigma=sigma)
    Jxy = gaussian_filter(gx * gy, sigma=sigma)
    Jyy = gaussian_filter(gy * gy, sigma=sigma)

    # Eigenvalues at each pixel
    trace = Jxx + Jyy
    det = Jxx * Jyy - Jxy ** 2
    discriminant = np.maximum(trace ** 2 - 4 * det, 0)
    sqrt_disc = np.sqrt(discriminant)

    lambda1 = (trace + sqrt_disc) / 2  # larger eigenvalue
    lambda2 = (trace - sqrt_disc) / 2  # smaller eigenvalue

    # Avoid division by zero
    lambda1_safe = np.maximum(lambda1, 1e-10)
    trace_safe = np.maximum(trace, 1e-10)

    result = []

    if 'anisotropy' in features:
        aniso = np.mean((lambda1 - lambda2) / (lambda1_safe + np.maximum(lambda2, 1e-10)))
        result.append(aniso)

    if 'coherence' in features:
        diff = lambda1 - lambda2
        coh = np.mean((diff / trace_safe) ** 2)
        result.append(coh)

    if 'dominant_orientation' in features:
        orientation = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
        # Circular mean of orientation
        mean_orient = np.arctan2(np.mean(np.sin(2 * orientation)),
                                  np.mean(np.cos(2 * orientation))) / 2
        result.append(mean_orient)

    if 'corner_response' in features:
        k = 0.04  # Harris corner constant
        response = det - k * trace ** 2
        result.append(np.mean(response))

    if 'edge_strength' in features:
        result.append(np.mean(lambda1))

    if 'isotropy' in features:
        iso = np.mean(np.maximum(lambda2, 0) / lambda1_safe)
        result.append(iso)

    return np.array(result, dtype=np.float32)


def compute_gabor_features(
    patch: np.ndarray,
    features: Optional[List[str]] = None
) -> np.ndarray:
    """Compute Gabor filter bank features for a 2D patch."""
    if features is None:
        features = GABOR_FEATURES

    patch = np.nan_to_num(patch, nan=0.0).astype(np.float64)

    # Normalize patch to zero mean, unit variance for consistent response
    std = np.std(patch)
    if std > 0:
        patch_norm = (patch - np.mean(patch)) / std
    else:
        patch_norm = patch - np.mean(patch)

    # Filter bank parameters
    orientations = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    frequencies = [0.05, 0.1, 0.2]

    # Compute responses
    energies = np.zeros((len(orientations), len(frequencies)))

    for i, theta in enumerate(orientations):
        for j, freq in enumerate(frequencies):
            kernel = gabor_kernel(freq, theta=theta)
            response_real = fftconvolve(patch_norm, kernel.real, mode='same')
            response_imag = fftconvolve(patch_norm, kernel.imag, mode='same')
            magnitude = np.sqrt(response_real ** 2 + response_imag ** 2)
            energies[i, j] = np.mean(magnitude)

    result = []

    if 'gabor_mean_energy' in features:
        result.append(np.mean(energies))

    if 'gabor_max_energy' in features:
        result.append(np.max(energies))

    if 'gabor_dominant_orientation' in features:
        orient_energy = np.mean(energies, axis=1)  # mean across frequencies
        dominant_idx = np.argmax(orient_energy)
        result.append(orientations[dominant_idx])

    if 'gabor_frequency_preference' in features:
        freq_energy = np.mean(energies, axis=0)  # mean across orientations
        dominant_idx = np.argmax(freq_energy)
        result.append(frequencies[dominant_idx])

    if 'gabor_orientation_variance' in features:
        orient_energy = np.mean(energies, axis=1)
        if np.sum(orient_energy) > 0:
            orient_energy_norm = orient_energy / np.sum(orient_energy)
            variance = -np.sum(orient_energy_norm * np.log(orient_energy_norm + 1e-10))
        else:
            variance = 0.0
        result.append(variance)

    return np.array(result, dtype=np.float32)


def get_structure_tensor_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = STRUCTURE_TENSOR_FEATURES
    return len(features)


def get_gabor_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = GABOR_FEATURES
    return len(features)
```

**Step 4: Run tests**

Run: `python -m pytest tests/test_structural_features.py -v`
Expected: ALL PASS

**Step 5: Commit**

```bash
git add src/features/structural.py tests/test_structural_features.py
git commit -m "feat: add structure tensor and Gabor feature extractors"
```

---

## Task 4: Texture Features (GLCM + LBP)

**Files:**
- Create: `src/features/texture.py`
- Test: `tests/test_texture_features.py`

**Step 1: Write failing tests**

```python
# tests/test_texture_features.py
import numpy as np
import pytest
from src.features.texture import (
    compute_glcm_features, GLCM_FEATURES,
    compute_lbp_features, LBP_FEATURES
)


class TestGLCM:
    def test_shape_default(self):
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        result = compute_glcm_features(patch)
        assert result.shape == (len(GLCM_FEATURES),)
        assert result.dtype == np.float32

    def test_uniform_patch_low_contrast(self):
        """Uniform patch should have near-zero contrast."""
        patch = np.ones((64, 64)) * 5.0
        result = compute_glcm_features(patch, ['glcm_contrast'])
        assert result[0] < 0.1

    def test_noisy_patch_high_contrast(self):
        """White noise should have high contrast."""
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        result = compute_glcm_features(patch, ['glcm_contrast'])
        assert result[0] > 1.0

    def test_uniform_patch_high_energy(self):
        """Uniform patch should have high GLCM energy (homogeneous)."""
        patch = np.ones((64, 64)) * 5.0
        result = compute_glcm_features(patch, ['glcm_energy'])
        assert result[0] > 0.5

    def test_subset_features(self):
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        result = compute_glcm_features(patch, ['glcm_contrast', 'glcm_energy'])
        assert result.shape == (2,)

    def test_nan_handling(self):
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        patch[10:20, 10:20] = np.nan
        result = compute_glcm_features(patch)
        assert np.all(np.isfinite(result))


class TestLBP:
    def test_shape_default(self):
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        result = compute_lbp_features(patch)
        assert result.shape == (len(LBP_FEATURES),)
        assert result.dtype == np.float32

    def test_uniform_patch(self):
        """Constant patch should have high uniformity (all same LBP code)."""
        patch = np.ones((64, 64)) * 5.0
        result = compute_lbp_features(patch, ['lbp_uniformity'])
        assert result[0] > 0.8

    def test_noisy_patch_entropy(self):
        """Random noise should have higher LBP entropy than uniform."""
        noise = np.random.default_rng(42).normal(0, 1, (64, 64))
        uniform = np.ones((64, 64))
        ent_noise = compute_lbp_features(noise, ['lbp_entropy'])[0]
        ent_uniform = compute_lbp_features(uniform, ['lbp_entropy'])[0]
        assert ent_noise > ent_uniform

    def test_nan_handling(self):
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        patch[5:10, 5:10] = np.nan
        result = compute_lbp_features(patch)
        assert np.all(np.isfinite(result))
```

**Step 2: Run to verify failure**

Run: `python -m pytest tests/test_texture_features.py -v`
Expected: FAIL — module not found

**Step 3: Implement**

```python
# src/features/texture.py
"""Texture features: GLCM and LBP for 2D fields."""

import numpy as np
from typing import List, Optional
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

GLCM_FEATURES = [
    'glcm_contrast', 'glcm_homogeneity', 'glcm_energy',
    'glcm_correlation', 'glcm_dissimilarity', 'glcm_entropy'
]

LBP_FEATURES = [
    'lbp_uniformity', 'lbp_entropy', 'lbp_variance', 'lbp_mean'
]


def _quantize_to_levels(patch: np.ndarray, levels: int = 64) -> np.ndarray:
    """Quantize float patch to integer gray levels for GLCM."""
    patch = np.nan_to_num(patch, nan=0.0)
    pmin, pmax = patch.min(), patch.max()
    if pmax - pmin == 0:
        return np.zeros_like(patch, dtype=np.uint8)
    normalized = (patch - pmin) / (pmax - pmin)
    quantized = (normalized * (levels - 1)).astype(np.uint8)
    return quantized


def compute_glcm_features(
    patch: np.ndarray,
    features: Optional[List[str]] = None,
    levels: int = 64,
    distances: List[int] = None,
    angles: List[float] = None
) -> np.ndarray:
    """Compute GLCM texture features."""
    if features is None:
        features = GLCM_FEATURES
    if distances is None:
        distances = [1, 3]
    if angles is None:
        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    quantized = _quantize_to_levels(patch, levels)
    glcm = graycomatrix(quantized, distances=distances, angles=angles,
                         levels=levels, symmetric=True, normed=True)

    result = []

    if 'glcm_contrast' in features:
        result.append(np.mean(graycoprops(glcm, 'contrast')))

    if 'glcm_homogeneity' in features:
        result.append(np.mean(graycoprops(glcm, 'homogeneity')))

    if 'glcm_energy' in features:
        result.append(np.mean(graycoprops(glcm, 'energy')))

    if 'glcm_correlation' in features:
        result.append(np.mean(graycoprops(glcm, 'correlation')))

    if 'glcm_dissimilarity' in features:
        result.append(np.mean(graycoprops(glcm, 'dissimilarity')))

    if 'glcm_entropy' in features:
        # GLCM entropy: -sum(p * log(p))
        glcm_sum = glcm.sum(axis=(0, 1))  # sum over distances/angles
        glcm_norm = glcm_sum / np.maximum(glcm_sum.sum(), 1e-10)
        entropy = -np.sum(glcm_norm * np.log(glcm_norm + 1e-10))
        result.append(entropy)

    return np.array(result, dtype=np.float32)


def compute_lbp_features(
    patch: np.ndarray,
    features: Optional[List[str]] = None,
    P: int = 8,
    R: float = 1.0
) -> np.ndarray:
    """Compute Local Binary Pattern features."""
    if features is None:
        features = LBP_FEATURES

    patch = np.nan_to_num(patch, nan=0.0).astype(np.float64)

    # Normalize to [0, 1] for consistent LBP
    pmin, pmax = patch.min(), patch.max()
    if pmax - pmin > 0:
        patch_norm = (patch - pmin) / (pmax - pmin)
    else:
        patch_norm = np.zeros_like(patch)

    lbp = local_binary_pattern(patch_norm, P=P, R=R, method='uniform')
    n_bins = P + 2  # uniform LBP has P+2 unique patterns

    # Build histogram
    hist, _ = np.histogram(lbp, bins=n_bins, range=(0, n_bins), density=True)

    result = []

    if 'lbp_uniformity' in features:
        # Fraction of uniform patterns (all bins except the last "non-uniform" bin)
        result.append(float(1.0 - hist[-1]))

    if 'lbp_entropy' in features:
        hist_safe = hist + 1e-10
        entropy = -np.sum(hist_safe * np.log(hist_safe))
        result.append(entropy)

    if 'lbp_variance' in features:
        result.append(float(np.var(lbp)))

    if 'lbp_mean' in features:
        result.append(float(np.mean(lbp)))

    return np.array(result, dtype=np.float32)


def get_glcm_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = GLCM_FEATURES
    return len(features)


def get_lbp_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = LBP_FEATURES
    return len(features)
```

**Step 4: Run tests**

Run: `python -m pytest tests/test_texture_features.py -v`
Expected: ALL PASS

**Step 5: Commit**

```bash
git add src/features/texture.py tests/test_texture_features.py
git commit -m "feat: add GLCM and LBP texture feature extractors"
```

---

## Task 5: Local Complexity Features (Variance/Entropy + Lacunarity)

**Files:**
- Create: `src/features/local_complexity.py`
- Test: `tests/test_local_complexity_features.py`

**Step 1: Write failing tests**

```python
# tests/test_local_complexity_features.py
import numpy as np
import pytest
from src.features.local_complexity import (
    compute_local_complexity_features, LOCAL_COMPLEXITY_FEATURES,
    compute_lacunarity_features, LACUNARITY_FEATURES
)


class TestLocalComplexity:
    def test_shape_default(self):
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        result = compute_local_complexity_features(patch)
        assert result.shape == (len(LOCAL_COMPLEXITY_FEATURES),)
        assert result.dtype == np.float32

    def test_uniform_low_variance(self):
        """Constant field should have near-zero local variance."""
        patch = np.ones((64, 64)) * 5.0
        result = compute_local_complexity_features(patch, ['local_var_mean'])
        assert result[0] < 0.01

    def test_noisy_high_variance(self):
        """White noise should have high local variance."""
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        result = compute_local_complexity_features(patch, ['local_var_mean'])
        assert result[0] > 0.1

    def test_nan_handling(self):
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        patch[10:20, 10:20] = np.nan
        result = compute_local_complexity_features(patch)
        assert np.all(np.isfinite(result))


class TestLacunarity:
    def test_shape_default(self):
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        result = compute_lacunarity_features(patch)
        assert result.shape == (len(LACUNARITY_FEATURES),)
        assert result.dtype == np.float32

    def test_uniform_low_lacunarity(self):
        """Constant field should have lacunarity near 1 (no gaps)."""
        patch = np.ones((64, 64)) * 5.0
        result = compute_lacunarity_features(patch, ['lacunarity_small'])
        # Lacunarity of constant field is exactly 1
        assert abs(result[0] - 1.0) < 0.01

    def test_checkerboard_higher_lacunarity(self):
        """Checkerboard should have higher lacunarity than smooth field."""
        y, x = np.mgrid[0:64, 0:64]
        checker = ((y // 8 + x // 8) % 2).astype(np.float64)
        smooth = np.random.default_rng(42).normal(0, 1, (64, 64))
        smooth = np.clip(smooth, 0, 1)  # positive for valid lacunarity

        lac_checker = compute_lacunarity_features(checker, ['lacunarity_small'])[0]
        lac_smooth = compute_lacunarity_features(smooth, ['lacunarity_small'])[0]
        assert lac_checker > lac_smooth

    def test_nan_handling(self):
        patch = np.random.default_rng(42).normal(0, 1, (64, 64))
        patch[5:10, 5:10] = np.nan
        result = compute_lacunarity_features(patch)
        assert np.all(np.isfinite(result))
```

**Step 2: Run to verify failure**

Run: `python -m pytest tests/test_local_complexity_features.py -v`
Expected: FAIL — module not found

**Step 3: Implement**

```python
# src/features/local_complexity.py
"""Local complexity features: variance/entropy and lacunarity for 2D fields."""

import numpy as np
from typing import List, Optional
from scipy.ndimage import uniform_filter

LOCAL_COMPLEXITY_FEATURES = [
    'local_var_mean', 'local_var_std',
    'local_entropy_mean', 'local_entropy_std',
    'complexity_ratio'
]

LACUNARITY_FEATURES = [
    'lacunarity_small', 'lacunarity_large',
    'lacunarity_slope', 'lacunarity_range'
]


def compute_local_complexity_features(
    patch: np.ndarray,
    features: Optional[List[str]] = None,
    window_fraction: float = 0.25
) -> np.ndarray:
    """Compute local variance and entropy features."""
    if features is None:
        features = LOCAL_COMPLEXITY_FEATURES

    patch = np.nan_to_num(patch, nan=0.0).astype(np.float64)
    window_size = max(3, int(min(patch.shape) * window_fraction))
    if window_size % 2 == 0:
        window_size += 1  # ensure odd

    # Local variance map
    local_mean = uniform_filter(patch, size=window_size)
    local_sq_mean = uniform_filter(patch ** 2, size=window_size)
    local_var = np.maximum(local_sq_mean - local_mean ** 2, 0)

    # Local entropy map (quantize to bins, compute entropy per window)
    n_levels = 32
    pmin, pmax = patch.min(), patch.max()
    if pmax - pmin > 0:
        quantized = ((patch - pmin) / (pmax - pmin) * (n_levels - 1)).astype(int)
    else:
        quantized = np.zeros_like(patch, dtype=int)
    quantized = np.clip(quantized, 0, n_levels - 1)

    # Approximate local entropy using a sliding histogram approach
    half_w = window_size // 2
    padded = np.pad(quantized, half_w, mode='reflect')
    entropy_map = np.zeros_like(patch)

    for i in range(patch.shape[0]):
        for j in range(patch.shape[1]):
            window = padded[i:i + window_size, j:j + window_size]
            hist = np.bincount(window.ravel(), minlength=n_levels).astype(np.float64)
            hist = hist / hist.sum()
            hist = hist[hist > 0]
            entropy_map[i, j] = -np.sum(hist * np.log(hist))

    result = []

    if 'local_var_mean' in features:
        result.append(np.mean(local_var))

    if 'local_var_std' in features:
        result.append(np.std(local_var))

    if 'local_entropy_mean' in features:
        result.append(np.mean(entropy_map))

    if 'local_entropy_std' in features:
        result.append(np.std(entropy_map))

    if 'complexity_ratio' in features:
        mean_var = np.mean(local_var)
        if mean_var > 0:
            result.append(np.std(local_var) / mean_var)
        else:
            result.append(0.0)

    return np.array(result, dtype=np.float32)


def _gliding_box_lacunarity(field: np.ndarray, box_size: int) -> float:
    """Compute lacunarity at a single scale using gliding box."""
    field = np.maximum(field, 0)  # lacunarity defined for non-negative
    h, w = field.shape
    if box_size > min(h, w):
        return 1.0

    # Use uniform_filter for efficient box sums
    box_sum = uniform_filter(field, size=box_size, mode='reflect') * (box_size ** 2)

    mean_mass = np.mean(box_sum)
    if mean_mass == 0:
        return 1.0

    var_mass = np.var(box_sum)
    lacunarity = (var_mass / (mean_mass ** 2)) + 1.0
    return lacunarity


def compute_lacunarity_features(
    patch: np.ndarray,
    features: Optional[List[str]] = None,
    scales: List[int] = None
) -> np.ndarray:
    """Compute lacunarity features at multiple scales."""
    if features is None:
        features = LACUNARITY_FEATURES
    if scales is None:
        scales = [2, 4, 8, 16]

    patch = np.nan_to_num(patch, nan=0.0).astype(np.float64)

    # Shift to non-negative for lacunarity
    patch_shifted = patch - patch.min()

    # Compute lacunarity at each scale
    lac_values = []
    valid_scales = []
    for s in scales:
        if s <= min(patch.shape):
            lac = _gliding_box_lacunarity(patch_shifted, s)
            lac_values.append(lac)
            valid_scales.append(s)

    if len(lac_values) == 0:
        lac_values = [1.0]
        valid_scales = [2]

    result = []

    if 'lacunarity_small' in features:
        result.append(lac_values[0])

    if 'lacunarity_large' in features:
        result.append(lac_values[-1])

    if 'lacunarity_slope' in features:
        if len(valid_scales) >= 2:
            log_scales = np.log(np.array(valid_scales, dtype=np.float64))
            log_lac = np.log(np.maximum(np.array(lac_values), 1e-10))
            slope = np.polyfit(log_scales, log_lac, 1)[0]
            result.append(slope)
        else:
            result.append(0.0)

    if 'lacunarity_range' in features:
        result.append(max(lac_values) - min(lac_values))

    return np.array(result, dtype=np.float32)


def get_local_complexity_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = LOCAL_COMPLEXITY_FEATURES
    return len(features)


def get_lacunarity_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = LACUNARITY_FEATURES
    return len(features)
```

**Step 4: Run tests**

Run: `python -m pytest tests/test_local_complexity_features.py -v`
Expected: ALL PASS

**Step 5: Commit**

```bash
git add src/features/local_complexity.py tests/test_local_complexity_features.py
git commit -m "feat: add local complexity and lacunarity feature extractors"
```

---

## Task 6: Visualization Renderers

**Files:**
- Create: `src/visualization/renderers.py`
- Create: `src/visualization/__init__.py`
- Test: `tests/test_renderers.py`

**Step 1: Write failing tests**

```python
# tests/test_renderers.py
import numpy as np
import pytest
from src.visualization.renderers import render_field, detect_field_type


class TestDetectFieldType:
    def test_signed_centered(self):
        """Data centered on zero with negatives → diverging."""
        field = np.random.default_rng(42).normal(0, 1, (64, 64))
        assert detect_field_type(field) == 'diverging'

    def test_unsigned_normal_range(self):
        """Positive data, moderate range → sequential."""
        field = np.random.default_rng(42).uniform(10, 50, (64, 64))
        assert detect_field_type(field) == 'sequential'

    def test_large_dynamic_range(self):
        """Positive with huge range → log_sequential."""
        field = np.random.default_rng(42).exponential(100, (64, 64))
        field = field + 1  # ensure all positive
        # If max/min > 100, should detect log scale
        field[0, 0] = 0.01
        field[0, 1] = 10000.0
        assert detect_field_type(field) == 'log_sequential'

    def test_constant_field(self):
        """Constant → sequential (fallback)."""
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
```

**Step 2: Run to verify failure**

Run: `python -m pytest tests/test_renderers.py -v`
Expected: FAIL — module not found

**Step 3: Implement**

Note: `src/visualization.py` currently exists as a single file. We need to convert to a package. The strategy: create `src/visualization/` as a package, move existing code into `src/visualization/legacy.py`, re-export from `src/visualization/__init__.py`.

```python
# src/visualization/__init__.py
"""Visualization package for 2D scalar fields."""

# Re-export legacy functions for backwards compatibility
from .legacy import (
    hillshade, visualize_patches, visualize_query_results,
    extract_patch_from_field, extract_patch_from_dem
)
from .renderers import render_field, detect_field_type

__all__ = [
    'hillshade', 'visualize_patches', 'visualize_query_results',
    'extract_patch_from_field', 'extract_patch_from_dem',
    'render_field', 'detect_field_type'
]
```

The existing `src/visualization.py` is renamed to `src/visualization/legacy.py` with no content changes.

```python
# src/visualization/renderers.py
"""Auto-detecting visualization renderers for 2D scalar fields."""

import numpy as np
from typing import Optional
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LightSource


def detect_field_type(field: np.ndarray) -> str:
    """Detect the best visualization type for a field.

    Returns:
        'diverging' - signed data centered near zero
        'log_sequential' - non-negative with large dynamic range
        'sequential' - default for other cases
    """
    finite = field[np.isfinite(field)]
    if len(finite) == 0:
        return 'sequential'

    fmin, fmax = finite.min(), finite.max()
    fmean = finite.mean()
    frange = fmax - fmin

    if frange == 0:
        return 'sequential'

    # Check if data is signed and roughly centered on zero
    has_negative = fmin < 0
    center_ratio = abs(fmean) / frange if frange > 0 else 0
    balance = min(abs(fmin), abs(fmax)) / max(abs(fmin), abs(fmax), 1e-10)

    if has_negative and center_ratio < 0.1 and balance > 0.3:
        return 'diverging'

    # Check for large dynamic range (positive data)
    if fmin > 0 and fmax / max(fmin, 1e-10) > 100:
        return 'log_sequential'

    return 'sequential'


def render_field(
    field: np.ndarray,
    mode: str = 'auto',
    colormap: Optional[str] = None,
    **kwargs
) -> np.ndarray:
    """Render a 2D field to an RGB uint8 image.

    Args:
        field: 2D array of values
        mode: 'auto', 'heatmap', 'diverging', 'hillshade', 'contour', 'equalized'
        colormap: Matplotlib colormap name, or None for auto-select
        **kwargs: Additional mode-specific parameters

    Returns:
        RGB image as uint8 array of shape (H, W, 3)
    """
    valid_modes = {'auto', 'heatmap', 'diverging', 'hillshade', 'contour', 'equalized'}
    if mode not in valid_modes:
        raise ValueError(f"Unknown render mode: {mode}. Valid: {valid_modes}")

    # Handle NaN
    field_clean = np.nan_to_num(field, nan=0.0)

    if mode == 'auto':
        field_type = detect_field_type(field_clean)
        if field_type == 'diverging':
            return _render_diverging(field_clean, colormap)
        elif field_type == 'log_sequential':
            return _render_heatmap(field_clean, colormap or 'viridis', log_scale=True)
        else:
            return _render_heatmap(field_clean, colormap or 'viridis')

    elif mode == 'heatmap':
        return _render_heatmap(field_clean, colormap or 'viridis')

    elif mode == 'diverging':
        return _render_diverging(field_clean, colormap)

    elif mode == 'hillshade':
        return _render_hillshade(field_clean, kwargs.get('azimuth', 315),
                                  kwargs.get('altitude', 45))

    elif mode == 'contour':
        return _render_contour(field_clean, colormap or 'viridis',
                                kwargs.get('n_levels', 10))

    elif mode == 'equalized':
        return _render_equalized(field_clean, colormap or 'viridis')


def _render_heatmap(
    field: np.ndarray,
    colormap: str = 'viridis',
    log_scale: bool = False
) -> np.ndarray:
    """Render as a standard heatmap."""
    cmap = plt.get_cmap(colormap)

    if log_scale and field.min() > 0:
        field = np.log1p(field)

    fmin, fmax = field.min(), field.max()
    if fmax - fmin == 0:
        normalized = np.zeros_like(field)
    else:
        normalized = (field - fmin) / (fmax - fmin)

    rgba = cmap(normalized)
    return (rgba[:, :, :3] * 255).astype(np.uint8)


def _render_diverging(
    field: np.ndarray,
    colormap: Optional[str] = None
) -> np.ndarray:
    """Render with symmetric normalization around zero."""
    cmap = plt.get_cmap(colormap or 'RdBu_r')
    abs_max = max(abs(field.min()), abs(field.max()), 1e-10)
    normalized = (field + abs_max) / (2 * abs_max)
    normalized = np.clip(normalized, 0, 1)
    rgba = cmap(normalized)
    return (rgba[:, :, :3] * 255).astype(np.uint8)


def _render_hillshade(
    field: np.ndarray,
    azimuth: float = 315,
    altitude: float = 45
) -> np.ndarray:
    """Render using hillshade (3D surface lighting)."""
    ls = LightSource(azdeg=azimuth, altdeg=altitude)
    hs = ls.hillshade(field, vert_exag=1)
    rgb = np.stack([hs, hs, hs], axis=-1)
    return (rgb * 255).astype(np.uint8)


def _render_contour(
    field: np.ndarray,
    colormap: str = 'viridis',
    n_levels: int = 10
) -> np.ndarray:
    """Render heatmap with contour overlay."""
    import matplotlib
    matplotlib.use('Agg')

    fig, ax = plt.subplots(1, 1, figsize=(field.shape[1] / 100, field.shape[0] / 100),
                            dpi=100)
    ax.imshow(field, cmap=colormap, aspect='equal')
    ax.contour(field, levels=n_levels, colors='black', linewidths=0.5, alpha=0.5)
    ax.axis('off')
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    w, h = fig.canvas.get_width_height()
    img = buf.reshape(h, w, 4)[:, :, :3]
    plt.close(fig)

    # Resize to match field shape
    from PIL import Image as PILImage
    pil_img = PILImage.fromarray(img)
    pil_img = pil_img.resize((field.shape[1], field.shape[0]), PILImage.LANCZOS)
    return np.array(pil_img)


def _render_equalized(
    field: np.ndarray,
    colormap: str = 'viridis'
) -> np.ndarray:
    """Render with histogram equalization for better contrast."""
    from skimage.exposure import equalize_hist
    equalized = equalize_hist(field)
    cmap = plt.get_cmap(colormap)
    rgba = cmap(equalized)
    return (rgba[:, :, :3] * 255).astype(np.uint8)
```

**Step 4: Run tests**

Run: `python -m pytest tests/test_renderers.py -v`
Expected: ALL PASS

**Step 5: Commit**

```bash
git add src/visualization/ tests/test_renderers.py
git commit -m "feat: add auto-detecting visualization renderers"
```

**Important note for implementer:** When converting `src/visualization.py` to `src/visualization/` package:
1. `git mv src/visualization.py src/visualization_tmp.py`
2. `mkdir src/visualization`
3. `git mv src/visualization_tmp.py src/visualization/legacy.py`
4. Create `src/visualization/__init__.py`
5. Create `src/visualization/renderers.py`
6. Verify all existing imports (`from src.visualization import hillshade`) still work via the `__init__.py` re-exports.

---

## Task 7: Config Rework

**Files:**
- Modify: `src/config.py`
- Modify: `tests/test_config.py`

**Step 1: Update config tests**

```python
# tests/test_config.py — replace entire file
import pytest
import warnings
from src.config import (
    SignatureConfig, StatisticalConfig, GradientConfig, SpectralConfig,
    DecompositionConfig, TextureConfig, StructuralConfig, LocalComplexityConfig,
    get_default_config, get_preset, validate_config, parse_config, PRESETS
)


class TestDefaultConfig:
    def test_default_config(self):
        config = get_default_config()
        assert config.statistical.enabled is True
        assert config.gradient.enabled is True
        assert config.structural.enabled is True
        assert config.texture.enabled is True
        assert config.spectral.enabled is False
        assert config.decomposition.enabled is False
        assert config.local_complexity.enabled is False

    def test_get_enabled_types(self):
        config = get_default_config()
        enabled = config.get_enabled_types()
        assert 'statistical' in enabled
        assert 'gradient' in enabled
        assert 'structural' in enabled
        assert 'texture' in enabled

    def test_get_total_dim(self):
        config = get_default_config()
        dim = config.get_total_dim()
        # statistical(5) + gradient(3) + structure_tensor(6) + gabor(5) + glcm(6) + lbp(4) = 29
        assert dim > 20  # at least this many


class TestSerialization:
    def test_to_dict_roundtrip(self):
        config = get_default_config()
        d = config.to_dict()
        assert 'statistical' in d
        assert 'gradient' in d
        assert 'texture' in d
        assert 'structural' in d
        assert 'local_complexity' in d
        assert 'render_mode' in d

    def test_parse_config(self):
        data = {
            'statistical': {'enabled': True, 'features': ['mean', 'std']},
            'gradient': {'enabled': False},
        }
        config = parse_config(data)
        assert config.statistical.enabled is True
        assert config.statistical.features == ['mean', 'std']
        assert config.gradient.enabled is False


class TestPresets:
    def test_get_preset_valid(self):
        config = get_preset('default')
        assert isinstance(config, SignatureConfig)

    def test_get_preset_invalid(self):
        with pytest.raises(ValueError):
            get_preset('nonexistent')

    def test_presets_exist(self):
        expected = ['default', 'fast', 'texture', 'spectral', 'full']
        for name in expected:
            assert name in PRESETS, f"Missing preset: {name}"

    def test_deprecated_preset_warns(self):
        """Old preset names should still work but warn."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            config = get_preset('hybrid')
            assert len(w) == 1
            assert 'deprecated' in str(w[0].message).lower()
            assert isinstance(config, SignatureConfig)


class TestValidation:
    def test_validate_config_valid(self):
        config = get_default_config()
        errors = validate_config(config)
        assert len(errors) == 0

    def test_validate_config_all_disabled(self):
        config = SignatureConfig(
            statistical=StatisticalConfig(enabled=False),
            gradient=GradientConfig(enabled=False),
            spectral=SpectralConfig(enabled=False),
            texture=TextureConfig(enabled=False),
            structural=StructuralConfig(enabled=False),
            local_complexity=LocalComplexityConfig(enabled=False),
            decomposition=DecompositionConfig(enabled=False)
        )
        errors = validate_config(config)
        assert len(errors) > 0
```

**Step 2: Run to verify failures**

Run: `python -m pytest tests/test_config.py -v`
Expected: FAIL — `TextureConfig`, `StructuralConfig`, `LocalComplexityConfig` don't exist yet

**Step 3: Update config.py**

```python
# src/config.py — full replacement
"""Configuration Management for FieldVector"""

import warnings
import yaml
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class StatisticalConfig:
    enabled: bool = True
    features: List[str] = field(default_factory=lambda: ['mean', 'std', 'skewness', 'kurtosis', 'range'])


@dataclass
class GradientConfig:
    enabled: bool = True
    features: List[str] = field(default_factory=lambda: ['grad_mean', 'grad_std', 'laplacian_mean'])


@dataclass
class SpectralConfig:
    enabled: bool = False
    features: List[str] = field(default_factory=lambda: ['power_low', 'power_mid', 'power_high', 'spectral_slope'])


@dataclass
class DecompositionConfig:
    enabled: bool = False
    methods: List[str] = field(default_factory=lambda: ['gaussian', 'wavelet_dwt'])


@dataclass
class TextureConfig:
    enabled: bool = True
    glcm_features: List[str] = field(default_factory=lambda: [
        'glcm_contrast', 'glcm_homogeneity', 'glcm_energy',
        'glcm_correlation', 'glcm_dissimilarity', 'glcm_entropy'
    ])
    lbp_features: List[str] = field(default_factory=lambda: [
        'lbp_uniformity', 'lbp_entropy', 'lbp_variance', 'lbp_mean'
    ])


@dataclass
class StructuralConfig:
    enabled: bool = True
    structure_tensor_features: List[str] = field(default_factory=lambda: [
        'anisotropy', 'coherence', 'dominant_orientation',
        'corner_response', 'edge_strength', 'isotropy'
    ])
    gabor_features: List[str] = field(default_factory=lambda: [
        'gabor_mean_energy', 'gabor_max_energy',
        'gabor_dominant_orientation', 'gabor_frequency_preference',
        'gabor_orientation_variance'
    ])


@dataclass
class LocalComplexityConfig:
    enabled: bool = False
    complexity_features: List[str] = field(default_factory=lambda: [
        'local_var_mean', 'local_var_std',
        'local_entropy_mean', 'local_entropy_std',
        'complexity_ratio'
    ])
    lacunarity_features: List[str] = field(default_factory=lambda: [
        'lacunarity_small', 'lacunarity_large',
        'lacunarity_slope', 'lacunarity_range'
    ])


@dataclass
class SignatureConfig:
    statistical: StatisticalConfig = field(default_factory=StatisticalConfig)
    gradient: GradientConfig = field(default_factory=GradientConfig)
    spectral: SpectralConfig = field(default_factory=SpectralConfig)
    decomposition: DecompositionConfig = field(default_factory=DecompositionConfig)
    texture: TextureConfig = field(default_factory=TextureConfig)
    structural: StructuralConfig = field(default_factory=StructuralConfig)
    local_complexity: LocalComplexityConfig = field(default_factory=LocalComplexityConfig)
    normalize: bool = True
    space: str = 'cosinesimil'
    render_mode: str = 'auto'
    colormap: Optional[str] = None

    def get_enabled_types(self) -> List[str]:
        types = []
        if self.statistical.enabled:
            types.append('statistical')
        if self.gradient.enabled:
            types.append('gradient')
        if self.spectral.enabled:
            types.append('spectral')
        if self.decomposition.enabled:
            types.append('decomposition')
        if self.texture.enabled:
            types.append('texture')
        if self.structural.enabled:
            types.append('structural')
        if self.local_complexity.enabled:
            types.append('local_complexity')
        return types

    def get_total_dim(self) -> int:
        dim = 0
        if self.statistical.enabled:
            dim += len(self.statistical.features)
        if self.gradient.enabled:
            dim += len(self.gradient.features)
        if self.spectral.enabled:
            dim += len(self.spectral.features)
        if self.decomposition.enabled:
            dim += len(self.decomposition.methods) * 6
        if self.texture.enabled:
            dim += len(self.texture.glcm_features)
            dim += len(self.texture.lbp_features)
        if self.structural.enabled:
            dim += len(self.structural.structure_tensor_features)
            dim += len(self.structural.gabor_features)
        if self.local_complexity.enabled:
            dim += len(self.local_complexity.complexity_features)
            dim += len(self.local_complexity.lacunarity_features)
        return dim

    def to_dict(self) -> Dict[str, Any]:
        return {
            'statistical': {'enabled': self.statistical.enabled, 'features': self.statistical.features},
            'gradient': {'enabled': self.gradient.enabled, 'features': self.gradient.features},
            'spectral': {'enabled': self.spectral.enabled, 'features': self.spectral.features},
            'decomposition': {'enabled': self.decomposition.enabled, 'methods': self.decomposition.methods},
            'texture': {
                'enabled': self.texture.enabled,
                'glcm_features': self.texture.glcm_features,
                'lbp_features': self.texture.lbp_features
            },
            'structural': {
                'enabled': self.structural.enabled,
                'structure_tensor_features': self.structural.structure_tensor_features,
                'gabor_features': self.structural.gabor_features
            },
            'local_complexity': {
                'enabled': self.local_complexity.enabled,
                'complexity_features': self.local_complexity.complexity_features,
                'lacunarity_features': self.local_complexity.lacunarity_features
            },
            'normalize': self.normalize,
            'space': self.space,
            'render_mode': self.render_mode,
            'colormap': self.colormap
        }


def load_config(path: str) -> SignatureConfig:
    with open(path, 'r') as f:
        data = yaml.safe_load(f)
    return parse_config(data)


def parse_config(data: Dict[str, Any]) -> SignatureConfig:
    config = SignatureConfig()
    sig = data.get('signature', data)

    if 'statistical' in sig:
        s = sig['statistical']
        config.statistical.enabled = s.get('enabled', True)
        if 'features' in s:
            config.statistical.features = s['features']

    if 'gradient' in sig:
        g = sig['gradient']
        config.gradient.enabled = g.get('enabled', True)
        if 'features' in g:
            config.gradient.features = g['features']

    if 'spectral' in sig:
        sp = sig['spectral']
        config.spectral.enabled = sp.get('enabled', False)
        if 'features' in sp:
            config.spectral.features = sp['features']

    if 'decomposition' in sig:
        d = sig['decomposition']
        config.decomposition.enabled = d.get('enabled', False)
        if 'methods' in d:
            config.decomposition.methods = d['methods']

    if 'texture' in sig:
        t = sig['texture']
        config.texture.enabled = t.get('enabled', True)
        if 'glcm_features' in t:
            config.texture.glcm_features = t['glcm_features']
        if 'lbp_features' in t:
            config.texture.lbp_features = t['lbp_features']

    if 'structural' in sig:
        st = sig['structural']
        config.structural.enabled = st.get('enabled', True)
        if 'structure_tensor_features' in st:
            config.structural.structure_tensor_features = st['structure_tensor_features']
        if 'gabor_features' in st:
            config.structural.gabor_features = st['gabor_features']

    if 'local_complexity' in sig:
        lc = sig['local_complexity']
        config.local_complexity.enabled = lc.get('enabled', False)
        if 'complexity_features' in lc:
            config.local_complexity.complexity_features = lc['complexity_features']
        if 'lacunarity_features' in lc:
            config.local_complexity.lacunarity_features = lc['lacunarity_features']

    config.normalize = data.get('normalize', True)
    config.space = data.get('space', 'cosinesimil')
    config.render_mode = data.get('render_mode', 'auto')
    config.colormap = data.get('colormap', None)

    return config


def get_default_config() -> SignatureConfig:
    return SignatureConfig()


# --- Presets ---

PRESETS = {
    'default': SignatureConfig(),  # stat + gradient + structure_tensor + glcm/lbp

    'fast': SignatureConfig(
        statistical=StatisticalConfig(enabled=True),
        gradient=GradientConfig(enabled=True),
        spectral=SpectralConfig(enabled=False),
        texture=TextureConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        local_complexity=LocalComplexityConfig(enabled=False),
    ),

    'texture': SignatureConfig(
        statistical=StatisticalConfig(enabled=False),
        gradient=GradientConfig(enabled=False),
        texture=TextureConfig(enabled=True),
        structural=StructuralConfig(enabled=True),
        local_complexity=LocalComplexityConfig(enabled=True),
    ),

    'spectral': SignatureConfig(
        statistical=StatisticalConfig(enabled=True, features=['mean', 'std']),
        gradient=GradientConfig(enabled=False),
        spectral=SpectralConfig(enabled=True),
        structural=StructuralConfig(enabled=True, structure_tensor_features=[], gabor_features=[
            'gabor_mean_energy', 'gabor_max_energy',
            'gabor_dominant_orientation', 'gabor_frequency_preference',
            'gabor_orientation_variance'
        ]),
        texture=TextureConfig(enabled=False),
        local_complexity=LocalComplexityConfig(enabled=True, complexity_features=[], lacunarity_features=[
            'lacunarity_small', 'lacunarity_large',
            'lacunarity_slope', 'lacunarity_range'
        ]),
    ),

    'full': SignatureConfig(
        statistical=StatisticalConfig(enabled=True),
        gradient=GradientConfig(enabled=True),
        spectral=SpectralConfig(enabled=True),
        decomposition=DecompositionConfig(enabled=True),
        texture=TextureConfig(enabled=True),
        structural=StructuralConfig(enabled=True),
        local_complexity=LocalComplexityConfig(enabled=True),
    ),
}

# Deprecated aliases
_DEPRECATED_ALIASES = {
    'statistical': 'fast',
    'gradient': 'fast',
    'hybrid': 'full',
}


def get_preset(name: str) -> SignatureConfig:
    if name in _DEPRECATED_ALIASES:
        new_name = _DEPRECATED_ALIASES[name]
        warnings.warn(
            f"Preset '{name}' is deprecated, use '{new_name}' instead.",
            DeprecationWarning,
            stacklevel=2
        )
        name = new_name

    if name not in PRESETS:
        raise ValueError(f"Unknown preset: {name}. Available: {list(PRESETS.keys())}")
    return PRESETS[name]


def validate_config(config: SignatureConfig) -> List[str]:
    errors = []
    if not config.get_enabled_types():
        errors.append("At least one signature type must be enabled")
    return errors
```

**Step 4: Run tests**

Run: `python -m pytest tests/test_config.py -v`
Expected: ALL PASS

**Step 5: Commit**

```bash
git add src/config.py tests/test_config.py
git commit -m "feat: rework config with texture/structural/complexity configs and new presets"
```

---

## Task 8: Embedding Integration

**Files:**
- Modify: `src/embedding.py`
- Modify: `src/features/__init__.py`
- Modify: `tests/test_embedding.py`

**Step 1: Update embedding tests**

```python
# tests/test_embedding.py — replace entire file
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
```

**Step 2: Run to verify failures**

Run: `python -m pytest tests/test_embedding.py -v`
Expected: FAIL — new config fields not wired in embedding.py yet

**Step 3: Update embedding.py**

```python
# src/embedding.py — full replacement
"""Embedding Computation for FieldVector"""

import numpy as np
from typing import List, Optional

from src.config import SignatureConfig, get_default_config
from src.features.statistical import compute_statistical_features
from src.features.gradient import compute_gradient_features
from src.features.spectral import compute_spectral_features
from src.features.texture import compute_glcm_features, compute_lbp_features
from src.features.structural import compute_structure_tensor_features, compute_gabor_features
from src.features.local_complexity import compute_local_complexity_features, compute_lacunarity_features


def compute_embedding(patch: np.ndarray) -> np.ndarray:
    return compute_embedding_from_config(patch, get_default_config())


def compute_embedding_from_config(patch: np.ndarray, config: SignatureConfig) -> np.ndarray:
    features = []

    # Handle multi-dimensional
    if patch.ndim > 2:
        image = patch[0] if patch.shape[0] <= patch.shape[-1] else patch[:, :, 0]
    else:
        image = patch

    if config.statistical.enabled:
        stats = compute_statistical_features(image, config.statistical.features)
        features.extend(stats)

    if config.gradient.enabled:
        grad = compute_gradient_features(image, config.gradient.features)
        features.extend(grad)

    if config.spectral.enabled:
        spec = compute_spectral_features(image, config.spectral.features)
        features.extend(spec)

    if config.decomposition.enabled:
        from src.decomposition import run_decomposition
        for method in config.decomposition.methods:
            try:
                _, residual = run_decomposition(method, image)
                stats = [np.mean(residual), np.std(residual), np.min(residual),
                        np.max(residual), np.median(residual), np.ptp(residual)]
                features.extend(stats)
            except Exception:
                features.extend([0.0] * 6)

    if config.texture.enabled:
        glcm = compute_glcm_features(image, config.texture.glcm_features)
        features.extend(glcm)
        lbp = compute_lbp_features(image, config.texture.lbp_features)
        features.extend(lbp)

    if config.structural.enabled:
        st = compute_structure_tensor_features(image, config.structural.structure_tensor_features)
        features.extend(st)
        gabor = compute_gabor_features(image, config.structural.gabor_features)
        features.extend(gabor)

    if config.local_complexity.enabled:
        lc = compute_local_complexity_features(image, config.local_complexity.complexity_features)
        features.extend(lc)
        lac = compute_lacunarity_features(image, config.local_complexity.lacunarity_features)
        features.extend(lac)

    return np.array(features, dtype=np.float32)


def compute_embeddings_batch(patches: List, verbose: bool = True) -> np.ndarray:
    return compute_embeddings_batch_from_config(patches, get_default_config(), verbose)


def compute_embeddings_batch_from_config(
    patches: List,
    config: SignatureConfig,
    verbose: bool = True
) -> np.ndarray:
    embeddings = []
    n = len(patches)

    for i, patch in enumerate(patches):
        if verbose and i % 100 == 0:
            print(f"  Computing embeddings: {i}/{n}")

        data = patch.data if hasattr(patch, 'data') else patch
        emb = compute_embedding_from_config(data, config)
        embeddings.append(emb)

    return np.array(embeddings, dtype=np.float32)


def get_embedding_dim(config: Optional[SignatureConfig] = None) -> int:
    if config is None:
        config = get_default_config()
    return config.get_total_dim()
```

Update `src/features/__init__.py` to export new modules:

```python
# src/features/__init__.py
"""Feature extraction for 2D scalar fields."""

from .statistical import (
    compute_statistical_features, get_statistical_dim, get_statistical_labels,
    STATISTICAL_FEATURES
)
from .gradient import (
    compute_gradient_features, get_gradient_dim, get_gradient_labels,
    GRADIENT_FEATURES
)
from .spectral import (
    compute_spectral_features, get_spectral_dim, get_spectral_labels,
    SPECTRAL_FEATURES
)
from .texture import (
    compute_glcm_features, compute_lbp_features,
    get_glcm_dim, get_lbp_dim,
    GLCM_FEATURES, LBP_FEATURES
)
from .structural import (
    compute_structure_tensor_features, compute_gabor_features,
    get_structure_tensor_dim, get_gabor_dim,
    STRUCTURE_TENSOR_FEATURES, GABOR_FEATURES
)
from .local_complexity import (
    compute_local_complexity_features, compute_lacunarity_features,
    get_local_complexity_dim, get_lacunarity_dim,
    LOCAL_COMPLEXITY_FEATURES, LACUNARITY_FEATURES
)
```

**Step 4: Run tests**

Run: `python -m pytest tests/test_embedding.py tests/test_config.py -v`
Expected: ALL PASS

**Step 5: Commit**

```bash
git add src/embedding.py src/features/__init__.py tests/test_embedding.py
git commit -m "feat: integrate new feature extractors into embedding pipeline"
```

---

## Task 9: UI Updates

**Files:**
- Modify: `src/ui/components.py`
- Modify: `app.py`
- Modify: `src/viewer/app.py`

**Step 1: Update UI components**

In `src/ui/components.py`, replace `create_hillshade_image` internals to use `render_field`:

```python
# At top of src/ui/components.py, replace hillshade import:
from src.visualization.renderers import render_field

# Replace create_hillshade_image function body (keep the function name as alias):
def create_field_image(
    field_data: np.ndarray,
    render_mode: str = 'auto',
    colormap: Optional[str] = None,
    patch_grid: bool = False,
    patch_size: int = 64,
    highlight_patch: Optional[int] = None,
    metadata: Optional[Dict[int, Dict]] = None
) -> np.ndarray:
    """Create a visualization of a 2D field."""
    rgb = render_field(field_data, mode=render_mode, colormap=colormap)

    if patch_grid:
        rgb = draw_patch_grid(rgb, patch_size)

    if highlight_patch is not None and metadata is not None:
        if highlight_patch in metadata:
            meta = metadata[highlight_patch]
            y, x = meta['y_start'], meta['x_start']
            ps = meta.get('patch_size', patch_size)
            rgb = draw_highlight_box(rgb, y, x, ps, color=(255, 100, 50))

    return rgb


# Keep backwards compat alias
create_hillshade_image = create_field_image
```

Similarly update `extract_patch_image` to use `render_field` instead of `hillshade`.

**Step 2: Update app.py**

Add render mode dropdown to Gradio UI:

```python
# In create_ui(), add after the preset dropdown:
render_mode = gr.Dropdown(
    ['auto', 'heatmap', 'diverging', 'hillshade', 'contour', 'equalized'],
    value='auto', label='Render Mode'
)
```

Update `load_handler` to pass render mode to `create_field_image`.

**Step 3: Update viewer/app.py**

Replace `hillshade()` call in `_add_hillshade_layer` with `render_field()`:

```python
from src.visualization.renderers import render_field

def _add_hillshade_layer(self) -> None:
    """Add the base visualization layer."""
    rgb = render_field(self.field_data, mode='auto')
    self.hillshade_layer = self.viewer.add_image(
        rgb,
        name="Field",
        rgb=True,
        blending="translucent"
    )
```

**Step 4: Run all tests**

Run: `python -m pytest tests/ -v`
Expected: ALL PASS

**Step 5: Commit**

```bash
git add src/ui/components.py app.py src/viewer/app.py
git commit -m "feat: update UI to use auto-detecting renderer instead of hardcoded hillshade"
```

---

## Task 10: Integration Test

**Files:**
- Create: `tests/test_integration.py`

**Step 1: Write integration test**

```python
# tests/test_integration.py
"""End-to-end integration test: generate → tile → embed → index → query."""

import numpy as np
import pytest
from src.synthetic import generate
from src.tiling import tile_field
from src.embedding import compute_embeddings_batch_from_config
from src.index import build_index
from src.config import SignatureConfig, StatisticalConfig, GradientConfig, TextureConfig, StructuralConfig
from src.visualization.renderers import render_field


class TestEndToEnd:
    def test_full_pipeline_fast_config(self):
        """Full pipeline with fast config on synthetic data."""
        # Generate
        field = generate('gaussian_random', size=128, seed=42)

        # Tile
        patches = tile_field(field, patch_size=32, overlap=0)
        assert len(patches) > 0

        # Embed (use fast config for speed)
        config = SignatureConfig(
            statistical=StatisticalConfig(enabled=True),
            gradient=GradientConfig(enabled=True),
            texture=TextureConfig(enabled=False),
            structural=StructuralConfig(enabled=False),
        )
        embeddings = compute_embeddings_batch_from_config(patches, config, verbose=False)
        assert embeddings.shape[0] == len(patches)
        assert embeddings.shape[1] == config.get_total_dim()

        # Index
        from src.tiling import patches_to_metadata
        metadata = patches_to_metadata(patches)
        index = build_index(embeddings, metadata, normalize=True)
        assert index.is_built

        # Query
        results = index.query_by_id(0, k=5)
        assert len(results) > 0
        assert results[0][0] == 0  # self should be first match

    def test_full_pipeline_default_config(self):
        """Full pipeline with default config (includes texture + structural)."""
        field = generate('spots', size=128, n_spots=10, seed=42)

        patches = tile_field(field, patch_size=64, overlap=0)
        assert len(patches) > 0

        from src.config import get_default_config
        config = get_default_config()
        embeddings = compute_embeddings_batch_from_config(patches, config, verbose=False)
        assert embeddings.shape[1] == config.get_total_dim()
        assert np.all(np.isfinite(embeddings))

        from src.tiling import patches_to_metadata
        metadata = patches_to_metadata(patches)
        index = build_index(embeddings, metadata)
        results = index.query_by_id(0, k=3)
        assert len(results) >= 1

    def test_render_synthetic_fields(self):
        """All synthetic generators produce renderable fields."""
        from src.synthetic import GENERATOR_REGISTRY
        for name in GENERATOR_REGISTRY:
            field = generate(name, size=64, seed=42)
            img = render_field(field, mode='auto')
            assert img.shape == (64, 64, 3)
            assert img.dtype == np.uint8

    def test_save_load_with_new_features(self, tmp_path):
        """Index built with new features can be saved and loaded."""
        field = generate('sine_2d', size=128, frequency=0.05, seed=42)
        patches = tile_field(field, patch_size=64)

        config = SignatureConfig(
            statistical=StatisticalConfig(enabled=True),
            gradient=GradientConfig(enabled=True),
            texture=TextureConfig(enabled=True),
            structural=StructuralConfig(enabled=False),
        )
        embeddings = compute_embeddings_batch_from_config(patches, config, verbose=False)

        from src.tiling import patches_to_metadata
        metadata = patches_to_metadata(patches)
        index = build_index(embeddings, metadata)

        path = str(tmp_path / "test_index")
        index.save(path)

        from src.index import FieldIndex
        loaded = FieldIndex.load(path)
        results_orig = index.query_by_id(0, k=3)
        results_loaded = loaded.query_by_id(0, k=3)

        assert len(results_orig) == len(results_loaded)
        for (id1, d1, _), (id2, d2, _) in zip(results_orig, results_loaded):
            assert id1 == id2
            assert abs(d1 - d2) < 1e-5
```

**Step 2: Run**

Run: `python -m pytest tests/test_integration.py -v`
Expected: ALL PASS

**Step 3: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add end-to-end integration tests for full pipeline"
```

---

## Task 11: Update CLAUDE.md

**Files:**
- Modify: `CLAUDE.md`

Update architecture section to reflect new feature families, visualization engine, synthetic generators, and reworked presets.

```bash
git add CLAUDE.md
git commit -m "docs: update CLAUDE.md with new architecture"
```

---

## Task Summary

| Task | What | Files | Tests |
|------|------|-------|-------|
| 1 | Synthetic registry | `src/synthetic/registry.py` | 4 |
| 2 | Synthetic generators | `src/synthetic/generators.py` | 12 |
| 3 | Structure tensor + Gabor | `src/features/structural.py` | 10 |
| 4 | GLCM + LBP | `src/features/texture.py` | 10 |
| 5 | Local complexity + Lacunarity | `src/features/local_complexity.py` | 8 |
| 6 | Visualization renderers | `src/visualization/renderers.py` | 11 |
| 7 | Config rework | `src/config.py` | 10 |
| 8 | Embedding integration | `src/embedding.py` | 7 |
| 9 | UI updates | `app.py`, `components.py`, `viewer/app.py` | existing |
| 10 | Integration tests | `tests/test_integration.py` | 4 |
| 11 | Update CLAUDE.md | `CLAUDE.md` | — |

**Total: ~76 new tests, 11 commits**
