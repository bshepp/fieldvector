"""
Local Complexity and Lacunarity Features for 2D Fields

Local variance, local entropy, and lacunarity at multiple scales.
"""

import numpy as np
from typing import List, Optional
from scipy.ndimage import uniform_filter


LOCAL_COMPLEXITY_FEATURES = [
    'local_var_mean',
    'local_var_std',
    'local_entropy_mean',
    'local_entropy_std',
    'complexity_ratio',
]

LACUNARITY_FEATURES = [
    'lacunarity_small',
    'lacunarity_large',
    'lacunarity_slope',
    'lacunarity_range',
]


def _ensure_odd(n: int) -> int:
    """Ensure n is odd."""
    return n if n % 2 == 1 else n + 1


def _compute_local_variance(patch: np.ndarray, window_size: int) -> np.ndarray:
    """Compute local variance using uniform_filter."""
    local_mean = uniform_filter(patch.astype(np.float64), size=window_size)
    local_sq_mean = uniform_filter((patch.astype(np.float64)) ** 2, size=window_size)
    local_var = local_sq_mean - local_mean ** 2
    # Clamp negative values from floating point errors
    local_var = np.maximum(local_var, 0.0)
    return local_var


def _compute_local_entropy(patch: np.ndarray, window_size: int, n_levels: int = 32) -> np.ndarray:
    """Compute local Shannon entropy using a sliding window with histogram."""
    # Quantize to n_levels
    pmin, pmax = patch.min(), patch.max()
    if pmax - pmin < 1e-12:
        return np.zeros_like(patch, dtype=np.float64)

    quantized = np.clip(
        ((patch - pmin) / (pmax - pmin) * (n_levels - 1)).astype(int),
        0, n_levels - 1
    )

    half_w = window_size // 2
    padded = np.pad(quantized, half_w, mode='reflect')
    entropy_map = np.zeros(patch.shape, dtype=np.float64)

    for i in range(patch.shape[0]):
        for j in range(patch.shape[1]):
            window = padded[i:i + window_size, j:j + window_size]
            counts = np.bincount(window.ravel(), minlength=n_levels)
            probs = counts / counts.sum()
            probs = probs[probs > 0]
            entropy_map[i, j] = -np.sum(probs * np.log2(probs))

    return entropy_map


def compute_local_complexity_features(
    patch: np.ndarray,
    features: Optional[List[str]] = None,
    window_fraction: float = 0.25,
) -> np.ndarray:
    """
    Compute local complexity features for a 2D field patch.
    """
    if features is None:
        features = LOCAL_COMPLEXITY_FEATURES

    patch = np.nan_to_num(patch, nan=0.0)

    window_size = max(3, int(min(patch.shape) * window_fraction))
    window_size = _ensure_odd(window_size)

    result = []

    # Compute local variance (needed for multiple features)
    need_var = any(f in features for f in ['local_var_mean', 'local_var_std', 'complexity_ratio'])
    local_var = _compute_local_variance(patch, window_size) if need_var else None

    # Compute local entropy (needed for multiple features)
    need_entropy = any(f in features for f in ['local_entropy_mean', 'local_entropy_std'])
    local_entropy = _compute_local_entropy(patch, window_size) if need_entropy else None

    if 'local_var_mean' in features:
        result.append(np.mean(local_var))

    if 'local_var_std' in features:
        result.append(np.std(local_var))

    if 'local_entropy_mean' in features:
        result.append(np.mean(local_entropy))

    if 'local_entropy_std' in features:
        result.append(np.std(local_entropy))

    if 'complexity_ratio' in features:
        mean_var = np.mean(local_var)
        if mean_var > 0:
            result.append(np.std(local_var) / mean_var)
        else:
            result.append(0.0)

    return np.array(result, dtype=np.float32)


def compute_lacunarity_features(
    patch: np.ndarray,
    features: Optional[List[str]] = None,
    scales: Optional[List[int]] = None,
) -> np.ndarray:
    """
    Compute lacunarity features for a 2D field patch.
    """
    if features is None:
        features = LACUNARITY_FEATURES
    if scales is None:
        scales = [2, 4, 8, 16]

    patch = np.nan_to_num(patch, nan=0.0).astype(np.float64)

    # Shift to non-negative
    patch = patch - patch.min()

    lacunarities = []
    valid_scales = []

    for box_size in scales:
        if box_size > min(patch.shape):
            continue

        box_sums = uniform_filter(patch, size=box_size) * (box_size ** 2)
        mean_bs = np.mean(box_sums)
        var_bs = np.var(box_sums)

        if mean_bs < 1e-12:
            # Constant (zero) field
            lac = 1.0
        else:
            lac = var_bs / (mean_bs ** 2) + 1.0

        lacunarities.append(lac)
        valid_scales.append(box_size)

    # Handle case where no scales are valid
    if len(lacunarities) == 0:
        lacunarities = [1.0]
        valid_scales = [scales[0]]

    result = []

    if 'lacunarity_small' in features:
        result.append(lacunarities[0])

    if 'lacunarity_large' in features:
        result.append(lacunarities[-1])

    if 'lacunarity_slope' in features:
        if len(lacunarities) >= 2:
            log_scales = np.log(np.array(valid_scales, dtype=np.float64))
            log_lac = np.log(np.array(lacunarities, dtype=np.float64))
            # Handle case where log(lac) might have issues (lac=1 -> log=0)
            coeffs = np.polyfit(log_scales, log_lac, 1)
            result.append(coeffs[0])
        else:
            result.append(0.0)

    if 'lacunarity_range' in features:
        result.append(max(lacunarities) - min(lacunarities))

    return np.array(result, dtype=np.float32)


def get_local_complexity_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = LOCAL_COMPLEXITY_FEATURES
    return len(features)


def get_lacunarity_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = LACUNARITY_FEATURES
    return len(features)
