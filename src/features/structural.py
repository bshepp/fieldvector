"""
Structural Features for 2D Fields

Structure tensor analysis and Gabor filter bank features.
"""

import numpy as np
from typing import List, Optional
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from skimage.filters import gabor_kernel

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
    """
    Compute structure tensor features for a 2D field patch.
    """
    if features is None:
        features = STRUCTURE_TENSOR_FEATURES

    patch = np.nan_to_num(patch.astype(np.float64), nan=0.0)

    # Compute gradients
    gy, gx = np.gradient(patch)

    # Smoothed outer products (structure tensor components)
    Jxx = gaussian_filter(gx * gx, sigma=sigma)
    Jxy = gaussian_filter(gx * gy, sigma=sigma)
    Jyy = gaussian_filter(gy * gy, sigma=sigma)

    # Eigenvalues at each pixel
    trace = Jxx + Jyy
    det = Jxx * Jyy - Jxy * Jxy
    discriminant = np.maximum(trace ** 2 - 4 * det, 0.0)
    sqrt_disc = np.sqrt(discriminant)

    lambda1 = (trace + sqrt_disc) / 2.0
    lambda2 = (trace - sqrt_disc) / 2.0

    result = []

    if 'anisotropy' in features:
        denom = np.maximum(lambda1 + lambda2, 1e-10)
        aniso = (lambda1 - lambda2) / denom
        result.append(np.mean(aniso))

    if 'coherence' in features:
        tr = np.maximum(trace, 1e-10)
        diff = lambda1 - lambda2
        coh = (diff / tr) ** 2
        result.append(np.mean(coh))

    if 'dominant_orientation' in features:
        # Per-pixel orientation
        angles = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
        # Circular mean
        sin_mean = np.mean(np.sin(2 * angles))
        cos_mean = np.mean(np.cos(2 * angles))
        dominant = 0.5 * np.arctan2(sin_mean, cos_mean)
        result.append(dominant)

    if 'corner_response' in features:
        # Harris corner response: det - k * trace^2
        harris = det - 0.04 * trace ** 2
        result.append(np.mean(harris))

    if 'edge_strength' in features:
        result.append(np.mean(lambda1))

    if 'isotropy' in features:
        l1 = np.maximum(lambda1, 1e-10)
        iso = lambda2 / l1
        result.append(np.mean(iso))

    out = np.array(result, dtype=np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def compute_gabor_features(
    patch: np.ndarray,
    features: Optional[List[str]] = None
) -> np.ndarray:
    """
    Compute Gabor filter bank features for a 2D field patch.
    """
    if features is None:
        features = GABOR_FEATURES

    patch = np.nan_to_num(patch.astype(np.float64), nan=0.0)

    # Normalize to zero mean, unit variance
    std = np.std(patch)
    if std < 1e-10:
        patch_norm = patch - np.mean(patch)
    else:
        patch_norm = (patch - np.mean(patch)) / std

    # Filter bank parameters
    orientations = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    frequencies = [0.05, 0.1, 0.2]
    n_orient = len(orientations)
    n_freq = len(frequencies)

    # Compute filter responses
    energies = np.zeros((n_orient, n_freq))
    for i, theta in enumerate(orientations):
        for j, freq in enumerate(frequencies):
            kernel = gabor_kernel(freq, theta=theta)
            response = fftconvolve(patch_norm, kernel, mode='same')
            energies[i, j] = np.mean(np.abs(response))

    result = []

    if 'gabor_mean_energy' in features:
        result.append(np.mean(energies))

    if 'gabor_max_energy' in features:
        result.append(np.max(energies))

    if 'gabor_dominant_orientation' in features:
        # Orientation with max mean energy across frequencies
        orient_energy = np.mean(energies, axis=1)
        dominant_idx = np.argmax(orient_energy)
        result.append(orientations[dominant_idx])

    if 'gabor_frequency_preference' in features:
        # Frequency with max mean energy across orientations
        freq_energy = np.mean(energies, axis=0)
        dominant_idx = np.argmax(freq_energy)
        result.append(frequencies[dominant_idx])

    if 'gabor_orientation_variance' in features:
        # Entropy of orientation energy distribution
        orient_energy = np.mean(energies, axis=1)
        total = np.sum(orient_energy)
        if total < 1e-10:
            result.append(0.0)
        else:
            probs = orient_energy / total
            probs = probs + 1e-10  # avoid log(0)
            entropy = -np.sum(probs * np.log(probs))
            result.append(entropy)

    out = np.array(result, dtype=np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def get_structure_tensor_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = STRUCTURE_TENSOR_FEATURES
    return len(features)


def get_gabor_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = GABOR_FEATURES
    return len(features)
