"""
Texture Features for 2D Fields

GLCM (Gray-Level Co-occurrence Matrix) and LBP (Local Binary Pattern) features.
"""

import numpy as np
from typing import List, Optional
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

GLCM_FEATURES = [
    'glcm_contrast',
    'glcm_homogeneity',
    'glcm_energy',
    'glcm_correlation',
    'glcm_dissimilarity',
    'glcm_entropy',
]

LBP_FEATURES = [
    'lbp_uniformity',
    'lbp_entropy',
    'lbp_variance',
    'lbp_mean',
]


def compute_glcm_features(
    patch: np.ndarray,
    features: Optional[List[str]] = None,
    levels: int = 64,
    distances: Optional[List[int]] = None,
    angles: Optional[List[float]] = None,
) -> np.ndarray:
    """
    Compute GLCM texture features for a 2D field patch.
    """
    if features is None:
        features = GLCM_FEATURES

    if distances is None:
        distances = [1, 3]

    if angles is None:
        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    patch = np.nan_to_num(patch, nan=0.0)

    # Quantize to integer levels
    pmin = patch.min()
    pmax = patch.max()
    if pmax - pmin == 0:
        quantized = np.zeros(patch.shape, dtype=np.uint8)
    else:
        normalized = (patch - pmin) / (pmax - pmin)
        quantized = (normalized * (levels - 1)).astype(np.uint8)

    glcm = graycomatrix(
        quantized, distances=distances, angles=angles,
        levels=levels, symmetric=True, normed=True,
    )

    # Property name mapping (feature name -> graycoprops property)
    prop_map = {
        'glcm_contrast': 'contrast',
        'glcm_homogeneity': 'homogeneity',
        'glcm_energy': 'energy',
        'glcm_correlation': 'correlation',
        'glcm_dissimilarity': 'dissimilarity',
    }

    result = []
    for feat in features:
        if feat in prop_map:
            vals = graycoprops(glcm, prop_map[feat])
            result.append(vals.mean())
        elif feat == 'glcm_entropy':
            # Compute entropy from the full GLCM matrix
            p = glcm.astype(np.float64)
            entropy = -np.sum(p * np.log(p + 1e-10))
            # Mean across distance/angle combinations
            n_combos = len(distances) * len(angles)
            result.append(entropy / n_combos)

    return np.array(result, dtype=np.float32)


def compute_lbp_features(
    patch: np.ndarray,
    features: Optional[List[str]] = None,
    P: int = 8,
    R: float = 1.0,
) -> np.ndarray:
    """
    Compute LBP texture features for a 2D field patch.
    """
    if features is None:
        features = LBP_FEATURES

    patch = np.nan_to_num(patch, nan=0.0)

    # Normalize patch to [0, 1]
    pmin = patch.min()
    pmax = patch.max()
    if pmax - pmin == 0:
        patch_norm = np.zeros(patch.shape, dtype=np.float64)
    else:
        patch_norm = (patch - pmin) / (pmax - pmin)

    lbp_image = local_binary_pattern(patch_norm, P, R, method='uniform')

    # Histogram with n_bins = P + 2 (uniform LBP)
    n_bins = P + 2
    hist, _ = np.histogram(lbp_image, bins=n_bins, range=(0, n_bins), density=True)

    result = []
    for feat in features:
        if feat == 'lbp_uniformity':
            # Fraction of uniform patterns: 1 - hist[-1]
            # hist[-1] is the non-uniform bin
            result.append(1.0 - hist[-1])
        elif feat == 'lbp_entropy':
            h = hist.copy()
            entropy = -np.sum(h * np.log(h + 1e-10))
            result.append(entropy)
        elif feat == 'lbp_variance':
            result.append(np.var(lbp_image))
        elif feat == 'lbp_mean':
            result.append(np.mean(lbp_image))

    return np.array(result, dtype=np.float32)


def get_glcm_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = GLCM_FEATURES
    return len(features)


def get_lbp_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = LBP_FEATURES
    return len(features)
