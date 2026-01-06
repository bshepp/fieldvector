"""
Gradient Features for 2D Fields

Spatial derivative and curvature analysis.
"""

import numpy as np
from typing import List, Optional
from scipy import ndimage

GRADIENT_FEATURES = ['grad_mean', 'grad_std', 'grad_max',
                     'laplacian_mean', 'laplacian_std',
                     'direction_entropy']


def compute_gradient_features(
    patch: np.ndarray,
    features: Optional[List[str]] = None
) -> np.ndarray:
    """
    Compute gradient features for a 2D field patch.
    """
    if features is None:
        features = GRADIENT_FEATURES
    
    patch = np.nan_to_num(patch, nan=0)
    
    # Compute gradients
    gy, gx = np.gradient(patch)
    grad_mag = np.sqrt(gx**2 + gy**2)
    grad_dir = np.arctan2(gy, gx)
    
    # Compute Laplacian
    laplacian = ndimage.laplace(patch)
    
    result = []
    
    if 'grad_mean' in features:
        result.append(np.mean(grad_mag))
    
    if 'grad_std' in features:
        result.append(np.std(grad_mag))
    
    if 'grad_max' in features:
        result.append(np.max(grad_mag))
    
    if 'laplacian_mean' in features:
        result.append(np.mean(laplacian))
    
    if 'laplacian_std' in features:
        result.append(np.std(laplacian))
    
    if 'direction_entropy' in features:
        # Entropy of gradient direction histogram
        hist, _ = np.histogram(grad_dir, bins=36, range=(-np.pi, np.pi), density=True)
        hist = hist + 1e-10  # Avoid log(0)
        entropy = -np.sum(hist * np.log(hist))
        result.append(entropy)
    
    return np.array(result, dtype=np.float32)


def get_gradient_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = GRADIENT_FEATURES
    return len(features)


def get_gradient_labels(features: Optional[List[str]] = None) -> List[str]:
    if features is None:
        features = GRADIENT_FEATURES
    return features.copy()

