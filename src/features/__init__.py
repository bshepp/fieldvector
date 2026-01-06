"""
Feature Extraction for 2D Scalar Fields

Statistical, gradient, and spectral features.
"""

from .statistical import (
    compute_statistical_features,
    STATISTICAL_FEATURES,
    get_statistical_dim,
    get_statistical_labels
)

from .gradient import (
    compute_gradient_features,
    GRADIENT_FEATURES,
    get_gradient_dim,
    get_gradient_labels
)

from .spectral import (
    compute_spectral_features,
    SPECTRAL_FEATURES,
    get_spectral_dim,
    get_spectral_labels
)

__all__ = [
    'compute_statistical_features', 'STATISTICAL_FEATURES',
    'get_statistical_dim', 'get_statistical_labels',
    'compute_gradient_features', 'GRADIENT_FEATURES',
    'get_gradient_dim', 'get_gradient_labels',
    'compute_spectral_features', 'SPECTRAL_FEATURES',
    'get_spectral_dim', 'get_spectral_labels'
]

