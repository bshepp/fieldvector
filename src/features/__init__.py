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
