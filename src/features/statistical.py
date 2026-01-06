"""
Statistical Features for 2D Fields

Moments and distribution statistics.
"""

import numpy as np
from typing import List, Optional
from scipy.stats import skew, kurtosis

STATISTICAL_FEATURES = ['mean', 'std', 'skewness', 'kurtosis', 
                        'min', 'max', 'range', 'median',
                        'p10', 'p90']


def compute_statistical_features(
    patch: np.ndarray,
    features: Optional[List[str]] = None
) -> np.ndarray:
    """
    Compute statistical features for a 2D field patch.
    """
    if features is None:
        features = STATISTICAL_FEATURES
    
    patch = np.nan_to_num(patch, nan=0)
    flat = patch.flatten()
    
    result = []
    
    if 'mean' in features:
        result.append(np.mean(flat))
    
    if 'std' in features:
        result.append(np.std(flat))
    
    if 'skewness' in features:
        result.append(skew(flat))
    
    if 'kurtosis' in features:
        result.append(kurtosis(flat))
    
    if 'min' in features:
        result.append(np.min(flat))
    
    if 'max' in features:
        result.append(np.max(flat))
    
    if 'range' in features:
        result.append(np.ptp(flat))
    
    if 'median' in features:
        result.append(np.median(flat))
    
    if 'p10' in features:
        result.append(np.percentile(flat, 10))
    
    if 'p90' in features:
        result.append(np.percentile(flat, 90))
    
    return np.array(result, dtype=np.float32)


def get_statistical_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = STATISTICAL_FEATURES
    return len(features)


def get_statistical_labels(features: Optional[List[str]] = None) -> List[str]:
    if features is None:
        features = STATISTICAL_FEATURES
    return features.copy()

