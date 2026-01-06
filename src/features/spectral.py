"""
Spectral Features for 2D Fields

FFT power spectrum analysis.
"""

import numpy as np
from typing import List, Optional, Tuple

SPECTRAL_FEATURES = ['power_low', 'power_mid', 'power_high',
                     'spectral_slope', 'peak_freq', 'spectral_entropy']


def compute_power_spectrum_2d(patch: np.ndarray, n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """Compute azimuthally-averaged 2D power spectrum."""
    patch = np.nan_to_num(patch, nan=0)
    
    fft2 = np.fft.fft2(patch)
    power2d = np.abs(np.fft.fftshift(fft2)) ** 2
    
    ny, nx = patch.shape
    ky = np.fft.fftshift(np.fft.fftfreq(ny))
    kx = np.fft.fftshift(np.fft.fftfreq(nx))
    kx_grid, ky_grid = np.meshgrid(kx, ky)
    k_mag = np.sqrt(kx_grid**2 + ky_grid**2)
    
    max_k = np.max(k_mag)
    k_bins = np.linspace(0, max_k, n_bins + 1)
    k_centers = (k_bins[:-1] + k_bins[1:]) / 2
    
    power = np.zeros(n_bins)
    for i in range(n_bins):
        mask = (k_mag >= k_bins[i]) & (k_mag < k_bins[i+1])
        if np.sum(mask) > 0:
            power[i] = np.mean(power2d[mask])
    
    return k_centers, power


def compute_spectral_features(
    patch: np.ndarray,
    features: Optional[List[str]] = None
) -> np.ndarray:
    """Compute spectral features for a 2D field patch."""
    if features is None:
        features = SPECTRAL_FEATURES
    
    k, power = compute_power_spectrum_2d(patch)
    power_safe = np.maximum(power, 1e-30)
    k_safe = np.maximum(k, 1e-10)
    
    result = []
    
    n = len(power)
    low_idx = n // 3
    high_idx = 2 * n // 3
    
    if 'power_low' in features:
        result.append(np.mean(power[:low_idx]) if low_idx > 0 else 0)
    
    if 'power_mid' in features:
        result.append(np.mean(power[low_idx:high_idx]) if high_idx > low_idx else 0)
    
    if 'power_high' in features:
        result.append(np.mean(power[high_idx:]) if high_idx < n else 0)
    
    if 'spectral_slope' in features:
        if len(k) > 2:
            log_k = np.log(k_safe[1:])
            log_p = np.log(power_safe[1:])
            slope = np.polyfit(log_k, log_p, 1)[0]
            result.append(slope)
        else:
            result.append(0)
    
    if 'peak_freq' in features:
        result.append(k[np.argmax(power)])
    
    if 'spectral_entropy' in features:
        norm_power = power_safe / np.sum(power_safe)
        entropy = -np.sum(norm_power * np.log(norm_power))
        result.append(entropy)
    
    return np.array(result, dtype=np.float32)


def get_spectral_dim(features: Optional[List[str]] = None) -> int:
    if features is None:
        features = SPECTRAL_FEATURES
    return len(features)


def get_spectral_labels(features: Optional[List[str]] = None) -> List[str]:
    if features is None:
        features = SPECTRAL_FEATURES
    return features.copy()

