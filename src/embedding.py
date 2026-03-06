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
