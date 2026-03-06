"""Auto-detecting visualization renderers for 2D scalar fields."""

import numpy as np
from typing import Optional
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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

    fmin, fmax = float(finite.min()), float(finite.max())
    fmean = float(finite.mean())
    frange = fmax - fmin

    if frange == 0:
        return 'sequential'

    # Check if data is signed and roughly centered on zero
    has_negative = fmin < 0
    center_ratio = abs(fmean) / frange if frange > 0 else 0
    abs_min, abs_max = abs(fmin), abs(fmax)
    balance = min(abs_min, abs_max) / max(abs_min, abs_max, 1e-10)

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
