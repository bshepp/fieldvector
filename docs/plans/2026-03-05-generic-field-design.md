# Generic 2D Field Analysis — Design Document

**Goal:** Transform FieldVector from a terrain-biased tool into a genuinely generic 2D scalar field analysis and indexing system, usable across geoscience, remote sensing, microscopy, simulation, mathematics, and any domain that produces 2D numeric grids.

**Approach:** Layered refactor — add new modules independently, then rewire config/UI. No big-bang rewrite.

---

## Decisions

- **Scope:** Broadly scientific — any 2D scalar field, any domain
- **Decomposition:** Embedding fuel only; upsampling stays but unwired for now
- **Feature extractors:** All six new families (structure tensor, GLCM, LBP, Gabor, local variance/entropy, lacunarity) plus existing three (statistical, gradient, spectral)
- **Visualization:** Auto-detect with user override
- **Synthetic generators:** Registry-based, minimal initial set, extensible
- **Presets:** Reworked — new `default` is cross-domain, old names become deprecated aliases

---

## 1. New Feature Extractors

Six new families in `src/features/`, each following the existing pattern: function takes 2D patch + optional feature list, returns float32 array.

### `src/features/texture.py` — GLCM and LBP

**GLCM:** Quantize float patch to 64 gray levels. Compute GLCM at distances [1, 3] and angles [0, 45, 90, 135], average across angles. Features: `glcm_contrast`, `glcm_homogeneity`, `glcm_energy`, `glcm_correlation`, `glcm_dissimilarity`, `glcm_entropy`. Returns mean across distances.

**LBP:** Uniform LBP (P=8, R=1), normalized histogram (10 bins). Features: `lbp_uniformity`, `lbp_entropy`, `lbp_variance`, `lbp_mean`.

### `src/features/structural.py` — Structure Tensor and Gabor

**Structure tensor:** Gradient outer product, Gaussian smoothing (sigma=1), eigenvalue decomposition. Features: `anisotropy` ((λ1-λ2)/(λ1+λ2)), `coherence`, `dominant_orientation`, `corner_response` (Harris det/trace), `edge_strength` (λ1), `isotropy` (λ2/λ1).

**Gabor:** Filter bank — 4 orientations (0, 45, 90, 135) × 3 frequencies (0.05, 0.1, 0.2 cycles/pixel). Features: `gabor_mean_energy`, `gabor_max_energy`, `gabor_dominant_orientation`, `gabor_frequency_preference`, `gabor_orientation_variance`.

### `src/features/local_complexity.py` — Local Variance/Entropy and Lacunarity

**Local complexity:** Sliding window (size = patch_size//4). Features: `local_var_mean`, `local_var_std`, `local_entropy_mean`, `local_entropy_std`, `complexity_ratio`.

**Lacunarity:** Gliding-box algorithm at scales [2, 4, 8, 16]. Features: `lacunarity_small`, `lacunarity_large`, `lacunarity_slope`, `lacunarity_range`.

---

## 2. Visualization Engine

### `src/visualization/renderers.py`

Replace hardcoded hillshade with auto-detecting renderer.

**Auto-detection logic:**
1. Signed data (has negatives, roughly centered on zero) → diverging colormap (RdBu_r), symmetric around zero
2. Non-negative with large dynamic range (max/min > 100) → log-scaled sequential (viridis)
3. Otherwise → linear sequential (viridis)

**Render modes:**

| Mode | Use case | Implementation |
|------|----------|----------------|
| `auto` | Default | Data property analysis → best mode |
| `heatmap` | Standard scalar | Normalize [0,1], apply colormap |
| `diverging` | Signed/residual data | Symmetric norm, RdBu_r |
| `hillshade` | Surface/elevation data | Existing LightSource code |
| `contour` | Isolines | Contour overlay on heatmap |
| `equalized` | Poor contrast data | Histogram equalization then colormap |

**Key function:** `render_field(field, mode='auto', colormap=None, **kwargs) -> np.ndarray`

Existing `hillshade()` stays as public API, becomes one mode among several.

---

## 3. Synthetic Field Generators

### `src/synthetic/` — registry-based

Same decorator pattern as decomposition. Each generator returns `np.ndarray`, accepts `size` and `seed`.

**Initial set:**

| Generator | Output | Tests |
|-----------|--------|-------|
| `gaussian_random` | Spatially correlated noise | Spectral, lacunarity |
| `perlin` | Multi-octave simplex noise | Scale features |
| `gradient` | Linear ramp | Gradient, anisotropy |
| `sine_2d` | 2D sinusoid | Spectral, Gabor |
| `spots` | Gaussian blobs on flat bg | GLCM, structure tensor |
| `step_edge` | Sharp boundary | Edge detection, LBP |
| `checkerboard` | Regular grid | Texture, lacunarity |
| `white_noise` | Uncorrelated random | Baseline null case |

---

## 4. Config Rework

### New config dataclasses

```python
@dataclass
class TextureConfig:          # GLCM + LBP
    enabled: bool = False
    features: List[str] = [...]

@dataclass
class StructuralConfig:       # Structure tensor + Gabor
    enabled: bool = False
    features: List[str] = [...]

@dataclass
class LocalComplexityConfig:  # Local variance/entropy + lacunarity
    enabled: bool = False
    features: List[str] = [...]
```

### Visualization fields on SignatureConfig

```python
render_mode: str = 'auto'
colormap: Optional[str] = None
```

### Reworked presets

| Preset | Enabled | Purpose |
|--------|---------|---------|
| `default` | statistical + gradient + structure_tensor + glcm | Cross-domain baseline (~20-25 dim) |
| `fast` | statistical + gradient | Quick, cheap (8 dim) |
| `texture` | glcm + lbp + gabor + local_complexity + lacunarity | Texture-focused |
| `spectral` | spectral + gabor + lacunarity | Frequency-domain |
| `full` | Everything | Maximum discrimination |

Old names (`statistical`, `gradient`, `hybrid`) become aliases with deprecation warning.

---

## 5. Integration

### Embedding (`src/embedding.py`)
Three new blocks in `compute_embedding_from_config()` for texture, structural, local_complexity. Same pattern as existing blocks.

### UI
- `create_hillshade_image()` → `create_field_image()` using `render_field()`. Alias kept.
- Gradio: render mode dropdown, default `auto`.
- Napari: base layer uses `render_field()`.

### Tests
- One test file per new feature extractor, using synthetic generators as input
- Known-answer tests (gradient generator → correct angle detection)
- Renderer auto-detect tests (signed → diverging, unsigned → sequential)
- Integration test: synthetic → tile → embed → index → query

### Dependencies
No new external deps. scikit-image (already present) covers GLCM, LBP, Gabor.

---

## File Summary

| Action | Path |
|--------|------|
| Create | `src/features/texture.py` |
| Create | `src/features/structural.py` |
| Create | `src/features/local_complexity.py` |
| Create | `src/visualization/renderers.py` |
| Create | `src/synthetic/__init__.py` |
| Create | `src/synthetic/registry.py` |
| Create | `src/synthetic/generators.py` |
| Create | `tests/test_texture_features.py` |
| Create | `tests/test_structural_features.py` |
| Create | `tests/test_local_complexity_features.py` |
| Create | `tests/test_renderers.py` |
| Create | `tests/test_synthetic.py` |
| Create | `tests/test_integration.py` |
| Modify | `src/config.py` |
| Modify | `src/embedding.py` |
| Modify | `src/features/__init__.py` |
| Modify | `src/visualization.py` |
| Modify | `src/ui/components.py` |
| Modify | `app.py` |
| Modify | `src/viewer/app.py` |
| Modify | `pyproject.toml` |
