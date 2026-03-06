# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FieldVector converts 2D scalar fields (temperature, pressure, density, etc.) into searchable vector embeddings using statistical, gradient, spectral, texture, and structural features, indexed with HNSW (nmslib) for O(log N) similarity queries. Domain-agnostic — works for geoscience, remote sensing, microscopy, simulation, mathematics, or any 2D numeric grid.

## Commands

```bash
# Install dependencies
pip install -e ".[dev]"

# Build an index from a 2D field
python cli.py build field.npy --patch-size 64 --config default --output field.idx

# Query similar patches
python cli.py query field.idx --patch 42 --k 10

# Index info
python cli.py info field.idx

# Launch Gradio web UI
python app.py

# Launch napari desktop viewer
python viewer.py path/to/field.npy path/to/index.idx
```

```bash
# Run tests
pytest tests/ -v

# Run a single test file
pytest tests/test_embedding.py -v

# Run a single test
pytest tests/test_embedding.py::TestComputeEmbedding::test_default_shape -v
```

## Architecture

**Pipeline:** Load field → Tile into patches → Compute feature embeddings → Build HNSW index → Query

### Core modules (`src/`)

- **config.py** - `SignatureConfig` dataclass tree controlling which features are extracted. Sub-configs: `StatisticalConfig`, `GradientConfig`, `SpectralConfig`, `DecompositionConfig`, `TextureConfig`, `StructuralConfig`, `LocalComplexityConfig`. Presets: `default` (cross-domain), `fast` (stat+gradient only), `texture`, `spectral`, `full`. Old preset names (`statistical`, `gradient`, `hybrid`) are deprecated aliases. Also has `render_mode` and `colormap` fields.
- **tiling.py** - Divides 2D arrays into `Patch` objects with configurable size/overlap. NaN-aware with validity thresholds.
- **embedding.py** - Orchestrates feature extraction per patch using the config. Calls into `src/features/` modules. `compute_embedding_from_config()` is the main entry point.
- **index.py** - `FieldIndex` class wrapping nmslib HNSW. Handles build, query, save/load (.idx + .meta file pair). Z-score normalization is applied by default.

### Feature extractors (`src/features/`)

Nine feature families across six modules, each with a `compute_*_features(patch, feature_list)` → flat `np.float32` array interface:

- **statistical.py** - Mean, std, skewness, kurtosis, percentiles, etc.
- **gradient.py** - Gradient magnitude/direction, Laplacian, divergence, curl
- **spectral.py** - FFT power spectrum bands, spectral slope, peak frequency
- **texture.py** - GLCM (contrast, homogeneity, energy, correlation, dissimilarity, entropy) + LBP (uniformity, entropy, variance, mean). Uses scikit-image.
- **structural.py** - Structure tensor (anisotropy, coherence, orientation, corner response, edge strength, isotropy) + Gabor filter bank (mean/max energy, dominant orientation, frequency preference, orientation variance).
- **local_complexity.py** - Local variance/entropy (sliding window stats) + Lacunarity (gliding-box algorithm at scales [2,4,8,16]).

### Visualization (`src/visualization/`)

- **renderers.py** - `render_field(field, mode='auto', colormap=None)` → RGB uint8. Auto-detection: signed→diverging, large dynamic range→log_sequential, else→sequential. Modes: auto, heatmap, diverging, hillshade, contour, equalized.
- **legacy.py** - Original hillshade code. `__init__.py` re-exports both legacy and new functions.

### Synthetic generators (`src/synthetic/`)

Registry-based generators using `@register_generator` decorator. `generate(name, **kwargs)` dispatches by name. Generators: gaussian_random, perlin, gradient, sine_2d, spots, step_edge, checkerboard, white_noise. Each returns `(size, size)` ndarray.

### Plugin registries (`src/decomposition/`, `src/upsampling/`)

Both use decorator-based registration (`@register_decomposition`, `@register_upsampling`). Methods in `methods.py` and `methods_extended.py`, auto-registered on import. Each decomposition returns a `(trend, residual)` tuple.

### UIs

- **`app.py`** + `src/ui/` - Gradio web interface with render mode dropdown. `AppState` manages session state.
- **`viewer.py`** + `src/viewer/` - Napari desktop viewer with click-to-query and three overlay modes (boxes, heatmap, fade). `FieldViewer` is the main class.

### I/O (`src/utils/io.py`)

`load_field()` / `save_field()` support .npy, .npz, .nc (NetCDF via xarray), .h5 (HDF5 via h5py), .tif (via Pillow). Legacy aliases `load_dem`/`get_dem_info` exist for compatibility.

## Key Conventions

- Primary classes/functions use field-generic naming (`FieldIndex`, `FieldViewer`, `tile_field`). Backwards-compat aliases (`TerrainIndex`, `TerrainViewer`, `tile_dem`, `load_dem`) are preserved.
- Index files are saved as a pair: `.idx` (nmslib binary) + `.meta` (serialized metadata with embeddings, normalization params, and signature config).
- Feature functions accept a list of feature name strings and return a flat `np.float32` array. The embedding dimension is determined by enabled features in the config.
- Default config enables statistical + gradient + texture + structural = 29 dimensions. Fast config is 8 dims (stat+gradient). Full config enables everything.
- Distance metric defaults to cosine similarity (`cosinesimil`); also supports `l2` and `l1`.
- All NaN handling uses `np.nan_to_num` with mean fill — patches, decompositions, and features all follow this pattern.
- Project is installable via `pip install -e .` using `pyproject.toml`. Imports use `src.*` paths.
- Registry patterns are used for decomposition, upsampling, and synthetic generators — decorator-based with metadata.
- The `data/` directory exists but is empty (for user data).
