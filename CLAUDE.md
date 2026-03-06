# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FieldVector converts 2D scalar fields (temperature, pressure, density, etc.) into searchable vector embeddings using gradient, statistical, and spectral features, indexed with HNSW (nmslib) for O(log N) similarity queries. Forked from terravector and generalized beyond terrain/DEM data.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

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
pip install -e ".[dev]"
pytest tests/ -v
```

## Architecture

**Pipeline:** Load field -> Tile into patches -> Compute feature embeddings -> Build HNSW index -> Query

### Core modules (`src/`)

- **config.py** - `SignatureConfig` dataclass tree controlling which features are extracted. Has named presets (`default`, `statistical`, `gradient`, `spectral`, `hybrid`) in `PRESETS` dict. Supports YAML config files.
- **tiling.py** - Divides 2D arrays into `Patch` objects with configurable size/overlap. NaN-aware with validity thresholds.
- **embedding.py** - Orchestrates feature extraction per patch using the config. Calls into `src/features/` modules. `compute_embedding_from_config()` is the main entry point.
- **index.py** - `FieldIndex` class wrapping nmslib HNSW. Handles build, query, save/load (.idx + .meta file pair). Z-score normalization is applied by default.

### Feature extractors (`src/features/`)

Three independent modules, each with a `compute_*_features(patch, feature_list)` interface:
- **statistical.py** - Mean, std, skewness, kurtosis, percentiles, etc.
- **gradient.py** - Gradient magnitude/direction, Laplacian, divergence, curl
- **spectral.py** - FFT power spectrum bands, spectral slope, peak frequency

### Plugin registries (`src/decomposition/`, `src/upsampling/`)

Both use decorator-based registration (`@register_decomposition`, `@register_upsampling`). Methods are in `methods.py` and `methods_extended.py`, auto-registered on import. Each decomposition returns a `(trend, residual)` tuple.

### UIs

- **`app.py`** + `src/ui/` - Gradio web interface. `AppState` manages session state.
- **`viewer.py`** + `src/viewer/` - Napari desktop viewer with click-to-query and three overlay modes (boxes, heatmap, fade). `FieldViewer` is the main class.

### I/O (`src/utils/io.py`)

`load_field()` / `save_field()` support .npy, .npz, .nc (NetCDF via xarray), .h5 (HDF5 via h5py), .tif (via Pillow). Legacy aliases `load_dem`/`get_dem_info` exist for compatibility.

### Configuration (`configs/`)

YAML config files (`default.yaml`, `gradient.yaml`, `spectral.yaml`) mirror the `PRESETS` dict in `config.py`. The `--config` CLI flag accepts either a preset name or a path to a YAML file.

## Key Conventions

- Primary classes/functions use field-generic naming (`FieldIndex`, `FieldViewer`, `tile_field`). Backwards-compat aliases (`TerrainIndex`, `TerrainViewer`, `tile_dem`, `load_dem`) are preserved.
- Index files are saved as a pair: `.idx` (nmslib binary) + `.meta` (serialized metadata with embeddings, normalization params, and signature config).
- Feature functions accept a list of feature name strings and return a flat `np.float32` array. The embedding dimension is determined by enabled features in the config.
- Distance metric defaults to cosine similarity (`cosinesimil`); also supports `l2` and `l1`.
- All NaN handling uses `np.nan_to_num` with mean fill — patches, decompositions, and features all follow this pattern.
- Project is installable via `pip install -e .` using `pyproject.toml`. Imports use `src.*` paths.
- Decomposition/upsampling registries are structurally identical — decorator-based with `(name, category, default_params, param_ranges)`. Methods in `methods.py` are "core", methods in `methods_extended.py` extend the set. Both are auto-imported via `__init__.py`.
- The `data/` directory exists but is empty (for user data).
