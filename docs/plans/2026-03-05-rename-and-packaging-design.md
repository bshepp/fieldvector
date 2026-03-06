# Rename terrain/DEM → field + Packaging + Tests

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Modernize the codebase by renaming legacy terrain/DEM naming to field-generic naming, adding proper Python packaging, and establishing a test suite.

**Architecture:** Mechanical renames with backwards-compat aliases, then pyproject.toml to replace sys.path hacks, then pytest-based tests covering core pipeline.

**Tech Stack:** Python, pytest

---

## Phase 1: Rename terrain/DEM → field (commit after phase)

### Task 1: Rename core classes and functions

**Files:** `src/index.py`, `src/tiling.py`

**index.py renames:**
- Class `TerrainIndex` → `FieldIndex`
- All docstrings: "terrain" → "field"
- Add alias at module bottom: `TerrainIndex = FieldIndex`
- `build_index` return type annotation: `TerrainIndex` → `FieldIndex`

**tiling.py renames:**
- Function `tile_dem()` → `tile_field()`
- All docstrings: "DEM" → "2D field", "terrain" → "field"
- Param names: `dem` → `field` in `tile_field`, `reconstruct_from_patches`, `get_tiling_info`
- `dem_shape` → `field_shape` in `get_tiling_info`
- Add alias at module bottom: `tile_dem = tile_field`

### Task 2: Rename decomposition modules

**Files:** `src/decomposition/registry.py`, `src/decomposition/methods.py`, `src/decomposition/methods_extended.py`

**registry.py:**
- `run_decomposition` param: `dem` → `field`
- Docstring example: `dem` → `field`
- Docstrings: "DEM" → "field"

**methods.py:**
- All `decompose_*` function params: `dem` → `field`
- All locals: `dem_filled` → `field_filled`, `dem_min` → `field_min`, `dem_max` → `field_max`, `dem_range` → `field_range`, `dem_norm` → `field_norm`
- Module docstring and function docstrings: "DEM" → "2D field"

**methods_extended.py:**
- Same pattern as methods.py for all functions

### Task 3: Rename upsampling modules

**Files:** `src/upsampling/registry.py`, `src/upsampling/methods.py`, `src/upsampling/methods_extended.py`

Same pattern as Task 2:
- `dem` param → `field`
- `dem_filled` → `field_filled`
- Docstrings: "DEM" → "field"

### Task 4: Rename visualization and embedding

**Files:** `src/visualization.py`, `src/embedding.py`

**visualization.py:**
- `hillshade` param: `dem` → `field`
- `visualize_query_results` references
- `extract_patch_from_dem` → `extract_patch_from_field` (alias old name)
- All `dem` params/locals → `field`
- Docstrings

**embedding.py:**
- No `dem` references to rename (already uses `patch`/`image`)
- Just docstrings if any reference terrain

### Task 5: Rename UI modules

**Files:** `src/ui/state.py`, `src/ui/components.py`

**state.py:**
- `self.dem` → `self.field_data`
- `self.dem_path` → `self.field_path`
- `self.dem_info` → `self.field_info`
- `load_dem_file()` → `load_field_file()` (keep alias)
- Internal calls: `load_dem()` → `load_field()`, `get_dem_info()` → `get_field_info()`
- `get_dem_hillshade()` → `get_field_hillshade()`
- Import: `load_dem, get_dem_info` → `load_field, get_field_info`

**components.py:**
- `dem` param → `field_data` in `create_hillshade_image`, `create_results_gallery`, `extract_patch_image`
- `dem_shape` → `field_shape` in `coords_from_click`

### Task 6: Rename viewer modules

**Files:** `src/viewer/app.py`, `src/viewer/widgets.py`, `src/viewer/layers.py`, `src/viewer/__init__.py`

**app.py:**
- Class `TerrainViewer` → `FieldViewer`
- `self.dem` → `self.field_data`
- `self.dem_info` → `self.field_info`
- `load_dem()` → `load_field_data()` method
- Import: `load_dem, get_dem_info` → `load_field, get_field_info`
- Import: `TerrainIndex` → `FieldIndex`
- `launch_viewer` params: `dem_path` → `field_path`
- Viewer title: "TerraVector - Terrain Similarity" → "FieldVector - Field Similarity"
- Add alias: `TerrainViewer = FieldViewer`
- Docstrings

**widgets.py:**
- Type hints: `TerrainViewer` → `FieldViewer`
- Docstrings

**layers.py:**
- `dem_shape` param → `field_shape` in `create_heatmap_layer`, `create_fade_mask_layer`
- Docstrings

**__init__.py:**
- Export `FieldViewer` and alias `TerrainViewer`

### Task 7: Rename top-level entry points

**Files:** `cli.py`, `app.py`, `viewer.py`

**cli.py:**
- Import `tile_field` (was `tile_dem`)
- Import `FieldIndex` (was `TerrainIndex`)
- Variable: `data` stays (already generic)

**app.py (gradio):**
- `state.load_field_file()` (was `load_dem_file`)
- `state.field_data` (was `state.dem`)

**viewer.py:**
- Update docstring only (already delegates to `launch_viewer`)

### Task 8: Update CLAUDE.md

- Update naming convention note
- Update class/function references

### Task 9: Commit rename

```
git add -A && git commit -m "refactor: rename terrain/DEM to field-generic naming

Rename TerrainIndex→FieldIndex, TerrainViewer→FieldViewer,
tile_dem→tile_field, and all dem params/locals→field throughout.
Backwards-compat aliases preserved for all public names."
```

---

## Phase 2: Add pyproject.toml + remove sys.path hacks (commit after phase)

### Task 10: Create pyproject.toml

**Create:** `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.backends._legacy:_Backend"

[project]
name = "fieldvector"
version = "0.1.0"
description = "2D scalar field patch similarity search"
requires-python = ">=3.8"
license = {text = "Apache-2.0"}
dependencies = [
    "numpy>=1.20.0",
    "scipy>=1.7.0",
    "scikit-image>=0.18.0",
    "PyWavelets>=1.1.0",
    "opencv-python>=4.5.0",
    "nmslib>=2.1.0",
    "matplotlib>=3.5.0",
    "PyYAML>=6.0",
]

[project.optional-dependencies]
ui = ["gradio>=4.0.0"]
viewer = ["napari[all]>=0.4.18", "magicgui>=0.7.0"]
io = ["xarray>=2022.0.0", "h5py>=3.0.0", "netCDF4>=1.5.0"]
dev = ["pytest>=7.0"]
all = ["fieldvector[ui,viewer,io,dev]"]

[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.setuptools.packages.find]
include = ["src*"]
```

### Task 11: Remove sys.path.insert hacks

**Files:** `src/ui/state.py`, `src/ui/components.py`, `src/viewer/app.py`

Remove these lines from each file:
```python
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
```

Also remove unused `sys` import if no other usage.

### Task 12: Commit packaging

```
git add pyproject.toml src/ui/state.py src/ui/components.py src/viewer/app.py
git commit -m "build: add pyproject.toml, remove sys.path.insert hacks"
```

---

## Phase 3: Add test suite (commit after phase)

### Task 13: Create test suite

**Create:** `tests/` directory with:
- `tests/__init__.py` (empty)
- `tests/test_features.py` — test statistical, gradient, spectral feature extraction
- `tests/test_tiling.py` — test tile_field, patch metadata, reconstruction
- `tests/test_embedding.py` — test compute_embedding, batch, config-driven dims
- `tests/test_index.py` — test FieldIndex build, query, query_by_id, save/load round-trip
- `tests/test_config.py` — test presets, YAML loading, validation
- `tests/test_decomposition.py` — test registry, run_decomposition on each core method
- `tests/test_io.py` — test load_field/save_field for .npy format

All tests use synthetic data (small random arrays, ~16x16 patches). No external data needed.

### Task 14: Run tests

```
pip install -e ".[dev]" && pytest tests/ -v
```

Fix any failures.

### Task 15: Commit tests

```
git add tests/ && git commit -m "test: add test suite for core modules"
```

---

## Phase 4: Trivial cleanup (commit after phase)

### Task 16: Add .gitkeep to data/

```
touch data/.gitkeep
git add data/.gitkeep && git commit -m "chore: add .gitkeep to data/"
```
