# FieldVector

Generic 2D scalar field patch similarity search using gradient, statistical, and spectral features with HNSW indexing.

> **Note:** Forked from [terravector](https://github.com/bshepp/terravector) and generalized for any 2D scalar field data.

## Overview

FieldVector converts any 2D scalar field (temperature, pressure, density, etc.) into searchable vector embeddings. Each patch gets a "fingerprint" based on gradient structure, statistical moments, and spectral content. An HNSW index enables O(log N) similarity queries across millions of patches.

**Use cases:**
- Find similar patterns in simulation output
- Detect anomalies in sensor data
- Compare fields across different experiments
- Match patterns in climate/weather data
- Quality control in manufacturing (surface inspection)

## Installation

```bash
git clone https://github.com/bshepp/fieldvector.git
cd fieldvector
pip install -e .                 # core library and the `fieldvector` command
pip install -r requirements.txt  # or everything: web UI, desktop viewer, NetCDF and HDF5 support
```

## Quick Start

### Desktop Viewer

```bash
python viewer.py path/to/field.npy path/to/index.idx
```

### Web UI

```bash
python app.py
```

### Command Line

```bash
# Build index from 2D array
python cli.py build field.npy --patch-size 64 --output field.idx

# Build with a preset (see below) or a YAML file
python cli.py build field.npy --config fast --output fast.idx
python cli.py build field.npy --config configs/gradient.yaml --output grad.idx

# Query for similar patches
python cli.py query field.idx --patch 42 --k 10
```

## Signature Types

| Family | What it measures | On by default |
|--------|------------------|---------------|
| Statistical | Mean, std, skewness, kurtosis, min, max, range, median, 10th and 90th percentiles | yes |
| Gradient | Gradient magnitude, Laplacian, entropy of the gradient direction | yes |
| Texture | Co-occurrence matrix (GLCM) and local binary pattern statistics | yes |
| Structural | Structure tensor (anisotropy, coherence, orientation) and Gabor filter bank | yes |
| Spectral | FFT power in three bands, spectral slope, peak frequency, spectral entropy | no |
| Decomposition | Statistics of Gaussian and wavelet residuals | no |
| Local complexity | Local variance, local entropy, lacunarity | no |

### Presets

| Preset | Dimensions | Families | Use case |
|--------|-----------|----------|----------|
| `default` | 29 | Statistical, gradient, texture, structural | General purpose |
| `fast` | 8 | Statistical, gradient | Quick look, large fields |
| `texture` | 30 | Texture, structural, local complexity | Surface patterns |
| `spectral` | 15 | Statistical, spectral, structural, local complexity | Periodic patterns |
| `full` | 54 | All | Maximum discrimination |

The older names `statistical` and `gradient` (now `fast`) and `hybrid` (now `full`) still work and give a
deprecation warning. A YAML file works in place of a preset name; see `configs/`. A family the file leaves out
keeps its default from the first table.

## Supported Formats

- **NumPy** (.npy, .npz) - Primary format
- **NetCDF** (.nc) - Climate/scientific data
- **HDF5** (.h5, .hdf5) - Large datasets
- **TIFF** (.tif) - Image-like data

## Requirements

- Python 3.10+
- numpy, scipy, scikit-image
- nmslib (HNSW implementation)
- xarray, h5py, netCDF4 (optional, for format support)
- gradio, napari (UI)

## License

Apache 2.0

## Citation

```bibtex
@software{fieldvector2025,
  author = {Shepp, B.},
  title = {FieldVector: 2D Scalar Field Patch Similarity Search},
  year = {2025},
  url = {https://github.com/bshepp/fieldvector}
}
```

