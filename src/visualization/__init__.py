"""Visualization package for 2D scalar fields."""

# Re-export legacy functions for backwards compatibility
from .legacy import (
    hillshade, visualize_patches, visualize_query_results,
    extract_patch_from_field, extract_patch_from_dem
)
from .renderers import render_field, detect_field_type

__all__ = [
    'hillshade', 'visualize_patches', 'visualize_query_results',
    'extract_patch_from_field', 'extract_patch_from_dem',
    'render_field', 'detect_field_type'
]
