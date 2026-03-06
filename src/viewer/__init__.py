"""
Napari Field Similarity Viewer

Interactive desktop application for exploring field patch similarity
with visualization overlays (boxes, heatmaps, fade effects).
"""

from .app import FieldViewer, TerrainViewer, launch_viewer

__all__ = ['FieldViewer', 'TerrainViewer', 'launch_viewer']

