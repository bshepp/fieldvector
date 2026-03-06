"""
Main Napari Viewer Application

FieldViewer class that manages the napari viewer, layers, and interactions.
"""

import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any

import napari
from napari.layers import Image, Shapes, Labels

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.io import load_field, get_field_info
from src.index import FieldIndex
from src.visualization import hillshade
from src.viewer.layers import (
    create_box_layer_data,
    create_heatmap_layer,
    create_fade_mask_layer
)
from src.viewer.widgets import create_control_widget


class FieldViewer:
    """
    Interactive field similarity viewer using napari.

    Provides three visualization modes:
    - Box overlay: Colored rectangles around similar tiles
    - Heatmap: Similarity scores as color intensity
    - Fade: Dim non-matching tiles
    """

    def __init__(
        self,
        field_data: Optional[np.ndarray] = None,
        index: Optional[FieldIndex] = None,
        patch_size: int = 64
    ):
        """
        Initialize the field viewer.

        Args:
            field_data: 2D field data array
            index: Pre-built field index
            patch_size: Size of field patches
        """
        self.field_data = field_data
        self.index = index
        self.patch_size = patch_size
        
        # State
        self.query_patch_id: Optional[int] = None
        self.results: List[Tuple[int, float, Dict]] = []
        self.threshold: float = 1.0
        self.max_results: int = 50
        
        # Visualization modes
        self.show_boxes: bool = True
        self.show_heatmap: bool = False
        self.show_fade: bool = False
        
        # Napari viewer and layers
        self.viewer: Optional[napari.Viewer] = None
        self.hillshade_layer: Optional[Image] = None
        self.box_layer: Optional[Shapes] = None
        self.heatmap_layer: Optional[Labels] = None
        self.fade_layer: Optional[Image] = None
        
    def load_field_data(self, path: str) -> None:
        """Load field data from file."""
        self.field_data = load_field(path)
        self.field_info = get_field_info(self.field_data)
        
        # Infer patch size from index if available
        if self.index is not None:
            sample_meta = next(iter(self.index.metadata.values()), {})
            self.patch_size = sample_meta.get('patch_size', 64)
    
    def load_index(self, path: str) -> None:
        """Load an index from file."""
        self.index = FieldIndex.load(path)
        
        # Try to get patch size from metadata
        sample_meta = next(iter(self.index.metadata.values()), {})
        self.patch_size = sample_meta.get('patch_size', 64)
        
        # Try to load source field data if referenced
        field_path = sample_meta.get('field_path') or sample_meta.get('dem_path')
        if field_path and Path(field_path).exists() and self.field_data is None:
            self.load_field_data(field_path)
    
    def launch(self) -> napari.Viewer:
        """Launch the napari viewer."""
        self.viewer = napari.Viewer(title="FieldVector - Field Similarity")
        
        # Add hillshade layer if field data is loaded
        if self.field_data is not None:
            self._add_hillshade_layer()
        
        # Add empty overlay layers
        self._init_overlay_layers()
        
        # Add control widget
        control_widget = create_control_widget(self)
        self.viewer.window.add_dock_widget(
            control_widget,
            name="Similarity Controls",
            area="right"
        )
        
        # Connect mouse callback for click-to-query
        self._connect_mouse_callback()
        
        return self.viewer
    
    def _add_hillshade_layer(self) -> None:
        """Add the hillshade base layer."""
        hs = hillshade(self.field_data)
        self.hillshade_layer = self.viewer.add_image(
            hs,
            name="Terrain",
            colormap="gray",
            blending="translucent"
        )
    
    def _init_overlay_layers(self) -> None:
        """Initialize empty overlay layers."""
        # Box overlay (shapes layer)
        self.box_layer = self.viewer.add_shapes(
            data=None,
            name="Similar Tiles (Boxes)",
            edge_width=2,
            face_color='transparent',
            edge_color='orange',
            visible=self.show_boxes
        )
        
        # Heatmap overlay (labels layer for coloring tiles)
        if self.field_data is not None:
            empty_labels = np.zeros(self.field_data.shape, dtype=np.int32)
            self.heatmap_layer = self.viewer.add_labels(
                empty_labels,
                name="Similarity Heatmap",
                opacity=0.5,
                visible=self.show_heatmap
            )
        
        # Fade mask (image layer with dark overlay)
        if self.field_data is not None:
            empty_mask = np.zeros(self.field_data.shape, dtype=np.float32)
            self.fade_layer = self.viewer.add_image(
                empty_mask,
                name="Fade Mask",
                colormap="gray",
                blending="additive",
                opacity=0.6,
                visible=self.show_fade
            )
    
    def _connect_mouse_callback(self) -> None:
        """Connect mouse click handler for querying."""
        @self.hillshade_layer.mouse_drag_callbacks.append
        def on_click(layer, event):
            if event.type == 'mouse_press':
                # Get coordinates in data space
                coords = layer.world_to_data(event.position)
                if coords is not None and len(coords) >= 2:
                    y, x = int(coords[0]), int(coords[1])
                    self._query_at_coords(y, x)
    
    def _query_at_coords(self, y: int, x: int) -> None:
        """Query for similar patches at given coordinates."""
        if self.index is None:
            print("No index loaded")
            return
        
        # Find patch containing these coordinates
        for pid, meta in self.index.metadata.items():
            ps = meta.get('patch_size', self.patch_size)
            if (meta['y_start'] <= y < meta['y_start'] + ps and
                meta['x_start'] <= x < meta['x_start'] + ps):
                self.query_by_id(pid)
                return
        
        print(f"No patch found at ({y}, {x})")
    
    def query_by_id(self, patch_id: int) -> None:
        """Query for similar patches by ID."""
        if self.index is None:
            print("No index loaded")
            return
        
        if patch_id not in self.index.metadata:
            print(f"Patch {patch_id} not in index")
            return
        
        self.query_patch_id = patch_id
        self.results = self.index.query_by_id(patch_id, k=self.max_results)
        
        print(f"Query patch #{patch_id}: found {len(self.results)} similar")
        self.update_overlays()
    
    def update_overlays(self) -> None:
        """Update all overlay layers based on current results."""
        if not self.results or self.field_data is None:
            return
        
        # Filter by threshold
        filtered = [(pid, dist, meta) for pid, dist, meta in self.results
                    if dist <= self.threshold]
        
        # Update box layer
        if self.box_layer is not None:
            box_data, colors = create_box_layer_data(
                filtered,
                self.query_patch_id,
                self.patch_size
            )
            self.box_layer.data = box_data
            self.box_layer.edge_color = colors
        
        # Update heatmap layer
        if self.heatmap_layer is not None:
            heatmap = create_heatmap_layer(
                filtered,
                self.field_data.shape,
                self.patch_size,
                self.threshold
            )
            self.heatmap_layer.data = heatmap
        
        # Update fade layer
        if self.fade_layer is not None:
            fade = create_fade_mask_layer(
                filtered,
                self.field_data.shape,
                self.patch_size
            )
            self.fade_layer.data = fade
    
    def set_threshold(self, value: float) -> None:
        """Set the distance threshold and update overlays."""
        self.threshold = value
        self.update_overlays()
    
    def set_max_results(self, value: int) -> None:
        """Set max results and re-query if needed."""
        self.max_results = value
        if self.query_patch_id is not None:
            self.query_by_id(self.query_patch_id)
    
    def toggle_boxes(self, visible: bool) -> None:
        """Toggle box overlay visibility."""
        self.show_boxes = visible
        if self.box_layer is not None:
            self.box_layer.visible = visible
    
    def toggle_heatmap(self, visible: bool) -> None:
        """Toggle heatmap overlay visibility."""
        self.show_heatmap = visible
        if self.heatmap_layer is not None:
            self.heatmap_layer.visible = visible
    
    def toggle_fade(self, visible: bool) -> None:
        """Toggle fade overlay visibility."""
        self.show_fade = visible
        if self.fade_layer is not None:
            self.fade_layer.visible = visible
    
    def run(self) -> None:
        """Run the viewer (blocking)."""
        if self.viewer is None:
            self.launch()
        napari.run()


def launch_viewer(
    field_path: Optional[str] = None,
    index_path: Optional[str] = None,
    patch_size: int = 64
) -> 'FieldViewer':
    """
    Launch the field viewer.

    Args:
        field_path: Path to field data file (.npy or .tif)
        index_path: Path to index file (.idx)
        patch_size: Patch size (used if not in index metadata)

    Returns:
        FieldViewer instance
    """
    viewer = FieldViewer(patch_size=patch_size)

    if index_path:
        viewer.load_index(index_path)

    if field_path:
        viewer.load_field_data(field_path)
    
    viewer.launch()
    viewer.run()

    return viewer


# Legacy alias
TerrainViewer = FieldViewer

