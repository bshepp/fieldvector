"""End-to-end integration test: generate -> tile -> embed -> index -> query."""

import numpy as np
import pytest
from src.synthetic import generate
from src.tiling import tile_field
from src.embedding import compute_embeddings_batch_from_config
from src.index import build_index
from src.config import SignatureConfig, StatisticalConfig, GradientConfig, TextureConfig, StructuralConfig
from src.visualization.renderers import render_field


class TestEndToEnd:
    def test_full_pipeline_fast_config(self):
        """Full pipeline with fast config on synthetic data."""
        # Generate
        field = generate('gaussian_random', size=128, seed=42)

        # Tile
        patches = tile_field(field, patch_size=32, overlap=0)
        assert len(patches) > 0

        # Embed (use fast config for speed)
        config = SignatureConfig(
            statistical=StatisticalConfig(enabled=True),
            gradient=GradientConfig(enabled=True),
            texture=TextureConfig(enabled=False),
            structural=StructuralConfig(enabled=False),
        )
        embeddings = compute_embeddings_batch_from_config(patches, config, verbose=False)
        assert embeddings.shape[0] == len(patches)
        assert embeddings.shape[1] == config.get_total_dim()

        # Index
        from src.tiling import patches_to_metadata
        metadata = patches_to_metadata(patches)
        index = build_index(embeddings, metadata, normalize=True)
        assert index.is_built

        # Query
        results = index.query_by_id(0, k=5)
        assert len(results) > 0
        assert results[0][0] == 0  # self should be first match

    def test_full_pipeline_default_config(self):
        """Full pipeline with default config (includes texture + structural)."""
        field = generate('spots', size=128, n_spots=10, seed=42)

        patches = tile_field(field, patch_size=64, overlap=0)
        assert len(patches) > 0

        from src.config import get_default_config
        config = get_default_config()
        embeddings = compute_embeddings_batch_from_config(patches, config, verbose=False)
        assert embeddings.shape[1] == config.get_total_dim()
        assert np.all(np.isfinite(embeddings))

        from src.tiling import patches_to_metadata
        metadata = patches_to_metadata(patches)
        index = build_index(embeddings, metadata)
        results = index.query_by_id(0, k=3)
        assert len(results) >= 1

    def test_render_synthetic_fields(self):
        """All synthetic generators produce renderable fields."""
        from src.synthetic import GENERATOR_REGISTRY
        for name in GENERATOR_REGISTRY:
            field = generate(name, size=64, seed=42)
            img = render_field(field, mode='auto')
            assert img.shape == (64, 64, 3)
            assert img.dtype == np.uint8

    def test_save_load_with_new_features(self, tmp_path):
        """Index built with new features can be saved and loaded."""
        field = generate('sine_2d', size=128, frequency=0.05, seed=42)
        patches = tile_field(field, patch_size=64)

        config = SignatureConfig(
            statistical=StatisticalConfig(enabled=True),
            gradient=GradientConfig(enabled=True),
            texture=TextureConfig(enabled=True),
            structural=StructuralConfig(enabled=False),
        )
        embeddings = compute_embeddings_batch_from_config(patches, config, verbose=False)

        from src.tiling import patches_to_metadata
        metadata = patches_to_metadata(patches)
        index = build_index(embeddings, metadata)

        path = str(tmp_path / "test_index")
        index.save(path)

        from src.index import FieldIndex
        loaded = FieldIndex.load(path)
        results_orig = index.query_by_id(0, k=3)
        results_loaded = loaded.query_by_id(0, k=3)

        assert len(results_orig) == len(results_loaded)
        ids_orig = {r[0] for r in results_orig}
        ids_loaded = {r[0] for r in results_loaded}
        assert ids_orig == ids_loaded, f"Same IDs should be returned: {ids_orig} vs {ids_loaded}"
