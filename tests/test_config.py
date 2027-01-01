"""Tests for src.config module."""

import pytest
import warnings
from pathlib import Path
from src.config import (
    SignatureConfig, StatisticalConfig, GradientConfig, SpectralConfig,
    DecompositionConfig, TextureConfig, StructuralConfig, LocalComplexityConfig,
    get_default_config, get_preset, load_config, validate_config, parse_config, PRESETS
)


class TestDefaultConfig:
    def test_default_config(self):
        config = get_default_config()
        assert config.statistical.enabled is True
        assert config.gradient.enabled is True
        assert config.structural.enabled is True
        assert config.texture.enabled is True
        assert config.spectral.enabled is False
        assert config.decomposition.enabled is False
        assert config.local_complexity.enabled is False

    def test_get_enabled_types(self):
        config = get_default_config()
        enabled = config.get_enabled_types()
        assert 'statistical' in enabled
        assert 'gradient' in enabled
        assert 'structural' in enabled
        assert 'texture' in enabled

    def test_get_total_dim(self):
        config = get_default_config()
        dim = config.get_total_dim()
        # statistical(5) + gradient(3) + structure_tensor(6) + gabor(5) + glcm(6) + lbp(4) = 29
        assert dim > 20  # at least this many


class TestSerialization:
    def test_to_dict_roundtrip(self):
        config = get_default_config()
        d = config.to_dict()
        assert 'statistical' in d
        assert 'gradient' in d
        assert 'texture' in d
        assert 'structural' in d
        assert 'local_complexity' in d
        assert 'render_mode' in d

    def test_parse_config(self):
        data = {
            'statistical': {'enabled': True, 'features': ['mean', 'std']},
            'gradient': {'enabled': False},
        }
        config = parse_config(data)
        assert config.statistical.enabled is True
        assert config.statistical.features == ['mean', 'std']
        assert config.gradient.enabled is False


class TestPresets:
    def test_get_preset_valid(self):
        config = get_preset('default')
        assert isinstance(config, SignatureConfig)

    def test_get_preset_invalid(self):
        with pytest.raises(ValueError):
            get_preset('nonexistent')

    def test_presets_exist(self):
        expected = ['default', 'fast', 'texture', 'spectral', 'full']
        for name in expected:
            assert name in PRESETS, f"Missing preset: {name}"

    def test_deprecated_preset_warns(self):
        """Old preset names should still work but warn."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            config = get_preset('hybrid')
            assert len(w) == 1
            assert 'deprecated' in str(w[0].message).lower()
            assert isinstance(config, SignatureConfig)


class TestValidation:
    def test_validate_config_valid(self):
        config = get_default_config()
        errors = validate_config(config)
        assert len(errors) == 0

    def test_validate_config_all_disabled(self):
        config = SignatureConfig(
            statistical=StatisticalConfig(enabled=False),
            gradient=GradientConfig(enabled=False),
            spectral=SpectralConfig(enabled=False),
            texture=TextureConfig(enabled=False),
            structural=StructuralConfig(enabled=False),
            local_complexity=LocalComplexityConfig(enabled=False),
            decomposition=DecompositionConfig(enabled=False)
        )
        errors = validate_config(config)
        assert len(errors) > 0


class TestShippedConfigFiles:
    """The YAML files in configs/ describe the families named in their own header comments."""

    @pytest.mark.parametrize("name, families", [
        ("default", ['statistical', 'gradient', 'texture', 'structural']),
        ("gradient", ['statistical', 'gradient']),
        ("spectral", ['statistical', 'spectral']),
    ])
    def test_enabled_families(self, name, families):
        path = Path(__file__).resolve().parent.parent / "configs" / f"{name}.yaml"
        config = load_config(str(path))
        assert validate_config(config) == []
        assert config.get_enabled_types() == families

    def test_default_file_matches_default_preset(self):
        path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
        assert load_config(str(path)).to_dict() == get_preset("default").to_dict()
