"""Tests for src.config module."""

import pytest

from src.config import (
    SignatureConfig,
    get_default_config,
    get_preset,
    parse_config,
    validate_config,
    PRESETS,
)


class TestDefaultConfig:
    def test_default_config(self):
        config = get_default_config()
        assert config.statistical.enabled is True
        assert config.gradient.enabled is True
        assert config.spectral.enabled is False
        assert config.decomposition.enabled is False

    def test_get_enabled_types(self):
        config = get_default_config()
        assert config.get_enabled_types() == ['statistical', 'gradient']

    def test_get_total_dim(self):
        config = get_default_config()
        # 5 statistical features + 3 gradient features = 8
        assert config.get_total_dim() == 8


class TestSerialization:
    def test_to_dict_roundtrip(self):
        config = get_default_config()
        d = config.to_dict()
        assert 'statistical' in d
        assert 'gradient' in d
        assert 'spectral' in d
        assert 'decomposition' in d
        assert 'normalize' in d
        assert 'space' in d
        assert d['statistical']['enabled'] is True
        assert d['spectral']['enabled'] is False
        assert isinstance(d['statistical']['features'], list)

    def test_parse_config(self):
        data = {
            'statistical': {'enabled': True, 'features': ['mean', 'std']},
            'gradient': {'enabled': False},
            'spectral': {'enabled': True, 'features': ['power_low']},
        }
        config = parse_config(data)
        assert config.statistical.enabled is True
        assert config.statistical.features == ['mean', 'std']
        assert config.gradient.enabled is False
        assert config.spectral.enabled is True
        assert config.spectral.features == ['power_low']


class TestPresets:
    def test_get_preset_valid(self):
        config = get_preset('default')
        assert isinstance(config, SignatureConfig)

    def test_get_preset_invalid(self):
        with pytest.raises(ValueError):
            get_preset('nonexistent')

    def test_presets_exist(self):
        expected = {'default', 'statistical', 'gradient', 'spectral', 'hybrid'}
        assert set(PRESETS.keys()) == expected


class TestValidation:
    def test_validate_config_valid(self):
        config = get_default_config()
        errors = validate_config(config)
        assert errors == []

    def test_validate_config_all_disabled(self):
        config = get_default_config()
        config.statistical.enabled = False
        config.gradient.enabled = False
        config.spectral.enabled = False
        config.decomposition.enabled = False
        errors = validate_config(config)
        assert len(errors) > 0
        assert any('enabled' in e.lower() for e in errors)
