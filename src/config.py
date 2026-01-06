"""
Configuration Management for FieldVector
"""

import yaml
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class StatisticalConfig:
    enabled: bool = True
    features: List[str] = field(default_factory=lambda: ['mean', 'std', 'skewness', 'kurtosis', 'range'])


@dataclass
class GradientConfig:
    enabled: bool = True
    features: List[str] = field(default_factory=lambda: ['grad_mean', 'grad_std', 'laplacian_mean'])


@dataclass
class SpectralConfig:
    enabled: bool = False
    features: List[str] = field(default_factory=lambda: ['power_low', 'power_mid', 'power_high', 'spectral_slope'])


@dataclass
class DecompositionConfig:
    enabled: bool = False
    methods: List[str] = field(default_factory=lambda: ['gaussian', 'wavelet_dwt'])


@dataclass
class SignatureConfig:
    statistical: StatisticalConfig = field(default_factory=StatisticalConfig)
    gradient: GradientConfig = field(default_factory=GradientConfig)
    spectral: SpectralConfig = field(default_factory=SpectralConfig)
    decomposition: DecompositionConfig = field(default_factory=DecompositionConfig)
    normalize: bool = True
    space: str = 'cosinesimil'
    
    def get_enabled_types(self) -> List[str]:
        types = []
        if self.statistical.enabled:
            types.append('statistical')
        if self.gradient.enabled:
            types.append('gradient')
        if self.spectral.enabled:
            types.append('spectral')
        if self.decomposition.enabled:
            types.append('decomposition')
        return types
    
    def get_total_dim(self) -> int:
        dim = 0
        if self.statistical.enabled:
            dim += len(self.statistical.features)
        if self.gradient.enabled:
            dim += len(self.gradient.features)
        if self.spectral.enabled:
            dim += len(self.spectral.features)
        if self.decomposition.enabled:
            dim += len(self.decomposition.methods) * 6
        return dim
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'statistical': {'enabled': self.statistical.enabled, 'features': self.statistical.features},
            'gradient': {'enabled': self.gradient.enabled, 'features': self.gradient.features},
            'spectral': {'enabled': self.spectral.enabled, 'features': self.spectral.features},
            'decomposition': {'enabled': self.decomposition.enabled, 'methods': self.decomposition.methods},
            'normalize': self.normalize,
            'space': self.space
        }


def load_config(path: str) -> SignatureConfig:
    with open(path, 'r') as f:
        data = yaml.safe_load(f)
    return parse_config(data)


def parse_config(data: Dict[str, Any]) -> SignatureConfig:
    config = SignatureConfig()
    sig = data.get('signature', data)
    
    if 'statistical' in sig:
        s = sig['statistical']
        config.statistical.enabled = s.get('enabled', True)
        if 'features' in s:
            config.statistical.features = s['features']
    
    if 'gradient' in sig:
        g = sig['gradient']
        config.gradient.enabled = g.get('enabled', True)
        if 'features' in g:
            config.gradient.features = g['features']
    
    if 'spectral' in sig:
        sp = sig['spectral']
        config.spectral.enabled = sp.get('enabled', False)
        if 'features' in sp:
            config.spectral.features = sp['features']
    
    if 'decomposition' in sig:
        d = sig['decomposition']
        config.decomposition.enabled = d.get('enabled', False)
        if 'methods' in d:
            config.decomposition.methods = d['methods']
    
    config.normalize = data.get('normalize', True)
    config.space = data.get('space', 'cosinesimil')
    
    return config


def get_default_config() -> SignatureConfig:
    return SignatureConfig()


PRESETS = {
    'default': SignatureConfig(),
    'statistical': SignatureConfig(
        statistical=StatisticalConfig(enabled=True, features=['mean', 'std', 'skewness', 'kurtosis', 'min', 'max', 'range', 'median', 'p10', 'p90']),
        gradient=GradientConfig(enabled=False),
        spectral=SpectralConfig(enabled=False)
    ),
    'gradient': SignatureConfig(
        statistical=StatisticalConfig(enabled=True, features=['mean', 'std']),
        gradient=GradientConfig(enabled=True, features=['grad_mean', 'grad_std', 'grad_max', 'laplacian_mean', 'laplacian_std', 'direction_entropy']),
        spectral=SpectralConfig(enabled=False)
    ),
    'spectral': SignatureConfig(
        statistical=StatisticalConfig(enabled=True, features=['mean', 'std']),
        gradient=GradientConfig(enabled=False),
        spectral=SpectralConfig(enabled=True, features=['power_low', 'power_mid', 'power_high', 'spectral_slope', 'peak_freq', 'spectral_entropy'])
    ),
    'hybrid': SignatureConfig(
        statistical=StatisticalConfig(enabled=True),
        gradient=GradientConfig(enabled=True),
        spectral=SpectralConfig(enabled=True),
        decomposition=DecompositionConfig(enabled=True)
    )
}


def get_preset(name: str) -> SignatureConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset: {name}. Available: {list(PRESETS.keys())}")
    return PRESETS[name]


def validate_config(config: SignatureConfig) -> List[str]:
    errors = []
    if not config.get_enabled_types():
        errors.append("At least one signature type must be enabled")
    return errors

