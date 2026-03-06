"""Configuration Management for FieldVector"""

import warnings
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
class TextureConfig:
    enabled: bool = True
    glcm_features: List[str] = field(default_factory=lambda: [
        'glcm_contrast', 'glcm_homogeneity', 'glcm_energy',
        'glcm_correlation', 'glcm_dissimilarity', 'glcm_entropy'
    ])
    lbp_features: List[str] = field(default_factory=lambda: [
        'lbp_uniformity', 'lbp_entropy', 'lbp_variance', 'lbp_mean'
    ])


@dataclass
class StructuralConfig:
    enabled: bool = True
    structure_tensor_features: List[str] = field(default_factory=lambda: [
        'anisotropy', 'coherence', 'dominant_orientation',
        'corner_response', 'edge_strength', 'isotropy'
    ])
    gabor_features: List[str] = field(default_factory=lambda: [
        'gabor_mean_energy', 'gabor_max_energy',
        'gabor_dominant_orientation', 'gabor_frequency_preference',
        'gabor_orientation_variance'
    ])


@dataclass
class LocalComplexityConfig:
    enabled: bool = False
    complexity_features: List[str] = field(default_factory=lambda: [
        'local_var_mean', 'local_var_std',
        'local_entropy_mean', 'local_entropy_std',
        'complexity_ratio'
    ])
    lacunarity_features: List[str] = field(default_factory=lambda: [
        'lacunarity_small', 'lacunarity_large',
        'lacunarity_slope', 'lacunarity_range'
    ])


@dataclass
class SignatureConfig:
    statistical: StatisticalConfig = field(default_factory=StatisticalConfig)
    gradient: GradientConfig = field(default_factory=GradientConfig)
    spectral: SpectralConfig = field(default_factory=SpectralConfig)
    decomposition: DecompositionConfig = field(default_factory=DecompositionConfig)
    texture: TextureConfig = field(default_factory=TextureConfig)
    structural: StructuralConfig = field(default_factory=StructuralConfig)
    local_complexity: LocalComplexityConfig = field(default_factory=LocalComplexityConfig)
    normalize: bool = True
    space: str = 'cosinesimil'
    render_mode: str = 'auto'
    colormap: Optional[str] = None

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
        if self.texture.enabled:
            types.append('texture')
        if self.structural.enabled:
            types.append('structural')
        if self.local_complexity.enabled:
            types.append('local_complexity')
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
        if self.texture.enabled:
            dim += len(self.texture.glcm_features)
            dim += len(self.texture.lbp_features)
        if self.structural.enabled:
            dim += len(self.structural.structure_tensor_features)
            dim += len(self.structural.gabor_features)
        if self.local_complexity.enabled:
            dim += len(self.local_complexity.complexity_features)
            dim += len(self.local_complexity.lacunarity_features)
        return dim

    def to_dict(self) -> Dict[str, Any]:
        return {
            'statistical': {'enabled': self.statistical.enabled, 'features': self.statistical.features},
            'gradient': {'enabled': self.gradient.enabled, 'features': self.gradient.features},
            'spectral': {'enabled': self.spectral.enabled, 'features': self.spectral.features},
            'decomposition': {'enabled': self.decomposition.enabled, 'methods': self.decomposition.methods},
            'texture': {
                'enabled': self.texture.enabled,
                'glcm_features': self.texture.glcm_features,
                'lbp_features': self.texture.lbp_features
            },
            'structural': {
                'enabled': self.structural.enabled,
                'structure_tensor_features': self.structural.structure_tensor_features,
                'gabor_features': self.structural.gabor_features
            },
            'local_complexity': {
                'enabled': self.local_complexity.enabled,
                'complexity_features': self.local_complexity.complexity_features,
                'lacunarity_features': self.local_complexity.lacunarity_features
            },
            'normalize': self.normalize,
            'space': self.space,
            'render_mode': self.render_mode,
            'colormap': self.colormap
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

    if 'texture' in sig:
        t = sig['texture']
        config.texture.enabled = t.get('enabled', True)
        if 'glcm_features' in t:
            config.texture.glcm_features = t['glcm_features']
        if 'lbp_features' in t:
            config.texture.lbp_features = t['lbp_features']

    if 'structural' in sig:
        st = sig['structural']
        config.structural.enabled = st.get('enabled', True)
        if 'structure_tensor_features' in st:
            config.structural.structure_tensor_features = st['structure_tensor_features']
        if 'gabor_features' in st:
            config.structural.gabor_features = st['gabor_features']

    if 'local_complexity' in sig:
        lc = sig['local_complexity']
        config.local_complexity.enabled = lc.get('enabled', False)
        if 'complexity_features' in lc:
            config.local_complexity.complexity_features = lc['complexity_features']
        if 'lacunarity_features' in lc:
            config.local_complexity.lacunarity_features = lc['lacunarity_features']

    config.normalize = data.get('normalize', True)
    config.space = data.get('space', 'cosinesimil')
    config.render_mode = data.get('render_mode', 'auto')
    config.colormap = data.get('colormap', None)

    return config


def get_default_config() -> SignatureConfig:
    return SignatureConfig()


# --- Presets ---

PRESETS = {
    'default': SignatureConfig(),  # stat + gradient + structure_tensor + glcm/lbp

    'fast': SignatureConfig(
        statistical=StatisticalConfig(enabled=True),
        gradient=GradientConfig(enabled=True),
        spectral=SpectralConfig(enabled=False),
        texture=TextureConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        local_complexity=LocalComplexityConfig(enabled=False),
    ),

    'texture': SignatureConfig(
        statistical=StatisticalConfig(enabled=False),
        gradient=GradientConfig(enabled=False),
        texture=TextureConfig(enabled=True),
        structural=StructuralConfig(enabled=True),
        local_complexity=LocalComplexityConfig(enabled=True),
    ),

    'spectral': SignatureConfig(
        statistical=StatisticalConfig(enabled=True, features=['mean', 'std']),
        gradient=GradientConfig(enabled=False),
        spectral=SpectralConfig(enabled=True),
        structural=StructuralConfig(enabled=True, structure_tensor_features=[], gabor_features=[
            'gabor_mean_energy', 'gabor_max_energy',
            'gabor_dominant_orientation', 'gabor_frequency_preference',
            'gabor_orientation_variance'
        ]),
        texture=TextureConfig(enabled=False),
        local_complexity=LocalComplexityConfig(enabled=True, complexity_features=[], lacunarity_features=[
            'lacunarity_small', 'lacunarity_large',
            'lacunarity_slope', 'lacunarity_range'
        ]),
    ),

    'full': SignatureConfig(
        statistical=StatisticalConfig(enabled=True),
        gradient=GradientConfig(enabled=True),
        spectral=SpectralConfig(enabled=True),
        decomposition=DecompositionConfig(enabled=True),
        texture=TextureConfig(enabled=True),
        structural=StructuralConfig(enabled=True),
        local_complexity=LocalComplexityConfig(enabled=True),
    ),
}

# Deprecated aliases
_DEPRECATED_ALIASES = {
    'statistical': 'fast',
    'gradient': 'fast',
    'hybrid': 'full',
}


def get_preset(name: str) -> SignatureConfig:
    if name in _DEPRECATED_ALIASES:
        new_name = _DEPRECATED_ALIASES[name]
        warnings.warn(
            f"Preset '{name}' is deprecated, use '{new_name}' instead.",
            DeprecationWarning,
            stacklevel=2
        )
        name = new_name

    if name not in PRESETS:
        raise ValueError(f"Unknown preset: {name}. Available: {list(PRESETS.keys())}")
    return PRESETS[name]


def validate_config(config: SignatureConfig) -> List[str]:
    errors = []
    if not config.get_enabled_types():
        errors.append("At least one signature type must be enabled")
    return errors
