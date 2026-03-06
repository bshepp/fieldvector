"""
Synthetic Field Generator Registry

Provides a decorator-based registration system for synthetic field generators.
Each generator returns a 2D numpy array of shape (size, size).
"""

import inspect
from dataclasses import dataclass, field
from typing import Dict, Callable, Any
import numpy as np


@dataclass
class GeneratorInfo:
    name: str
    func: Callable
    default_params: Dict[str, Any] = field(default_factory=dict)
    description: str = ""


GENERATOR_REGISTRY: Dict[str, GeneratorInfo] = {}


def register_generator(name, default_params=None, description=""):
    if default_params is None:
        default_params = {}

    def decorator(func):
        GENERATOR_REGISTRY[name] = GeneratorInfo(
            name=name,
            func=func,
            default_params=default_params,
            description=description,
        )
        return func

    return decorator


def generate(name, **kwargs):
    if name not in GENERATOR_REGISTRY:
        raise ValueError(
            f"Unknown generator: {name}. Available: {list(GENERATOR_REGISTRY.keys())}"
        )
    info = GENERATOR_REGISTRY[name]
    params = {**info.default_params, **kwargs}
    # Only pass params the function actually accepts
    sig = inspect.signature(info.func)
    accepted = set(sig.parameters.keys())
    params = {k: v for k, v in params.items() if k in accepted}
    return info.func(**params)


def list_generators():
    return {name: info.description for name, info in GENERATOR_REGISTRY.items()}
