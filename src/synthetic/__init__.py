"""Synthetic field generators for testing and experimentation."""

from .registry import (
    GENERATOR_REGISTRY,
    GeneratorInfo,
    register_generator,
    generate,
    list_generators,
)

# Import generators to register them
from . import generators
