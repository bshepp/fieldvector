"""
Synthetic field generators.

Each generator returns a 2D numpy array of shape (size, size).
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from .registry import register_generator


@register_generator(
    "gaussian_random",
    default_params={"size": 128, "correlation_length": 10, "seed": None},
    description="White noise smoothed with Gaussian filter",
)
def gaussian_random(size=128, correlation_length=10, seed=None):
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((size, size))
    return gaussian_filter(noise, sigma=correlation_length)


@register_generator(
    "perlin",
    default_params={"size": 128, "octaves": 4, "seed": None},
    description="Multi-octave Perlin-like noise from summed interpolated coarse grids",
)
def perlin(size=128, octaves=4, seed=None):
    rng = np.random.default_rng(seed)
    result = np.zeros((size, size))
    for i in range(octaves):
        freq = 2 ** (i + 2)
        amplitude = 1.0 / (2**i)
        # Generate coarse noise and zoom up
        coarse = rng.standard_normal((freq, freq))
        # Interpolate to full size using scipy zoom
        from scipy.ndimage import zoom

        scale = size / freq
        layer = zoom(coarse, scale, order=3)
        # Trim to exact size in case of rounding
        layer = layer[:size, :size]
        result += amplitude * layer
    return result


@register_generator(
    "gradient",
    default_params={"size": 128, "angle": 0.0, "slope": 1.0},
    description="Linear ramp field",
)
def gradient(size=128, angle=0.0, slope=1.0):
    y, x = np.mgrid[0:size, 0:size]
    # Normalize coordinates to [0, 1]
    x = x / (size - 1)
    y = y / (size - 1)
    return slope * (x * np.cos(angle) + y * np.sin(angle))


@register_generator(
    "sine_2d",
    default_params={"size": 128, "frequency": 0.1, "angle": 0.0, "amplitude": 1.0},
    description="2D sinusoidal field",
)
def sine_2d(size=128, frequency=0.1, angle=0.0, amplitude=1.0):
    y, x = np.mgrid[0:size, 0:size]
    return amplitude * np.sin(
        2 * np.pi * frequency * (x * np.cos(angle) + y * np.sin(angle))
    )


@register_generator(
    "spots",
    default_params={"size": 128, "n_spots": 10, "spot_radius": 5, "seed": None},
    description="Random Gaussian blobs on zero background",
)
def spots(size=128, n_spots=10, spot_radius=5, seed=None):
    rng = np.random.default_rng(seed)
    result = np.zeros((size, size))
    y, x = np.mgrid[0:size, 0:size]
    for _ in range(n_spots):
        cx = rng.uniform(0, size)
        cy = rng.uniform(0, size)
        blob = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * spot_radius**2))
        result += blob
    return result


@register_generator(
    "step_edge",
    default_params={
        "size": 128,
        "position": 0.5,
        "angle": 0.0,
        "low_value": 0.0,
        "high_value": 1.0,
    },
    description="Sharp boundary between two regions",
)
def step_edge(size=128, position=0.5, angle=0.0, low_value=0.0, high_value=1.0):
    y, x = np.mgrid[0:size, 0:size]
    x_norm = x / (size - 1)
    y_norm = y / (size - 1)
    projected = x_norm * np.cos(angle) + y_norm * np.sin(angle)
    result = np.where(projected >= position, high_value, low_value)
    return result


@register_generator(
    "checkerboard",
    default_params={
        "size": 128,
        "square_size": 16,
        "low_value": 0.0,
        "high_value": 1.0,
    },
    description="Regular checkerboard grid pattern",
)
def checkerboard(size=128, square_size=16, low_value=0.0, high_value=1.0):
    y, x = np.mgrid[0:size, 0:size]
    pattern = ((x // square_size) + (y // square_size)) % 2
    return np.where(pattern == 0, low_value, high_value)


@register_generator(
    "white_noise",
    default_params={"size": 128, "mean": 0.0, "std": 1.0, "seed": None},
    description="Uncorrelated Gaussian noise",
)
def white_noise(size=128, mean=0.0, std=1.0, seed=None):
    rng = np.random.default_rng(seed)
    return rng.normal(loc=mean, scale=std, size=(size, size))
