"""Input volumes and sampling coordinates. File order is ZYX, network order XYZ."""

import math
from pathlib import Path

import numpy as np
import torch


def load_volume(path, shape=None):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        data = np.load(path, allow_pickle=False)
        if shape is not None and tuple(shape) != data.shape:
            raise ValueError("The requested shape does not match the .npy header.")
    elif shape is not None:
        data = np.fromfile(path, dtype="<f4")
        if path.stat().st_size != 4 * math.prod(shape):
            raise ValueError("Raw file size does not match its float32 ZYX shape.")
        data = data.reshape(shape)
    else:
        raise ValueError("Provide --shape Z Y X for a raw little-endian float32 input.")
    if data.ndim != 3 or not data.size or not np.issubdtype(data.dtype, np.number) or np.iscomplexobj(data):
        raise ValueError("Expected a nonempty, real-valued ZYX volume.")
    data = np.asarray(data, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("The input volume must contain finite float32 values.")
    return data


def coordinates(z, y, x, shape):
    axes = []
    for axis, extent in zip((x, y, z), reversed(shape)):
        axis = np.asarray(axis, dtype=np.float32)
        axes.append(2 * axis / (extent - 1) - 1 if extent > 1 else np.zeros_like(axis))
    return torch.from_numpy(np.stack(axes, axis=-1).astype(np.float32, copy=False))


def training_data(data, is_reference, scale):
    shape = data.shape if is_reference else tuple(extent * scale for extent in data.shape)
    stride = (slice(None, None, scale),) * 3
    low_resolution = data[stride] if is_reference else data
    minimum, maximum = float(data.min()), float(data.max())
    values = low_resolution.flatten()
    values -= minimum
    if maximum != minimum:
        values *= np.float32(2 / (maximum - minimum))
        values -= 1
    z, y, x = np.meshgrid(*(np.arange(0, size, scale) for size in shape), indexing="ij")
    xyz = coordinates(z.ravel(), y.ravel(), x.ravel(), shape)
    return xyz, torch.from_numpy(values[:, None]), shape, (minimum, maximum)


def coordinate_batches(shape, chunk):
    z_size, y_size, x_size = shape
    count = z_size * y_size * x_size
    for start in range(0, count, chunk):
        stop = min(count, start + chunk)
        index = np.arange(start, stop)
        yield slice(start, stop), coordinates(index // (y_size * x_size), index // x_size % y_size,
                                              index % x_size, shape)
