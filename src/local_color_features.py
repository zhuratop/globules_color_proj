"""Color statistics of square tiles inside a normalized lesion mask."""

from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class LocalColorConfig:
    tile_size: int = 32
    canvas_side: int = 128
    spaces: tuple[str, ...] = ("bgr", "hsv")
    quantiles_percent: tuple[int, ...] = (10, 50, 90)
    mean: bool = True
    std: bool = True
    min_pixels: int = 4

    def __post_init__(self):
        sizes = (self.tile_size, self.canvas_side, self.min_pixels)
        if any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("tile_size, canvas_side and min_pixels must be positive integers")
        if self.canvas_side % self.tile_size or self.min_pixels > self.tile_size**2:
            raise ValueError("Tiles must divide the canvas, and min_pixels must fit in a tile")
        spaces, quantiles = tuple(self.spaces), tuple(self.quantiles_percent)
        if not spaces or len(set(spaces)) != len(spaces) or set(spaces) - {"bgr", "hsv", "lab"}:
            raise ValueError("Local spaces must contain unique values from bgr, hsv and lab")
        if (len(set(quantiles)) != len(quantiles)
                or any(type(q) is not int or not 0 <= q <= 100 for q in quantiles)):
            raise ValueError("Local quantiles must be unique integers between 0 and 100")
        if type(self.mean) is not bool or type(self.std) is not bool or not (self.mean or self.std or quantiles):
            raise ValueError("Select at least one local statistic")
        object.__setattr__(self, "spaces", spaces)
        object.__setattr__(self, "quantiles_percent", quantiles)

    @property
    def tiles_per_side(self):
        return self.canvas_side // self.tile_size

    @cached_property
    def names(self):
        statistics = (["mean"] * self.mean + ["std"] * self.std
                      + [f"q{q}" for q in self.quantiles_percent])
        return tuple(
            f"tile{self.tile_size}_y{y}_x{x}_{space}_{channel}_{stat}"
            for y in range(self.tiles_per_side) for x in range(self.tiles_per_side)
            for space in self.spaces for channel in space for stat in statistics
        )

    @property
    def count(self):
        return self.tiles_per_side**2 * 3 * len(self.spaces) * (
            self.mean + self.std + len(self.quantiles_percent)
        )


def lesion_canvas(image, mask_image, side):
    """Resize the mask bounding box and center it on a square without stretching."""
    box = mask_image.getbbox() if mask_image is not None else (0, 0, *image.size)
    if box is None:
        raise ValueError("Cannot extract local statistics from an empty mask")
    width, height = box[2] - box[0], box[3] - box[1]
    scale = side / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    left, top = (side - size[0]) // 2, (side - size[1]) // 2
    rgb = np.zeros((side, side, 3), dtype=np.uint8)
    mask = np.zeros((side, side), dtype=bool)
    region = np.s_[top:top + size[1], left:left + size[0]]
    rgb[region] = np.asarray(image.crop(box).resize(size, Image.Resampling.LANCZOS))
    mask[region] = (True if mask_image is None else
                    np.asarray(mask_image.crop(box).resize(size, Image.Resampling.NEAREST)) > 0)
    return rgb, mask


def tile_color_statistics(rgb, mask, config):
    size, across = config.tile_size, config.tiles_per_side
    data = {"bgr": rgb[..., ::-1]}
    if "hsv" in config.spaces:
        data["hsv"] = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    if "lab" in config.spaces:
        data["lab"] = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    pixels = np.concatenate([data[space] for space in config.spaces], axis=-1)
    scale = np.concatenate([[179, 255, 255] if space == "hsv" else [255] * 3 for space in config.spaces])

    def tiles(array):
        return array.reshape(across, size, across, size, -1).transpose(0, 2, 1, 3, 4)

    pixels = tiles(pixels).reshape(across**2, size**2, -1)
    valid = tiles(mask).reshape(across**2, size**2, 1)
    count = valid.sum(axis=1)
    denominator = np.maximum(count, 1)
    stats = []
    if config.mean or config.std:
        mean = (pixels * valid).sum(axis=1) / denominator
        if config.mean:
            stats.append(mean)
        if config.std:
            variance = (np.square(pixels - mean[:, None, :]) * valid).sum(axis=1) / denominator
            stats.append(np.sqrt(variance))
    if config.quantiles_percent:
        ordered = np.sort(np.where(valid, pixels.astype(np.uint16), 256), axis=1)
        for q in config.quantiles_percent:
            position = (denominator - 1) * (q / 100)
            lo, hi = np.floor(position).astype(int), np.ceil(position).astype(int)
            lower = np.take_along_axis(ordered, lo[:, None, :], axis=1)[:, 0]
            upper = np.take_along_axis(ordered, hi[:, None, :], axis=1)[:, 0]
            stats.append(lower + (upper - lower) * (position - lo))
    values = np.stack(stats, axis=-1) / scale[None, :, None]
    values[count[:, 0] < config.min_pixels] = -1
    return values.astype(np.float32).ravel()
