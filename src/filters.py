"""Composable RGB filters used in the image-processing experiments."""

import math

import cv2
import numpy as np


def odd_kernel(size):
    if type(size) is not int or size < 3 or size % 2 == 0:
        raise ValueError("Kernel size must be an odd integer of at least 3")
    return size


def nonnegative(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Filter parameter must be finite and nonnegative")
    return value


def gaussian(rgb, kernel=5, sigma=1.0):
    size = odd_kernel(kernel)
    return cv2.GaussianBlur(rgb, (size, size), nonnegative(sigma))


def median(rgb, kernel=3):
    return cv2.medianBlur(rgb, odd_kernel(kernel))


def bilateral(rgb, diameter=7, sigma_color=35, sigma_space=5):
    if type(diameter) is not int or diameter < 1:
        raise ValueError("Bilateral diameter must be a positive integer")
    return cv2.bilateralFilter(rgb, diameter, nonnegative(sigma_color), nonnegative(sigma_space))


def clahe(rgb, clip_limit=2.0, tiles=8):
    if type(tiles) is not int or tiles < 1 or nonnegative(clip_limit) == 0:
        raise ValueError("CLAHE tiles and clip_limit must be positive")
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tiles, tiles)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def unsharp(rgb, kernel=5, sigma=1.0, amount=0.5):
    amount = nonnegative(amount)
    return cv2.addWeighted(rgb, 1 + amount, gaussian(rgb, kernel, sigma), -amount, 0)


def luma_stretch(rgb, lower=2.0, upper=98.0, blend=0.35):
    if not 0 <= lower < upper <= 100 or not 0 <= blend <= 1:
        raise ValueError("Invalid luminance percentiles or blend")
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    light = lab[:, :, 0].astype(np.float32)
    lo, hi = np.percentile(light, (lower, upper))
    if hi <= lo:
        return rgb.copy()
    stretched = np.clip((light - lo) * (255.0 / (hi - lo)), 0, 255)
    lab[:, :, 0] = np.rint((1 - blend) * light + blend * stretched).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


FILTERS = {"gaussian": gaussian, "median": median, "bilateral": bilateral, "clahe": clahe,
           "unsharp": unsharp, "luma_stretch": luma_stretch}


def apply_filter_chain(rgb, steps):
    if not isinstance(steps, (list, tuple)) or not steps:
        raise ValueError("Specify at least one filter in an ordered list")
    result = rgb
    for step in steps:
        if not isinstance(step, dict) or not isinstance(step.get("filter"), str) or step["filter"] not in FILTERS:
            raise ValueError(f"Unknown filter in {step!r}; available: {', '.join(FILTERS)}")
        name = step["filter"]
        arguments = {key: value for key, value in step.items() if key != "filter"}
        try:
            result = FILTERS[name](result, **arguments)
        except (TypeError, ValueError, cv2.error) as error:
            raise ValueError(f"Invalid settings for {name}: {arguments}") from error
    return result


def lighting_adjustment(rgb, keep, name):
    recipe = LIGHTING[name]

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    light = lab[..., 0].astype(np.float32)
    center = float(np.median(light[keep]))
    limit = recipe["max_shift"]
    if name == "median_shift":
        correction = np.clip(recipe["target"] - center, -limit, limit)
    else:
        height, width = keep.shape
        scale = min(1., recipe["field_side"] / max(width, height))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        sigma = recipe["sigma_fraction"] * max(size)
        weight = keep.astype(np.float32)
        numerator = cv2.resize(light * weight, size, interpolation=cv2.INTER_AREA)
        denominator = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)
        numerator = cv2.GaussianBlur(numerator, (0, 0), sigma)
        denominator = cv2.GaussianBlur(denominator, (0, 0), sigma)
        field = np.divide(numerator, denominator, out=np.full_like(numerator, center), where=denominator > .01)
        field = cv2.resize(field, (width, height), interpolation=cv2.INTER_LINEAR)
        correction = np.clip(recipe["strength"] * (center - field), -limit, limit)
    if not np.any(correction):
        return rgb
    lab[..., 0] = np.rint(np.clip(light + correction, 0, 255)).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


LIGHTING = {
    "median_shift": {"target": 128, "max_shift": 31},
    "shading": {"field_side": 128, "sigma_fraction": .075, "strength": .50, "max_shift": 32},
}
