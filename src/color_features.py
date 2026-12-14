"""Global color features and aggregates of local color statistics."""

from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image
from .local_color_features import LocalColorConfig, lesion_canvas, tile_color_statistics


FEATURE_MAX_SIDE = 768


@dataclass(frozen=True)
class ColorFeatureConfig:
    spaces: tuple[str, ...] = ("rgb", "hsv", "lab")
    hist_bins: int = 16
    quantiles_percent: tuple[int, ...] = (10, 50, 90)
    mean: bool = True
    std: bool = True
    max_side: int = FEATURE_MAX_SIDE
    local: LocalColorConfig | None = None

    def __post_init__(self):
        spaces, quantiles = tuple(self.spaces), tuple(self.quantiles_percent)
        if not spaces or len(set(spaces)) != len(spaces) or any(s not in ("rgb", "hsv", "lab") for s in spaces):
            raise ValueError("spaces must contain unique values from rgb, hsv and lab")
        if any(type(q) is not int or not 0 <= q <= 100 for q in quantiles) or len(set(quantiles)) != len(quantiles):
            raise ValueError("quantiles_percent must contain unique integers between 0 and 100")
        if type(self.hist_bins) is not int or self.hist_bins < 0:
            raise ValueError("hist_bins must be a nonnegative integer")
        if type(self.max_side) is not int or self.max_side < 1:
            raise ValueError("max_side must be a positive integer")
        if type(self.mean) is not bool or type(self.std) is not bool:
            raise ValueError("mean and std must be boolean")
        if not (self.hist_bins or quantiles or self.mean or self.std):
            raise ValueError("Select at least one feature per channel")
        if self.local is not None and not isinstance(self.local, LocalColorConfig):
            raise ValueError("local must be a LocalColorConfig")
        object.__setattr__(self, "spaces", spaces)
        object.__setattr__(self, "quantiles_percent", quantiles)

    @property
    def count(self):
        global_count = 3 * len(self.spaces) * (self.hist_bins + len(self.quantiles_percent) + self.mean + self.std)
        return global_count + (self.local.count if self.local else 0)


DEFAULT_COLOR_FEATURES = ColorFeatureConfig()


def extract_color_features(image, mask_image=None, mask_path=None, *, config=DEFAULT_COLOR_FEATURES):
    """Compute the same color features over a masked region or the full image."""
    return extract_color_feature_sets(image, mask_image, mask_path, configs={"features": config})["features"]


def extract_color_feature_sets(image, mask_image, mask_path, *, configs):
    """Share color conversions and statistics across feature variants of one image."""
    if mask_image is not None and image.size != mask_image.size:
        raise ValueError(f"Image/mask size mismatch: {mask_path}")
    max_sides = {config.max_side for config in configs.values()}
    if len(max_sides) != 1:
        raise ValueError("Batch extraction requires the same max_side for all variants")
    canvases, local_features = {}, {}
    for config in dict.fromkeys(config.local for config in configs.values() if config.local):
        if config.canvas_side not in canvases:
            canvases[config.canvas_side] = lesion_canvas(image, mask_image, config.canvas_side)
        local_features[config] = tile_color_statistics(*canvases[config.canvas_side], config)

    # Bound feature-extraction RAM for originals up to 6701 x 4440 pixels.
    max_side = max_sides.pop()
    image = image.copy() if max(image.size) > max_side else image
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    rgb = np.asarray(image)
    mask = (np.asarray(mask_image.resize(image.size, Image.Resampling.NEAREST)) > 0
            if mask_image is not None else np.ones(rgb.shape[:2], dtype=bool))
    if not mask.any():
        raise ValueError(f"Invalid/empty mask: {mask_path}")
    pixel_count = int(mask.sum())
    cv_mask = np.ascontiguousarray(mask).view(np.uint8) if mask_image is not None else None
    transformations = {"rgb": lambda: rgb,
                       "hsv": lambda: cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV),
                       "lab": lambda: cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)}
    by_space = {}
    for space in dict.fromkeys(space for config in configs.values() for space in config.spaces):
        relevant = [config for config in configs.values() if space in config.spaces]
        bins = sorted({config.hist_bins for config in relevant if config.hist_bins})
        quantiles = sorted({q for config in relevant for q in config.quantiles_percent})
        channels = transformations[space]()
        use_mean = any(config.mean for config in relevant)
        use_std = any(config.std for config in relevant)
        for channel in range(3):
            levels = 179 if space == "hsv" and channel == 0 else 255
            statistics = {}
            if pixel_count <= 2**24:
                weights = cv2.calcHist([channels], [channel], cv_mask, [levels + 1],
                                       [0, levels + 1]).ravel().astype(np.int64)
            else:
                # Large custom resolutions can exceed the exact integer range of float32.
                plane = channels[..., channel]
                raw = plane.ravel() if cv_mask is None else plane[mask]
                weights = np.bincount(raw, minlength=levels + 1)
            normalized = np.arange(levels + 1) / levels
            if use_mean or use_std:
                mean = np.dot(weights, normalized) / pixel_count
                if use_mean:
                    statistics["mean"] = mean
                if use_std:
                    if np.count_nonzero(weights) == 1:
                        # Preserve the original floating-point behavior on constant channels.
                        plane = channels[..., channel]
                        pixels = (plane.ravel() if cv_mask is None else plane[mask]) / levels
                        statistics["std"] = pixels.std()
                    else:
                        statistics["std"] = np.sqrt(np.dot(weights, np.square(normalized - mean)) / pixel_count)
            if quantiles:
                # Integer order statistics recover NumPy's linear quantiles without
                # repeatedly partitioning the entire array of normalized pixels.
                positions = (pixel_count - 1) * (np.asarray(quantiles) / 100)
                lo = np.floor(positions).astype(int)
                hi = np.ceil(positions).astype(int)
                counts = np.cumsum(weights)
                a = normalized[np.searchsorted(counts, lo, side="right")]
                b = normalized[np.searchsorted(counts, hi, side="right")]
                fraction = positions - lo
                values = np.where(fraction < .5, a + fraction * (b - a), b - (1 - fraction) * (b - a))
                statistics.update({f"q{q}": value for q, value in zip(quantiles, values)})
            if bins:
                # The lossless 8-bit frequency table makes arbitrary bin counts cheap.
                histograms = {b: np.histogram(normalized, bins=b, range=(0, 1), weights=weights)[0] / pixel_count
                              for b in bins}
            else:
                histograms = {}
            by_space[space, channel] = statistics, histograms

    extracted = {}
    for name, config in configs.items():
        names, values = [], []
        statistics = (["mean"] * config.mean + ["std"] * config.std
                      + [f"q{q}" for q in config.quantiles_percent])
        for space in config.spaces:
            for channel in range(3):
                calculated, histograms = by_space[space, channel]
                names.extend(f"{space}_{channel}_{stat}" for stat in statistics)
                values.extend(calculated[stat] for stat in statistics)
                if config.hist_bins:
                    names.extend(f"{space}_{channel}_hist_{i}" for i in range(config.hist_bins))
                    values.extend(histograms[config.hist_bins])
        vector = np.array(values, dtype=np.float32)
        if config.local:
            names.extend(config.local.names)
            vector = np.concatenate((vector, local_features[config.local]))
        extracted[name] = vector, names
    return extracted


PERCENTILES = (10, 25, 50, 75, 90)


def global_block(vector, space, bins):
    values = vector.reshape(3, len(PERCENTILES) + bins)
    p10, p25, p50, p75, p90 = values[:, :len(PERCENTILES)].T
    stats = np.column_stack((p50, p75 - p25, p10, p90)).ravel()
    names = [f"{space}_{c}_{s}" for c in range(3) for s in ("median", "iqr", "p10", "p90")]
    if bins:
        stats = np.concatenate((stats, values[:, len(PERCENTILES):].ravel()))
        names.extend(f"{space}_{c}_hist_{i}" for c in range(3) for i in range(bins))
    return stats, names


def intercell_spread(rgb, keep, config):
    medians = tile_color_statistics(rgb, keep, config).reshape(-1, 3)
    medians = medians[(medians >= 0).all(axis=1)]
    if len(medians) < 2:
        return np.full(6, np.nan, dtype=np.float32), len(medians)
    p25, p75 = np.quantile(medians, [.25, .75], axis=0)
    return np.concatenate((medians.std(axis=0), p75 - p25)).astype(np.float32), len(medians)
