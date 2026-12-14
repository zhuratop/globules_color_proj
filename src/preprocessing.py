"""Prepare one image, the selected color vector and the optional YOLO mask."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .color_features import ColorFeatureConfig, PERCENTILES, extract_color_features, global_block, intercell_spread
from .filters import apply_filter_chain, lighting_adjustment
from .local_color_features import LocalColorConfig, lesion_canvas
from .progress_utils import Progress


ROOT = Path(__file__).resolve().parent.parent
CANVAS_SIDE = 128
MARKER = "__subclass_aug__"
DIRECT = {name: (getattr(Image.Transpose, operation),) for name, operation in (
    ("rot90", "ROTATE_90"), ("rot180", "ROTATE_180"), ("rot270", "ROTATE_270"),
    ("flip_h", "FLIP_LEFT_RIGHT"), ("flip_v", "FLIP_TOP_BOTTOM"))}
COMBINED = {f"rot90_{name}": DIRECT["rot90"] + DIRECT[name] for name in ("flip_h", "flip_v")}
TRANSFORMS = {**DIRECT, **COMBINED}


def read_image(path):
    with Image.open(path) as handle:
        return handle.convert("RGB")


def read_mask(data, row, size):
    with Image.open(data / "masks" / (row["source_id"] + ".png")) as handle:
        mask = handle.convert("L")
    if row["is_augmented"]:
        action = Path(row["image"]).stem.rsplit(MARKER, 1)[1]
        for step in TRANSFORMS[action]:
            mask = mask.transpose(step)
    if mask.size != size or not mask.getbbox():
        raise ValueError(f"Empty mask or different image/mask sizes: {row['image']}")
    return mask


def prepare_frame(image, mask, recipe):
    if mask is not None and (mask.size != image.size or not mask.getbbox()):
        raise ValueError("Empty mask or different image/mask sizes")
    image = image.copy()
    side = recipe.get("max_side", 768)
    image.thumbnail((side, side), Image.Resampling.LANCZOS)
    if mask is not None:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
        if not mask.getbbox():
            raise ValueError("Mask disappeared after resizing")
    if recipe.get("filters"):
        image = Image.fromarray(apply_filter_chain(np.asarray(image), recipe["filters"]))
    if recipe.get("lighting"):
        rgb = np.asarray(image)
        keep = np.ones(rgb.shape[:2], dtype=bool) if mask is None else np.asarray(mask) > 0
        image = Image.fromarray(lighting_adjustment(rgb, keep, recipe["lighting"]))
    return image, mask


def color_features(image, mask, recipe):
    image, mask = prepare_frame(image, mask, recipe)
    bins = recipe.get("bins", 16)
    if recipe.get("feature_set") == "raw":
        settings = {"spaces": ["rgb", "hsv", "lab"], "hist_bins": bins, **recipe.get("color", {})}
        if settings.get("local"):
            settings["local"] = LocalColorConfig(**settings["local"])
        return extract_color_features(image, mask, config=ColorFeatureConfig(**settings))
    space = recipe.get("space", "lab")
    config = ColorFeatureConfig(spaces=(space,), hist_bins=bins, quantiles_percent=PERCENTILES, mean=False, std=False)
    values, _ = extract_color_features(image, mask, config=config)
    values, names = global_block(values, space, bins)
    grid = recipe.get("grid", 16)
    if grid:
        if grid < 1 or CANVAS_SIDE % grid:
            raise ValueError("grid must divide the 128 px canvas")
        cell = CANVAS_SIDE // grid
        local = LocalColorConfig(canvas_side=CANVAS_SIDE, tile_size=cell, spaces=("lab",),
                                 quantiles_percent=(50,), mean=False, std=False, min_pixels=max(1, cell**2 // 4))
        canvas, keep = lesion_canvas(image, mask, CANVAS_SIDE)
        spread, count = intercell_spread(canvas, keep, local)
        if count < 2:
            spread.fill(0)
        values = np.concatenate((values, spread))
        names += [f"grid{grid}_{stat}_lab_{c}" for stat in ("std", "iqr") for c in range(3)]
    return values, names


def feature_matrix(data, rows, recipe):
    progress = Progress("Color features", len(rows))
    vectors = []
    for index, row in enumerate(rows, 1):
        image = read_image(data / "images" / row["image"])
        mask = read_mask(data, row, image.size) if recipe.get("mask", True) else None
        vector, names = color_features(image, mask, recipe)
        vectors.append(vector)
        progress.update(index, row["source_id"])
    matrix = np.stack(vectors)
    if not np.isfinite(matrix).all():
        raise ValueError("Feature matrix contains non-finite values")
    return matrix, names


def build_mask(image, weights=ROOT / "models" / "mask_builder_yolo.pt", device="cpu"):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    results = model.predict(source=np.asarray(image)[:, :, ::-1].copy(), device=device,
                            retina_masks=True, save=False, verbose=False)
    mask = np.zeros((image.height, image.width), dtype=np.uint8)
    if results and results[0].masks is not None:
        for polygon in results[0].masks.xy:
            points = np.asarray(polygon, dtype=np.int32)
            if len(points) >= 3:
                cv2.fillPoly(mask, [points], 255)
    if not mask.any():
        raise RuntimeError("YOLO did not produce a non-empty segmentation mask")
    return Image.fromarray(mask)


def overlay(image, mask, opacity=.35):
    if image.size != mask.size or not 0 <= opacity <= 1:
        raise ValueError("Image and mask sizes must match; opacity must be between 0 and 1")
    mask = mask.point(lambda x: 255 if x > 0 else 0)
    blue = Image.new("RGB", image.size, (90, 200, 255))
    return Image.blend(image, Image.composite(blue, image, mask), opacity)
