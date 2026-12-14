"""Train a tabular classifier or the head of a frozen ImageNet encoder."""

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from torch import nn

from .classifiers import fit_classical, search_params
from .local_color_features import lesion_canvas
from .networks import BACKBONES, IMAGE_MEAN, IMAGE_SIZE, frozen_embeddings, normalize_frames, prepare_images, train_network
from .preprocessing import ROOT, color_features, prepare_frame, read_image, read_mask


LABELS = ("1 цвет", "Более 1 цвета")


def encode(backbone, frames):
    build, weights, head = BACKBONES[backbone]
    hub = ROOT / "models" / "backbones"
    checkpoint = hub / "checkpoints" / weights.url.rsplit("/", 1)[-1]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing ImageNet checkpoint: {checkpoint}")
    torch.hub.set_dir(str(hub))
    encoder = build(weights=weights).eval()
    setattr(encoder, head, nn.Identity())
    return frozen_embeddings(encoder, frames)


def shared_full_frame(image, recipe):
    if recipe.get("mask", True):
        raise ValueError("The shared full-frame recipe requires mask=false")
    corrected, _ = prepare_frame(image, None, recipe)
    canvas, valid = lesion_canvas(corrected, None, IMAGE_SIZE)
    fill = np.array([round(channel * 255) for channel in IMAGE_MEAN], dtype=np.uint8)
    return np.where(valid[..., None], canvas, fill)


def neural_frames(data, rows, recipe):
    if recipe.get("shared_frame", False):
        return normalize_frames([shared_full_frame(read_image(data / "images" / row["image"]), recipe) for row in rows])
    # The fixed no-filter backbone recipe uses the original-resolution masked crop.
    def mask_loader(row, size):
        return read_mask(data, row, size) if recipe.get("mask", True) else Image.new("L", size, 255)

    if recipe.get("filters") or recipe.get("lighting"):
        raise ValueError("Filtered RGB backbone input requires the shared full-frame recipe")
    return prepare_images(data / "images", rows, mask_loader=mask_loader)


def fit(spec, X, y, train, val, names, seed, threads):
    if spec["family"] == "neural":
        if spec["params"].get("freeze", "frozen") != "frozen":
            raise ValueError("Only frozen image encoders are supported in this project")
        model, center, scale, best, history = train_network(
            "hybrid", X, y, train, spec["params"], spec.get("epochs", 28), seed, val, return_checkpoint=True)
        return {"model": model, "center": center, "scale": scale, "best_step": best, "history": history}
    stats = [i for i, name in enumerate(names) if "_hist_" not in name]
    model, best = fit_classical(spec["family"], spec["params"], X, y, train, val, seed, threads, stats,
                               max_trees=spec.get("trees"))
    return {"model": model, "best_step": best}


def probabilities(bundle, X):
    model = bundle["model"]
    if "center" in bundle:
        with torch.inference_mode():
            return model((X - bundle["center"]) / bundle["scale"]).sigmoid().numpy()
    return model.predict_proba(X)[:, 1]


def sample(trial, spec):
    family = spec["family"]
    if family == "neural":
        params = {"width": trial.suggest_categorical("width", [32, 64, 128]),
                  "dropout": trial.suggest_float("dropout", .10, .50),
                  "learning_rate": trial.suggest_float("learning_rate", .0002, .004, log=True),
                  "weight_decay": trial.suggest_float("weight_decay", .0001, .03, log=True)}
        return {**spec, "params": params}
    params = search_params(trial, family)
    if family in {"catboost_tpe", "xgb_depthwise", "xgb_lossguide", "random_forest", "extra_trees"}:
        trees = trial.suggest_int("trees", 24, 240, step=12)
        return {**spec, "params": params, "trees": trees}
    return {**spec, "params": params}


def infer(bundle, image, mask, *, confidence: Literal["predicted", 0, 1] | None = None):
    if confidence is not None and confidence != "predicted" and (type(confidence) is not int or confidence not in (0, 1)):
        raise ValueError("confidence must be 'predicted', 0 or 1")
    recipe = bundle["recipe"]
    if "preprocessing" in recipe:
        recipe = {"mask": recipe["region"] != "full_frame", "space": recipe["feature_space"],
                  "bins": recipe["hist_bins"], "grid": recipe["grid"][0], "max_side": recipe["max_side"],
                  "filters": recipe["preprocessing"]}
    if recipe.get("mask", True) and mask is None:
        raise ValueError("This model requires a YOLO mask")
    mask = mask if recipe.get("mask", True) else None
    vector, names = color_features(image, mask, recipe)
    if bundle["feature_names"] != names:
        raise ValueError("Feature order differs from the saved model")
    X = vector[None, :]
    if "backbone" in bundle:
        if recipe.get("shared_frame", False):
            frame = normalize_frames([shared_full_frame(image, recipe)])
        else:
            frame = prepare_images(Path(), [{"source_id": "input"}], image_loader=lambda _: image.copy(),
                                   mask_loader=lambda _, size: mask or Image.new("L", size, 255))
        X = torch.cat((encode(bundle["backbone"], frame), torch.from_numpy(X)), dim=1)
    p = float(probabilities(bundle, X)[0])
    class_id = int(bundle["model"].predict(X)[0]) if bundle.get("family") == "random_forest" and "preprocessing" in bundle["recipe"] else int(p > .5)
    result = {"class_id": class_id, "label": LABELS[class_id], "p_more_than_one": p}
    if confidence is not None:
        target = class_id if confidence == "predicted" else confidence
        result["confidence"] = {"class_id": target, "label": LABELS[target], "score": p if target == 1 else 1.0 - p}
    return result
