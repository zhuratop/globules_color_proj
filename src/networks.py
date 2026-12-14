"""Frozen encoders and trainable classifier heads."""

from copy import deepcopy
from contextlib import nullcontext
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import f1_score
from torch import nn
from torchvision import models
from .early_stopping import PATIENCE


IMAGE_SIZE = 128


IMAGE_MEAN, IMAGE_STD = (.485, .456, .406), (.229, .224, .225)


def prepare_images(data, rows, image_loader=None, *, mask_loader=None):
    frames = []
    for index, row in enumerate(rows, 1):
        image = Image.open(data / row["image"]) if image_loader is None else image_loader(row)
        mask_context = (Image.open(data / row["mask"]) if mask_loader is None else
                        nullcontext(mask_loader(row, image.size)))
        with image, mask_context as mask_file:
            mask = mask_file.convert("L")
            bounds = mask.getbbox()
            if bounds is None or mask.size != image.size:
                raise ValueError(f"Invalid mask for {row['source_id']}")
            x0, y0, x1, y1 = bounds
            margin = max(1, round(.08 * max(x1 - x0, y1 - y0)))
            crop = (max(0, x0 - margin), max(0, y0 - margin), min(image.width, x1 + margin), min(image.height, y1 + margin))
            fill = tuple(round(channel * 255) for channel in IMAGE_MEAN)
            size = (IMAGE_SIZE, IMAGE_SIZE)
            cropped = image.convert("RGB").crop(crop)
            cropped_mask = mask.crop(crop)
            if image_loader is not None:
                # Imported RGB variants are still full frames at this point.
                cropped = Image.composite(cropped, Image.new("RGB", cropped.size), cropped_mask)
            rgb = ImageOps.pad(cropped, size, Image.Resampling.LANCZOS, color=fill)
            region = ImageOps.pad(cropped_mask, size, Image.Resampling.NEAREST, color=0)
            if region.getbbox() is None:
                raise ValueError(f"Mask disappeared during resize: {row['source_id']}")
            frame = Image.composite(rgb, Image.new("RGB", size, fill), region)
            frames.append(np.array(frame, dtype=np.uint8))
        if index % 50 == 0 or index == len(rows):
            print(f"Masked image crops: {index}/{len(rows)}", flush=True)
    return normalize_frames(frames)


def normalize_frames(frames):
    frames = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255
    return (frames - torch.tensor(IMAGE_MEAN)[None, :, None, None]) / torch.tensor(IMAGE_STD)[None, :, None, None]


def frozen_embeddings(model, frames):
    with torch.inference_mode():
        return torch.cat([model(batch) for batch in frames.split(32)], dim=0)


def build_network(family, shape, params):
    width, dropout = params["width"], params["dropout"]
    if family != "masked_cnn":
        return nn.Sequential(nn.Linear(shape[0], width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout),
                             nn.Linear(width, 1), nn.Flatten(0))
    layers = []
    in_channels = 3
    for channels in (width, width * 2, width * 4):
        layers.extend((nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
                       nn.BatchNorm2d(channels), nn.SiLU(), nn.MaxPool2d(2)))
        in_channels = channels
    layers.extend((nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Dropout(dropout),
                   nn.Linear(in_channels * 4, 1), nn.Flatten(0)))
    return nn.Sequential(*layers)


def train_network(family, X, y, train, params, max_epochs, seed, val=None, *, return_validation_predictions=False,
                  return_checkpoint=False):
    torch.manual_seed(seed)
    model = build_network(family, X.shape[1:], params)
    mean = scale = None
    if X.ndim == 2:
        mean, scale = X[train].mean(0), X[train].std(0, unbiased=False).clamp_min(1e-6)
        X = (X - mean) / scale
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    history = {"train_logloss": [], "val_logloss": []}
    best_loss, best_epoch, best_prob = float("inf"), 0, None
    if return_checkpoint and val is None:
        raise ValueError("Validation indices are required for checkpoint selection")
    target = torch.as_tensor(y, dtype=torch.float32)
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.
        shuffled = train[torch.randperm(len(train)).numpy()]
        for batch in np.array_split(shuffled, (len(shuffled) + 31) // 32):
            optimizer.zero_grad()
            loss = loss_fn(model(X[batch]), target[batch])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        history["train_logloss"].append(total_loss / len(train))
        if val is None:
            continue
        model.eval()
        with torch.inference_mode():
            logits = model(X[val])
            val_loss = loss_fn(logits, target[val]).item()
            history["val_logloss"].append(val_loss)
            if val_loss < best_loss:
                best_loss, best_epoch, best_prob = val_loss, epoch, logits.sigmoid().numpy()
                if return_checkpoint:
                    best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break
    if return_checkpoint:
        model.load_state_dict(best_state)
        return model.eval(), mean, scale, best_epoch, history
    if val is not None:
        predicted = best_prob > .5
        score = f1_score(y[val], predicted, average="macro", zero_division=0)
        return (score, best_epoch, predicted) if return_validation_predictions else (score, best_epoch)
    return model.eval(), mean, scale, history


BACKBONES = {
    "ResNet18": (models.resnet18, models.ResNet18_Weights.DEFAULT, "fc"),
    "ResNet34": (models.resnet34, models.ResNet34_Weights.DEFAULT, "fc"),
    "DenseNet121": (models.densenet121, models.DenseNet121_Weights.DEFAULT, "classifier"),
    "EfficientNet-B0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT, "classifier"),
    "MobileNetV3-Large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT, "classifier"),
}


CONFIGURATIONS = [dict(width=width, dropout=dropout, learning_rate=lr, weight_decay=decay)
                  for width, dropout, lr, decay in ((32, .25, .001, .006), (64, .30, .001, .01),
                                                    (128, .40, .0005, .02), (64, .45, .002, .02),
                                                    (32, .15, .0005, .002))]


MAX_EPOCHS = 28
