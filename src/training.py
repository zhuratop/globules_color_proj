"""Run a configured experiment, create a YOLO preview, or classify a single image."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re

import cv2
import joblib
import numpy as np
import optuna
import torch
from PIL import Image
from sklearn.metrics import f1_score

from .data import make_splits, read_dataset
from .evaluation import compare, report, summary, write_csv, write_predictions
from .model import encode, fit, infer, neural_frames, probabilities, sample
from .preprocessing import ROOT, build_mask, feature_matrix, overlay, read_image


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def evaluate_cv(spec, X, names, y, parts, seed, threads):
    predictions = np.full(len(y), np.nan)
    steps, scores = [], []
    for number, (fit_ids, stop, held) in enumerate(parts, 1):
        bundle = fit(spec, X, y, fit_ids, stop, names, seed + number, threads)
        predictions[held] = probabilities(bundle, X[held])
        steps.append(bundle["best_step"])
        scores.append(float(f1_score(y[held], predictions[held] > .5, average="macro", zero_division=0)))
    return predictions, steps, scores


def select(spec, X, names, y, parts, seed, threads, count, key, trials):
    if count == 0:
        p, steps, scores = evaluate_cv(spec, X, names, y, parts, seed, threads)
        trials.append((key, 1, float(np.mean(scores)), scores, steps, json.dumps(spec)))
        return spec, p, steps
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=8))
    outcomes = {}

    def objective(trial):
        candidate = sample(trial, spec)
        p, steps, scores = evaluate_cv(candidate, X, names, y, parts, seed, threads)
        value = float(np.mean(scores))
        outcomes[trial.number] = candidate, p, steps
        trials.append((key, trial.number + 1, value, scores, steps, json.dumps(candidate)))
        print(f"  {key} · {trial.number + 1}/{count} · CV Macro F1 {value:.4f}", flush=True)
        return value

    study.optimize(objective, n_trials=count)
    return outcomes[study.best_trial.number]


def run(args):
    config = read_json(args.config)
    seed, threads = config.get("seed", 42), args.threads
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = (args.data if args.data is not None else ROOT / config.get("data", "data")).resolve()
    output = args.output.resolve() if args.output else ROOT / "reports" / (
        datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f") + "_" + args.config.stem)
    output.mkdir(parents=True)
    print(f"Report: {output / 'report.html'}", flush=True)
    write_json(output / "config.json", config)

    model_catalog = read_json(ROOT / "configs" / "models.json")
    variants = config["variants"]
    count = args.trials if args.trials is not None else config.get("trials", 0)
    protocol = config.get("protocol", "frozen_nested")
    if count and protocol == "frozen_holdout":
        raise ValueError("Optuna requires an outer CV evaluation in this project")
    rows = read_dataset(data, require_masks=config.get("require_masks", True),
                        augment=config.get("augment", True), limit=args.limit_per_class_split)
    if protocol == "saved_nested" and args.limit_per_class_split is not None:
        raise ValueError("A saved split must be evaluated on its complete manifest")
    y, parts, final = make_splits(rows, protocol, seed, config.get("inner_val_fraction", .15),
                                  saved_path=data / "splits.csv")
    test = final[2]
    held = np.concatenate([ids for _, _, ids in parts])
    write_csv(output / "splits.csv", ("stage", "role", "source_id", "image", "label", "is_augmented"), (
        (stage, role, rows[i]["source_id"], rows[i]["image"], y[i], rows[i]["is_augmented"])
        for stage, (train, stop, evaluation) in enumerate([*parts, final], 1)
        for role, indices in (("train", train), ("inner_val", stop), ("evaluation", evaluation)) for i in indices))

    # Exclude unused derivatives of evaluation groups before any image processing.
    active = np.unique(np.concatenate([ids for part in [*parts, final] for ids in part]))
    active_rows = [rows[i] for i in active]
    all_predictions, metrics, selections, all_trials = {}, {}, {}, []
    for variant, overrides in variants.items():
        recipe = {**config.get("recipe", {}), **overrides}
        specs = {key: model_catalog[key] for key in config["models"]}
        features, names = feature_matrix(data, active_rows, recipe)
        color = np.zeros((len(rows), len(names)), dtype=np.float32)
        color[active] = features
        frames, encoded = None, {}
        for key, spec in specs.items():
            label = f"{variant}/{key}"
            print(f"Training {label}", flush=True)
            X = color
            if spec["family"] == "neural":
                if frames is None:
                    frames = neural_frames(data, active_rows, recipe)
                backbone = spec["backbone"]
                if backbone not in encoded:
                    encoded[backbone] = encode(backbone, frames)
                vectors = torch.cat((encoded[backbone], torch.from_numpy(features)), dim=1)
                X = torch.zeros((len(rows), vectors.shape[1]), dtype=vectors.dtype)
                X[active] = vectors
            chosen, p, steps = select(spec, X, names, y, parts, seed, threads, count, label, all_trials)
            final_seed = config.get("final_seed", seed + (1 if protocol == "frozen_holdout" else len(parts) + 1))
            bundle = fit(chosen, X, y, final[0], final[1], names, final_seed, threads)
            # A holdout uses the same fit/validation indices in both calls. Keep the
            # corresponding validation predictions from the very model tested.
            if protocol == "frozen_holdout":
                p[held] = probabilities(bundle, X[held])
                steps = [bundle["best_step"]]
            p[test] = probabilities(bundle, X[test])
            all_predictions[label] = p
            metrics[label] = summary(y, p, parts, test)
            selections[label] = {"spec": chosen, "cv_steps": steps, "test_step": bundle["best_step"],
                                 "training_curve": bundle.get("history")}
            file = re.sub(r"[^a-zA-Z0-9_-]", "_", label) + ".joblib"
            saved = {**bundle, "recipe": recipe, "feature_names": names, "family": spec["family"]}
            if "backbone" in spec:
                saved["backbone"] = spec["backbone"]
            joblib.dump(saved, output / file)
            selections[label]["model_file"] = file
            row = metrics[label]
            print(f"  Macro F1 selection={row['selection_f1']:.4f}, test={row['test']['f1_macro']:.4f}", flush=True)
            write_csv(output / "trials.csv", ("variant", "trial", "macro_f1", "fold_scores", "steps", "spec"), all_trials)

    baseline = config.get("baseline", next(iter(variants)))
    pairs = [(f"{variant}/{key}", f"{baseline}/{key}") for variant in variants if variant != baseline for key in config["models"]]
    comparisons = compare(y, all_predictions, pairs, parts, test, seed, config.get("permutations", 200_000))
    for name, ids in (("evaluation", held), ("test", test)):
        write_predictions(output / f"{name}_predictions.csv", rows, ids, all_predictions)
    results = {"name": config.get("name", args.config.stem), "protocol": protocol, "seed": seed,
               "counts": {"evaluation": len(held), "test": len(test)}, "metrics": metrics,
               "comparisons": comparisons, "selections": selections, "dataset": str(data)}
    write_json(output / "results.json", results)
    report(output / "report.html", results)
    print(f"Completed: {output / 'report.html'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    experiment = actions.add_parser("run")
    experiment.add_argument("--config", type=Path, required=True)
    experiment.add_argument("--data", type=Path)
    experiment.add_argument("--output", type=Path)
    experiment.add_argument("--threads", type=int, default=4)
    experiment.add_argument("--trials", type=int)
    experiment.add_argument("--limit-per-class-split", type=int, help="Small frozen subset for a smoke run")
    predict = actions.add_parser("predict")
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--model", type=Path, default=ROOT / "models" / "final_resnet18.joblib")
    predict.add_argument("--mask", type=Path)
    predict.add_argument("--confidence", nargs="?", const="predicted", choices=("predicted", "0", "1"),
                         help="Add the model score for the predicted class or for class 0 or 1")
    segment = actions.add_parser("mask")
    segment.add_argument("--image", type=Path, required=True)
    segment.add_argument("--output", type=Path, required=True)
    segment.add_argument("--overlay", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        if args.threads < 1 or (args.trials is not None and args.trials < 0):
            parser.error("Use positive threads and a nonnegative trial count")
        run(args)
        return
    image = read_image(args.image)
    if args.action == "predict":
        mask = None
        if args.mask:
            with Image.open(args.mask) as handle:
                mask = handle.convert("L")
        confidence = int(args.confidence) if args.confidence in ("0", "1") else args.confidence
        result = infer(joblib.load(args.model), image, mask, confidence=confidence)
        print(json.dumps(result, ensure_ascii=False))
    else:
        if "YOLO_CONFIG_DIR" not in os.environ:
            config_dir = ROOT / ".ultralytics"
            config_dir.mkdir(exist_ok=True)
            os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
        mask = build_mask(image)
        mask.save(args.output)
        if args.overlay:
            overlay(image, mask).save(args.overlay)


if __name__ == "__main__":
    main()
