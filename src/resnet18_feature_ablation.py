"""Compare the thirteen color feature recipes with the final frozen ResNet18."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch

from .color_features import ColorFeatureConfig, PERCENTILES, extract_color_feature_sets, global_block, intercell_spread
from .data import make_splits, read_dataset
from .evaluation import compare, summary, table, write_csv, write_predictions
from .local_color_features import LocalColorConfig, lesion_canvas
from .metrics import CLASS_NAMES
from .model import IMAGE_MEAN, IMAGE_SIZE, encode, fit, normalize_frames, probabilities
from .preprocessing import CANVAS_SIDE, ROOT, prepare_frame, read_image
from .progress_utils import Progress
from .training import evaluate_cv, read_json, write_json


BASE = "hist_8_local_8"
MODEL = "resnet18_final"
REFERENCE = "2026-12-12_19-36-27_final_resnet18"
METRICS = ("accuracy", "roc_auc", "macro_recall", "macro_specificity")
CLASS_METRICS = ("f1-score", "precision", "recall", "specificity")


def label(recipe):
    parts = [recipe["space"].upper() if recipe["space"] == "rgb" else "Lab"]
    if recipe["bins"]:
        parts.append(f"{recipe['bins']} бинов")
    if recipe["grid"]:
        parts.append(f"сетка {recipe['grid']}×{recipe['grid']}")
    return " + ".join(parts) if len(parts) > 1 else parts[0] + " · только статистики"


def inputs(data, rows, common, recipes):
    keys = {name: (recipe["space"], recipe["bins"]) for name, recipe in recipes.items()}
    configs = {key: ColorFeatureConfig(spaces=(key[0],), hist_bins=key[1], quantiles_percent=PERCENTILES,
                                      mean=False, std=False) for key in dict.fromkeys(keys.values())}
    grids = dict.fromkeys(recipe["grid"] for recipe in recipes.values() if recipe["grid"])
    for grid in grids:
        size = CANVAS_SIDE // grid
        grids[grid] = LocalColorConfig(canvas_side=CANVAS_SIDE, tile_size=size, spaces=("lab",),
                                       quantiles_percent=(50,), mean=False, std=False, min_pixels=max(1, size**2 // 4))
    fill = np.array([round(c * 255) for c in IMAGE_MEAN], dtype=np.uint8)
    vectors, names, frames = {k: [] for k in recipes}, {}, []
    progress = Progress("Shared CLAHE frames and feature sets", len(rows))
    for number, row in enumerate(rows, 1):
        frame, _ = prepare_frame(read_image(data / "images" / row["image"]), None, common)
        extracted = extract_color_feature_sets(frame, None, None, configs=configs)
        color = {key: global_block(values, *key) for key, (values, _) in extracted.items()}
        canvas, valid = lesion_canvas(frame, None, CANVAS_SIDE)
        picture, foreground = (canvas, valid) if IMAGE_SIZE == CANVAS_SIDE else lesion_canvas(frame, None, IMAGE_SIZE)
        frames.append(np.where(foreground[..., None], picture, fill))
        spreads = {}
        for grid, config in grids.items():
            vector, count = intercell_spread(canvas, valid, config)
            if count < 2:
                vector.fill(0)
            spreads[grid] = vector
        for key, recipe in recipes.items():
            vector, columns = color[keys[key]]
            grid = recipe["grid"]
            if grid:
                vector = np.concatenate((vector, spreads[grid]))
                columns = columns + [f"grid{grid}_{stat}_lab_{c}" for stat in ("std", "iqr") for c in range(3)]
            vectors[key].append(vector)
            names[key] = columns
        progress.update(number, row["source_id"])
    print("Encoding frozen ResNet18 once for all feature recipes", flush=True)
    embeddings = encode("ResNet18", normalize_frames(frames))
    return {name: np.stack(values) for name, values in vectors.items()}, names, embeddings


def render(output, result):
    metrics, recipes = result["metrics"], result["variants"]
    order = sorted(metrics, key=lambda k: -metrics[k]["selection_f1"])
    sections = []
    for split, title in (("evaluation", "CV"), ("test", "Test")):
        cv_columns = ("Средний Macro F1 по фолдам", "SD по фолдам") if split == "evaluation" else ()
        f1_title = "Macro F1 OOF" if split == "evaluation" else "Macro F1"
        sections += [f"<h2>{title} · общие метрики</h2>", table(("Вариант", "Цветовых признаков", *cv_columns, f1_title,
            "Accuracy", "ROC AUC", "Recall macro", "Специфичность macro", "Precision macro"), [
            (label(recipes[k]), m["color_features"],
             *([f"{m['selection_f1']:.4f}", f"{fold_sd(m):.4f}"] if split == "evaluation" else []),
             f"{m[split]['f1_macro']:.4f}", *(f"{m[split][field]:.4f}" for field in METRICS),
             f"{m[split]['classes']['macro avg']['precision']:.4f}") for k in order for m in (metrics[k],)])]
    sections += ["<h2>Метрики по классам</h2>", table(("Вариант", "Выборка", "Класс", "N", "F1", "Precision", "Recall", "Специфичность"), [
        (*record[:4], *(f"{value:.4f}" for value in record[4:])) for record in class_rows(metrics, recipes, order)]),
        "<h2>Метрики по фолдам</h2>", table(("Вариант", "Фолд", "Оригиналов", "Macro F1", "Accuracy", "ROC AUC",
            "Recall macro", "Специфичность macro", "Recall 1 цвет", "Recall 2+ цвета"), [
            (label(recipes[k]), i, int(fold["classes"]["macro avg"]["support"]),
             *(f"{fold[field]:.4f}" for field in ("f1_macro", *METRICS)),
             *(f"{fold['classes'][c]['recall']:.4f}" for c in CLASS_NAMES))
            for k in order for i, fold in enumerate(metrics[k]["folds"], 1)]),
        "<h2>Матрицы ошибок</h2><p>Положительный класс — «2+ цвета».</p>", table(("Вариант", "Выборка", "TN", "FP", "FN", "TP"), [
            (label(recipes[k]), title, *sum(metrics[k][split]["confusion_matrix"], []))
            for k in order for split, title in (("evaluation", "CV (OOF)"), ("test", "Test"))])]
    for split, title in (("evaluation", "CV"), ("test", "Test")):
        comparisons = {r["candidate"]: r for r in result["comparisons"][split]}
        sections += [f"<h2>Сравнения с итоговыми 42 признаками · {title}</h2>", table(
            ("Вариант", "Δ Macro F1, п.п.", "95% ДИ, п.п.", "p без поправки", "p Холма"), [
            (label(recipes[k]), f"{100*r['delta_macro_f1']:+.2f}", f"[{100*r['ci_low']:+.2f}; {100*r['ci_high']:+.2f}]",
             f"{r['p_value']:.5g}", f"{r['p_holm']:.5g}") for k in order if k in comparisons for r in (comparisons[k],)])]
    sections += ["<h2>Эпохи и обучающие кривые</h2>", table(("Вариант", "Лучшие эпохи CV", "Лучшая эпоха test", "Остановка test"), [
        (label(recipes[k]), m["cv_steps"], m["test_step"], len(m["training_curve"]["val_logloss"]))
        for k in order for m in (metrics[k],)])]
    base = result["reference_check"]
    intro = f"""<p>Тринадцать наборов цветовых признаков на итоговой архитектуре ResNet18 №9.
Для каждого набора заново обучалась MLP-голова с параметрами №9. У всех вариантов один замороженный
эмбеддинг из 512 компонент, полный кадр и CLAHE. Размер цветовой ветви менялся от 12 до 114 признаков.
Ранняя остановка выбирала эпоху по внутренней val каждого сохранённого разбиения.
CV — {result['counts']['oof']} оригиналов, test — {result['counts']['test']} оригиналов.</p>
<p>Базовые статистики — медиана, межквартильный размах, 10-й и 90-й перцентили каждого из трёх каналов.
Гистограмма добавляет 8, 16 или 32 доли пикселей на канал. Сетка 8×8 или 16×16 добавляет шесть признаков:
стандартное отклонение и межквартильный размах медианных цветов ячеек для трёх каналов Lab.
«Только статистики» относится к цветовой ветви, а эмбеддинг ResNet18 используется в каждом варианте.</p>
<p>Контроль — Lab + 8 бинов + сетка 8×8. Проверены вероятности контроля на полном test по исходному CSV.
Максимальное абсолютное расхождение {base['max_test_probability_difference']:.3g}.
Рейтинг по среднему Macro F1 трёх фолдов. Остальные метрики CV рассчитаны по OOF-прогнозам.</p>
<p>Сравнения с контролем используют парные перестановочные тесты и стратифицированный парный bootstrap.
Поправка Холма применена по 12 сравнениям отдельно для CV и test. Test уже использовался в прошлых экспериментах.</p>
<p><a href="metrics.csv">Метрики CSV</a> · <a href="class_metrics.csv">Метрики по классам CSV</a> ·
<a href="results.json">Полные метрики, настройки и кривые</a> ·
<a href="splits.csv">Разбиения</a> · <a href="evaluation_predictions.csv">OOF-прогнозы</a> ·
<a href="test_predictions.csv">Прогнозы test</a></p>"""
    title = "ResNet18 №9 · состав цветовых признаков"
    (output / "report.html").write_text(f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<title>{title}</title><style>body{{font:16px/1.5 system-ui;max-width:1200px;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse;width:100%;margin-bottom:1rem}}td,th{{padding:.4rem;border:1px solid #ccd7df}}
th{{background:#eaf2f7;text-align:left}}div{{overflow:auto}}</style><h1>{title}</h1>
{intro}<div>{''.join(sections)}</div></html>""", encoding="utf-8")


def fold_sd(metrics):
    return np.std([fold["f1_macro"] for fold in metrics["folds"]], ddof=1)


def class_rows(metrics, recipes, order):
    for key in order:
        for split, title in (("evaluation", "CV (OOF)"), ("test", "Test")):
            for c, class_name in zip(CLASS_NAMES, ("1 цвет", "2+ цвета")):
                row = metrics[key][split]["classes"][c]
                yield (label(recipes[key]), title, class_name, int(row["support"]), *(row[m] for m in CLASS_METRICS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    cv2.setNumThreads(args.threads)
    torch.set_num_threads(args.threads)
    config = read_json(ROOT / "configs" / "final_resnet18.json")
    spec = read_json(ROOT / "configs" / "models.json")[MODEL]
    reference = ROOT / "reports" / REFERENCE
    common = config["recipe"]
    recipes = {key: {**common, **values} for key, values in read_json(ROOT / "configs" / "features.json")["variants"].items()}
    if recipes[BASE] != common:
        raise ValueError("The baseline feature recipe differs from the final model")
    data = ROOT / config["data"]
    rows = read_dataset(data, require_masks=False)
    y, parts, final = make_splits(rows, config["protocol"], config["seed"], saved_path=data / "splits.csv")
    active = np.unique(np.concatenate([ids for part in [*parts, final] for ids in part]))
    oof = np.concatenate([held for _, _, held in parts])
    training, stop, test = final
    shutil.copyfile(data / "splits.csv", output / "splits.csv")
    print(f"Report: {output / 'report.html'}", flush=True)
    color, names, embeddings = inputs(data, [rows[i] for i in active], common, recipes)
    predictions, metrics = {}, {}
    for key in (BASE, *(name for name in recipes if name != BASE)):
        vector = torch.cat((embeddings, torch.from_numpy(color[key])), dim=1)
        X = torch.zeros((len(rows), vector.shape[1]), dtype=vector.dtype)
        X[active] = vector
        p, steps, _ = evaluate_cv(spec, X, names[key], y, parts, config["seed"], args.threads)
        bundle = fit(spec, X, y, training, stop, names[key], config["final_seed"], args.threads)
        p[test] = probabilities(bundle, X[test])
        predictions[key] = p
        m = summary(y, p, parts, test)
        metrics[key] = {**m, "color_features": color[key].shape[1], "feature_names": names[key], "cv_steps": steps,
                        "test_step": bundle["best_step"], "training_curve": bundle["history"]}
        print(f"{key}: {color[key].shape[1]} features | CV {m['selection_f1']:.4f} | test {m['test']['f1_macro']:.4f}", flush=True)
    with (reference / "test_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        originals = {r["source_id"]: r for r in csv.DictReader(stream)}
    if originals.keys() != {rows[i]["source_id"] for i in test} or any(int(originals[rows[i]["source_id"]]["label"]) != y[i] for i in test):
        raise ValueError("The saved final model has a different test cohort")
    p_ref = np.array([float(originals[rows[i]["source_id"]][f"p_full_clahe/{MODEL}"]) for i in test])
    p_run = predictions[BASE][test]
    reference_cv = read_json(reference / "results.json")["metrics"][f"full_clahe/{MODEL}"]["selection_f1"]
    if not np.allclose(p_ref, p_run, atol=2e-5, rtol=0) or not np.isclose(reference_cv, metrics[BASE]["selection_f1"], atol=1e-10, rtol=0):
        raise ValueError("The 42-feature control did not reproduce the original model")
    comparisons = compare(y, predictions, [(key, BASE) for key in recipes if key != BASE], parts, test, config["seed"], 200_000)
    result = {"reference": REFERENCE, "model": spec, "config": config, "variants": recipes, "metrics": metrics,
              "comparisons": comparisons, "created_at": datetime.now().astimezone().isoformat(),
              "reference_check": {"max_test_probability_difference": float(np.max(np.abs(p_ref - p_run)))},
              "counts": {"oof": len(oof), "test": len(test)}}
    write_json(output / "results.json", result)
    write_predictions(output / "evaluation_predictions.csv", rows, oof, predictions)
    write_predictions(output / "test_predictions.csv", rows, test, predictions)
    order = sorted(metrics, key=lambda key: -metrics[key]["selection_f1"])
    write_csv(output / "metrics.csv", ("variant", "color_features", "macro_f1_cv", "sd_macro_f1_cv", "macro_f1_cv_oof",
              "macro_f1_test", *(f"{field}_{split}" for field in METRICS for split in ("cv_oof", "test")),
              "macro_precision_cv_oof", "macro_precision_test"),
              ((label(recipes[key]), m["color_features"], m["selection_f1"], fold_sd(m), m["evaluation"]["f1_macro"],
                m["test"]["f1_macro"], *(m[split][k] for k in METRICS for split in ("evaluation", "test")),
                *(m[split]["classes"]["macro avg"]["precision"] for split in ("evaluation", "test")))
               for key in order for m in (metrics[key],)))
    write_csv(output / "class_metrics.csv", ("variant", "split", "class", "support", *CLASS_METRICS),
              class_rows(metrics, recipes, order))
    render(output, result)
    print(f"Completed: {output / 'report.html'}", flush=True)


if __name__ == "__main__":
    main()
