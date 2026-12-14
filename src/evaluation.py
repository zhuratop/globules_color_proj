"""Metrics, paired comparisons and offline HTML/CSV reports."""

import csv
from html import escape

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from .metrics import CLASS_NAMES, classification_summary, fold_differences
from .neural_paired_stats import adjust_holm, paired_comparison


def metrics(y, p):
    predicted = (p > .5).astype(int)
    return {**classification_summary(y, predicted), "accuracy": float(accuracy_score(y, predicted)),
            "roc_auc": float(roc_auc_score(y, p))}


def summary(y, p, parts, test):
    folds = [metrics(y[held], p[held]) for _, _, held in parts]
    idx = np.concatenate([held for _, _, held in parts])
    return {"selection_f1": float(np.mean([m["f1_macro"] for m in folds])), "folds": folds,
            "evaluation": metrics(y[idx], p[idx]), "test": metrics(y[test], p[test])}


def compare(y, predictions, pairs, parts, test, seed, permutations):
    results = {"evaluation": [], "test": []}
    for a, b in pairs:
        left, right = (predictions[k] > .5 for k in (a, b))
        if len(parts) > 1:
            matched = [(y[held], left[held].astype(int), right[held].astype(int)) for _, _, held in parts]
            row, _ = fold_differences(matched, seed, permutations)
            row["delta_macro_f1"] = row.pop("delta")
        else:
            held = parts[0][2]
            row = paired_comparison(y[held], left[held], right[held], seed)
        results["evaluation"].append({"candidate": a, "reference": b, **row})
        results["test"].append({"candidate": a, "reference": b,
                                **paired_comparison(y[test], left[test], right[test], seed)})
    for rows in results.values():
        adjust_holm(rows)
    return results


def write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def write_predictions(path, rows, ids, predictions):
    keys = list(predictions)
    write_csv(path, ["source_id", "label", *keys, *(f"p_{key}" for key in keys)], (
        (rows[i]["source_id"], rows[i]["label"], *(int(predictions[k][i] > .5) for k in keys),
         *(float(predictions[k][i]) for k in keys)) for i in ids))


def table(headers, rows):
    head = "".join(f"<th>{escape(str(v))}</th>" for v in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def report(path, data):
    results = data["metrics"]
    rank = sorted(results, key=lambda k: -results[k]["selection_f1"])
    val = "CV (OOF)" if len(results[rank[0]]["folds"]) > 1 else "Val"
    overall = table(("Вариант", f"Macro F1 {val}", "Macro F1 test", f"Recall {val}", "Recall test",
                     "Специфичность test", "Accuracy test", "ROC AUC test"), [
        (key, f"{m['selection_f1']:.4f}", f"{m['test']['f1_macro']:.4f}", f"{m['evaluation']['macro_recall']:.4f}",
         *(f"{m['test'][field]:.4f}" for field in ("macro_recall", "macro_specificity", "accuracy", "roc_auc")))
        for key in rank for m in (results[key],)])
    classes = table(("Вариант", "Выборка", "Класс", "N", "F1", "Recall", "Специфичность"), [
        (name, label, title, int(c["support"]), *(f"{c[field]:.4f}" for field in ("f1-score", "recall", "specificity")))
        for name in rank for split, label in (("evaluation", val), ("test", "Test"))
        for k, title in zip(CLASS_NAMES, ("1 цвет", "2+ цвета")) for c in (results[name][split]["classes"][k],)])
    pairs = "".join(f"<h3>{title}</h3>" + table(("Вариант", "Контроль", "Δ F1, п.п.", "95% ДИ, п.п.", "p", "p Холма"), [
        (r["candidate"], r["reference"], f"{100*r['delta_macro_f1']:+.2f}",
         f"[{100*r['ci_low']:+.2f}; {100*r['ci_high']:+.2f}]", f"{r['p_value']:.5g}", f"{r['p_holm']:.5g}")
        for r in data["comparisons"][key]]) for key, title in (("evaluation", val), ("test", "Test"))
        if data["comparisons"][key])
    title = escape(data["name"])
    config = escape(data["protocol"])
    path.write_text(f"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>{title}</title>
<style>body{{font:16px/1.5 system-ui;max-width:1180px;margin:2rem auto;padding:0 1rem}}
table{{width:100%;border-collapse:collapse;font-size:.89rem}}th,td{{padding:.4rem;border:1px solid #d5dfe6}}
th{{background:#edf3f8;text-align:left}}div{{overflow-x:auto}}</style><h1>{title}</h1>
<p>Протокол {config}, seed {data['seed']}. Оригиналов для оценки на {val} — {data['counts']['evaluation']},
для test — {data['counts']['test']}. Метрика выбора — Macro F1. Аугментации группируются по исходнику.</p>
<h2>Рейтинг</h2><div>{overall}</div><h2>Попарные сравнения</h2><div>{pairs}</div>
<details><summary>Метрики по классам</summary><div>{classes}</div></details>
<p><a href="results.json">Метрики и настройки</a> · <a href="splits.csv">Разбиение</a> ·
<a href="evaluation_predictions.csv">Прогнозы CV или val</a> · <a href="test_predictions.csv">Прогнозы test</a> ·
<a href="trials.csv">Попытки</a></p></html>""", encoding="utf-8")
