"""Read the portable manifest and isolate every augmentation with its original."""

import csv
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split


def read_dataset(data, *, require_masks=True, augment=True, limit=None):
    with (data / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row.update(label=int(row["label"]), is_augmented=int(row["is_augmented"]))
    originals = {r["source_id"]: r for r in rows if not r["is_augmented"]}
    if len(originals) != sum(not r["is_augmented"] for r in rows):
        raise ValueError("There must be exactly one original for each source_id")
    eligible = {source for source in originals if not require_masks or (data / "masks" / (source + ".png")).is_file()}
    if limit is not None:
        # Smoke runs preserve the existing split and balance the two labels.
        eligible = {source for split in ("train", "val", "test") for label in (0, 1)
                    for source in [s for s in sorted(eligible) if originals[s]["label"] == label
                                   and originals[s]["frozen_split"] == split][:limit]}
    result = []
    for row in rows:
        original = originals[row["source_id"]]
        if any(row[k] != original[k] for k in ("label", "frozen_split", "subclass")):
            raise ValueError(f"Augmentation metadata differs from source: {row['image']}")
        if row["source_id"] in eligible and (augment or not row["is_augmented"]):
            if not (data / "images" / row["image"]).is_file():
                raise FileNotFoundError(row["image"])
            result.append(row)
    return result


def load_saved_splits(path, rows):
    by_image = {row["image"]: i for i, row in enumerate(rows)}
    roles = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            index = by_image[item["image"]]
            row = rows[index]
            if row["source_id"] != item["source_id"] or row["label"] != int(item["label"]):
                raise ValueError(f"Frozen split differs from manifest: {item['image']}")
            roles.setdefault((item["stage"], item["role"]), []).append(index)
    return [tuple(np.array(roles[stage, role], dtype=int) for role in ("train", "inner_val", "outer_holdout"))
            for stage in ("1", "2", "3", "test")]


def make_splits(rows, mode, seed, inner_fraction=.15, *, saved_path=None):
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["source_id"] for r in rows])
    subclasses = np.array([r["subclass"] for r in rows])
    original = np.array([not r["is_augmented"] for r in rows])
    frozen = np.array([r["frozen_split"] for r in rows])
    indices = np.flatnonzero(original)

    def grouped_fit(pool, held):
        return pool[~np.isin(groups[pool], groups[held])]

    def stratify(ids, minimum=2):
        counts = Counter(subclasses[ids])
        return subclasses[ids] if min(counts.values()) >= minimum else labels[ids]

    def inner(pool, salt):
        available = pool[original[pool]]
        _, stop = train_test_split(available, test_size=inner_fraction, random_state=seed + salt,
                                   stratify=labels[available])
        return grouped_fit(pool, stop), np.sort(stop)

    if mode == "saved_nested":
        *outer, final = load_saved_splits(saved_path, rows)
    elif mode in ("frozen_holdout", "frozen_nested"):
        test = indices[frozen[indices] == "test"]
    elif mode == "nested_80_20":
        _, test = train_test_split(indices, test_size=.20, random_state=seed, stratify=stratify(indices))
    else:
        raise ValueError(f"Unknown protocol: {mode}")
    if mode != "saved_nested":
        dev = grouped_fit(np.arange(len(rows)), test)
    if mode == "frozen_holdout":
        val = indices[frozen[indices] == "val"]
        fit = dev[frozen[dev] == "train"]
        outer = [(fit, val, val)]
        final = (fit, val, np.sort(test))
    elif mode != "saved_nested":
        dev_orig = dev[original[dev]]
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        outer = [(*inner(grouped_fit(dev, held), number), held) for number, (_, ids) in
                 enumerate(cv.split(dev_orig, stratify(dev_orig, 3)), 1) for held in [dev_orig[ids]]]
        final = (*inner(dev, 4), np.sort(test))
    for fit, stop, held in [*outer, final]:
        if any(set(labels[ids]) != {0, 1} for ids in (fit, stop, held)):
            raise ValueError("Every split must contain both classes")
        if set(groups[fit]) & (set(groups[stop]) | set(groups[held])):
            raise ValueError("Original or augmentation crossed a split boundary")
        if mode != "frozen_holdout" and set(groups[stop]) & set(groups[held]):
            raise ValueError("The inner and outer validation must be independent")
        if not original[stop].all() or not original[held].all():
            raise ValueError("Validation and evaluation must use original images")
    if mode == "saved_nested":
        test_groups = set(groups[final[2]])
        evaluated = [groups[i] for _, _, held in outer for i in held]
        if (len(evaluated) != len(set(evaluated)) or
                any(test_groups & set(groups[np.concatenate(part)]) for part in outer)):
            raise ValueError("The saved outer evaluation sets overlap")
    return labels, outer, final
