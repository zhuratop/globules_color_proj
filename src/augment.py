"""Fill globule subclasses in place with balanced, reproducible orientations."""

import argparse
import csv
from io import BytesIO, StringIO
from pathlib import Path
import random

from PIL import Image, ImageOps

from .preprocessing import COMBINED, DIRECT, MARKER, TRANSFORMS


TARGETS = {"1 цвет": 50, "Более 1 цвета": 200}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def plan_subclass(folder, target, rng, *, excluded_stems=()):
    images = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS),
                    key=lambda p: p.name.casefold())
    excluded = set(excluded_stems)
    images = [p for p in images if p.stem.split(MARKER, 1)[0].casefold() not in excluded]
    originals = {p.stem.casefold(): p for p in images if MARKER not in p.stem}
    if len(originals) != sum(MARKER not in p.stem for p in images):
        raise ValueError(f"Original filenames must have distinct stems in {folder}")
    used = {source: set() for source in originals.values()}
    records = []
    for path in images:
        if MARKER not in path.stem:
            continue
        stem, operation = path.stem.rsplit(MARKER, 1)
        source = originals.get(stem.casefold())
        if source is None or operation not in TRANSFORMS or operation in used[source]:
            raise ValueError(f"Cannot identify a unique source and transform for {path}")
        used[source].add(operation)
        records.append((source, operation, path))

    missing = max(0, target - len(images))
    available = sum(len(TRANSFORMS) - len(operations) for operations in used.values())
    if missing > available:
        raise ValueError(f"{folder} needs {missing} images but only {available} distinct transforms remain")
    plans = []
    counts = {name: sum(name in operations for operations in used.values()) for name in TRANSFORMS}
    for _ in range(missing):
        # Always draw among the least-augmented originals first.
        eligible = [source for source, operations in used.items() if len(operations) < len(TRANSFORMS)]
        minimum = min(len(used[source]) for source in eligible)
        source = rng.choice([source for source in eligible if len(used[source]) == minimum])
        options = [name for name in DIRECT if name not in used[source]]
        if not options:
            options = [name for name in COMBINED if name not in used[source]]
        least_used = min(counts[name] for name in options)
        operation = rng.choice([name for name in options if counts[name] == least_used])
        used[source].add(operation)
        counts[operation] += 1
        path = folder / f"{source.stem}{MARKER}{operation}.jpg"
        plans.append((source, operation, path))
    return originals, records, plans


def save_augmented(source, operation, path):
    with Image.open(source) as handle:
        image = ImageOps.exif_transpose(handle)
        icc_profile = image.info.get("icc_profile") if image.mode == "RGB" else None
        image = image.convert("RGB")
        for transform in TRANSFORMS[operation]:
            image = image.transpose(transform)
        content = BytesIO()
        image.save(content, format="JPEG", quality=95, subsampling=0, icc_profile=icc_profile)

    # Open exclusively so that even a naming conflict cannot overwrite an input.
    with path.open("xb") as file:
        try:
            file.write(content.getbuffer())
            file.flush()
        except OSError:
            file.close()
            path.unlink()
            raise


def write_manifest(root, records):
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["class", "subclass", "source", "transform", "augmented"])
    for source, operation, path in sorted(records, key=lambda row: row[2].relative_to(root).as_posix().casefold()):
        writer.writerow([source.parent.parent.name, source.parent.name, source.relative_to(root).as_posix(),
                         operation, path.relative_to(root).as_posix()])
    (root / "augmentation_manifest.csv").write_bytes(output.getvalue().encode("utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    jobs = []
    for label, target in TARGETS.items():
        folders = sorted(p for p in (root / label).iterdir() if p.is_dir())
        if not folders:
            raise ValueError(f"No subclasses under {root / label}")
        for folder in folders:
            rng = random.Random(f"{args.seed}:{folder.relative_to(root).as_posix()}")
            originals, records, plans = plan_subclass(folder, target, rng)
            before = len(originals) + len(records)
            print(f"{label} / {folder.name}: {before} + {len(plans)} = {before + len(plans)}", flush=True)
            jobs.append((records, plans))
    print(f"Total additions: {sum(len(plans) for _, plans in jobs)}", flush=True)
    if args.dry_run:
        return
    records = []
    for existing, plans in jobs:
        records.extend(existing)
        if plans:
            print(f"Creating images in {plans[0][2].parent.name}: {len(plans)}", flush=True)
        for source, operation, path in plans:
            save_augmented(source, operation, path)
            records.append((source, operation, path))
    write_manifest(root, records)


if __name__ == "__main__":
    main()
