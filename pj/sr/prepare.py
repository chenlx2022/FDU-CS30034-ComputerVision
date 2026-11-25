"""Inspect an already-downloaded RealSR layout and create an auditable manifest."""
from __future__ import annotations

import argparse
import csv
import random
import re
from collections import Counter
from pathlib import Path

from PIL import Image

from .data import validate_manifest
from .utils import file_hash, write_json

PATTERN = re.compile(r"^(?P<scene>.+)_(?P<kind>HR|LR2|LR)$", re.IGNORECASE)


def scan_pairs(root: Path) -> list[dict]:
    buckets = {}
    ignored = 0
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
            continue
        relative = path.relative_to(root)
        parents = [part.lower() for part in relative.parts[:-1]]
        # HR files also occur under x3/x4; an explicit scale-2 directory is required.
        if not any(part in {"2", "x2"} for part in parents):
            ignored += 1
            continue
        split_names = {"train" if p in {"train", "training"} else "test"
                       for p in parents if p in {"train", "training", "test", "testing"}}
        if len(split_names) != 1:
            raise ValueError(f"Cannot determine official Train/Test split: {relative}")
        match = PATTERN.match(path.stem)
        if match is None:
            raise ValueError(f"Unexpected image in x2 folder: {relative}; expected *_HR and *_LR2 (or *_LR)")
        camera_names = [p for p in parents if p in {"canon", "nikon"}]
        if len(camera_names) != 1:
            raise ValueError(f"Expected a Canon or Nikon directory: {relative}")
        scene = match.group("scene")
        key = (relative.parent.as_posix(), scene)
        row = buckets.setdefault(key, {
            "id": (relative.parent / scene).as_posix(),
            "official_split": next(iter(split_names)),
            "camera": camera_names[0], "scene": scene,
        })
        kind = "hr" if match.group("kind").upper() == "HR" else "lr"
        if kind in row:
            raise ValueError(f"Duplicate {kind} candidate: {relative}")
        row[kind] = relative.as_posix()
    if not buckets:
        raise ValueError("No pairs found. Expected Canon/Train/2/*_LR2.png and *_HR.png (plus Test/Nikon)")
    rows = []
    for row in buckets.values():
        if "lr" not in row or "hr" not in row:
            raise ValueError(f"Unpaired image: {row['id']}")
        for kind in ("lr", "hr"):
            path = root / row[kind]
            with Image.open(path) as image:
                if image.mode != "RGB":
                    raise ValueError(f"Expected 8-bit RGB, found {image.mode}: {path}")
                image.load()
                row[kind + "_size"] = list(image.size)
            row[kind + "_sha256"] = file_hash(path)
        if row["hr_size"] != [2 * size for size in row["lr_size"]]:
            raise ValueError(f"Not x2: {row['id']}; no automatic resizing or cropping is allowed")
        rows.append(row)
    print(f"Found {len(rows)} pairs; ignored {ignored} images outside scale-2 directories")
    return rows


def assign_splits(rows, fraction: float, seed: int, scene_map=None):
    if not 0 < fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    mapping = None
    if scene_map:
        with Path(scene_map).open(encoding="utf-8-sig", newline="") as handle:
            items = list(csv.DictReader(handle))
        mapping = {item["lr"].replace("\\", "/"): item["group"] for item in items}
        if len(mapping) != len(items) or any(not group.strip() for group in mapping.values()):
            raise ValueError("Scene map must have unique lr paths and nonempty group labels")
        if set(mapping) != {row["lr"] for row in rows}:
            raise ValueError("Scene map must cover every discovered LR path exactly")
    for row in rows:
        # Conservatively group identical stems across cameras in the training split.
        # Numeric IDs in the official Test directory are not assumed to identify Train scenes.
        row["group"] = (mapping[row["lr"]] if mapping is not None
                        else row["official_split"] + ":" + row["scene"].lower())
    training = [row for row in rows if row["official_split"] == "train"]
    groups = sorted({row["group"] for row in training})
    if len(groups) < 2:
        raise ValueError("Need at least two training scene groups")
    # Stratify by camera membership of each group while keeping whole scenes intact.
    strata = {}
    for group in groups:
        signature = tuple(sorted({row["camera"] for row in training if row["group"] == group}))
        strata.setdefault(signature, []).append(group)
    rng, validation = random.Random(seed), set()
    for signature in sorted(strata):
        candidates = strata[signature][:]
        rng.shuffle(candidates)
        count = min(len(candidates) - 1, max(1, round(len(candidates) * fraction))) if len(candidates) > 1 else 0
        validation.update(candidates[:count])
    if not validation:
        validation.add(rng.choice(groups))
    for row in rows:
        row["split"] = ("test" if row["official_split"] == "test"
                        else "val" if row["group"] in validation else "train")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scene-map", type=Path, help="Optional CSV with lr,group columns; audited scene identities")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing manifest: {args.output}")
    root = args.data_root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    rows = assign_splits(scan_pairs(root), args.val_fraction, args.seed, args.scene_map)
    manifest = {
        "format_version": 1, "scale": 2, "data_root": str(root),
        "split_seed": args.seed, "validation_fraction_requested": args.val_fraction,
        "grouping": "audited CSV" if args.scene_map else "official split + filename stem, shared across cameras",
        "scene_map_sha256": file_hash(args.scene_map) if args.scene_map else None,
        "counts": dict(Counter(row["split"] for row in rows)),
        "samples": rows,
    }
    validate_manifest(manifest)
    write_json(args.output, manifest)
    print(f"Saved {args.output}: {manifest['counts']}")
    print("Inspect pair alignment and scene identity before training. File matching cannot prove geometric alignment.")


if __name__ == "__main__":
    main()

