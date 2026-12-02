"""Проверка исходного ZIP Kaggle перед формированием выборок."""

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image


def filename_group(stem: str) -> str:
    """Вернуть видимый в имени идентификатор серии, если формат распознан."""
    for pattern in (r"(person\d+)_", r"((?:NORMAL2-)?IM-\d+)-"):
        match = re.match(pattern, stem, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return ""


def inspect_archive(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    skipped = []
    group_splits = defaultdict(set)
    pixel_splits = defaultdict(set)
    with zipfile.ZipFile(archive) as source:
        for item in sorted(source.infolist(), key=lambda entry: entry.filename):
            path = PurePosixPath(item.filename)
            if item.is_dir() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                skipped.append(item.filename)
                continue
            split, label = path.parts[-3:-1]
            if split not in {"train", "val", "test"} or label not in {"NORMAL", "PNEUMONIA"}:
                raise ValueError(f"Неизвестная выборка или метка: {path}")
            payload = source.read(item)
            with Image.open(io.BytesIO(payload)) as image:
                image.load()
                width, height = image.size
                gray = image.convert("L")
                digest = hashlib.sha256(f"{width}x{height}:".encode())
                digest.update(gray.tobytes())
                pixel_hash = digest.hexdigest()
                mode = image.mode
            group = filename_group(path.stem)
            if group:
                group_splits[group].add(split)
            pixel_splits[pixel_hash].add(split)
            rows.append(
                {
                    "path": item.filename,
                    "source_split": split,
                    "label": label,
                    "filename_group": group,
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "gray_sha256": pixel_hash,
                }
            )
    if not rows:
        raise ValueError("В архиве отсутствуют изображения")
    with (destination / "source_manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with archive.open("rb") as file:
        archive_hash = hashlib.file_digest(file, "sha256").hexdigest()
    report = {
        "archive_sha256": archive_hash,
        "images": len(rows),
        "split_counts": dict(
            sorted(Counter(f"{r['source_split']}/{r['label']}" for r in rows).items())
        ),
        "unrecognized_filename_groups": sum(not r["filename_group"] for r in rows),
        "within_or_across_split_duplicate_images": len(rows) - len(pixel_splits),
        "cross_split_pixel_hashes": sorted(k for k, v in pixel_splits.items() if len(v) > 1),
        "cross_split_filename_groups": sorted(k for k, v in group_splits.items() if len(v) > 1),
        "skipped_archive_members": skipped,
    }
    (destination / "source_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        json.dumps({k: len(v) if isinstance(v, list) else v for k, v in report.items()}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    inspect_archive(args.archive, args.destination)
