"""Подготовить непересекающиеся выборки и комплект для демонстрации сервиса."""

import argparse
import csv
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def prepare(archive, manifest, output, seed):
    with manifest.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        if not row["filename_group"]:
            raise ValueError(f"Неизвестный идентификатор серии: {row['path']}")
    rng = random.Random(seed)
    test = [r for r in rows if r["source_split"] == "test"]
    protected_groups = {r["filename_group"] for r in test}
    protected_hashes = {r["gray_sha256"] for r in test}
    development = [
        r
        for r in rows
        if r["source_split"] != "test"
        and r["filename_group"] not in protected_groups
        and r["gray_sha256"] not in protected_hashes
    ]
    seen = set()
    usable = []
    labels = {}
    for row in test + development:
        key = row["gray_sha256"]
        if key in seen:
            if labels[key] != row["label"]:
                raise ValueError(f"Конфликт меток: {row['path']}")
            continue
        seen.add(key)
        labels[key] = row["label"]
        usable.append(row)
    for row in usable:
        row["split"] = "test" if row["source_split"] == "test" else "train"
    for label in ("NORMAL", "PNEUMONIA"):
        grouped = defaultdict(list)
        for row in usable:
            if row["split"] == "train" and row["label"] == label:
                grouped[row["filename_group"]].append(row)
        groups = sorted(grouped)
        rng.shuffle(groups)
        target = round(sum(map(len, grouped.values())) * 0.2)
        assigned = 0
        for group in groups:
            if assigned >= target:
                break
            for row in grouped[group]:
                row["split"] = "val"
            assigned += len(grouped[group])
    sizes = Counter(r["filename_group"] for r in usable if r["split"] == "test")
    manual = []
    for label in ("NORMAL", "PNEUMONIA"):
        candidates = [
            r
            for r in usable
            if r["split"] == "test" and r["label"] == label and sizes[r["filename_group"]] == 1
        ]
        manual.extend(rng.sample(candidates, 10))
    rng.shuffle(manual)
    for row in manual:
        row["split"] = "manual"
    ownership = defaultdict(set)
    for row in usable:
        ownership[row["filename_group"]].add(row["split"])
    if any(len(splits) > 1 for splits in ownership.values()):
        raise ValueError("Разные выборки содержат одну группу")
    output.mkdir(exist_ok=True, parents=True)
    demo = output / "manual"
    demo.mkdir(exist_ok=True)
    key = []
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(output / "manual.zip", "w") as bundle:
        for i, row in enumerate(manual, 1):
            name = f"case_{i:02}.jpeg"
            payload = source.read(row["path"])
            (demo / name).write_bytes(payload)
            member = zipfile.ZipInfo(name, source.getinfo(row["path"]).date_time)
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            bundle.writestr(member, payload)
            key.append({"file": name, "label": row["label"], "sha256": row["sha256"]})
    save_csv(output / "manual_key.csv", key)
    save_csv(output / "splits.csv", usable)
    summary = {
        "seed": seed,
        "source": len(rows),
        "retained": len(usable),
        "excluded": len(rows) - len(usable),
        "counts": dict(sorted(Counter(f"{r['split']}/{r['label']}" for r in usable).items())),
    }
    (output / "split_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.archive, args.manifest, args.output, args.seed)
