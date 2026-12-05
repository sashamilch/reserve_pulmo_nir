"""Получить ограниченную учебную выборку NIH и Indiana с метками возраста или проекции."""

import argparse
import csv
import hashlib
import io
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageOps

NIH = "BahaaEldin0/NIH-Chest-Xray-14"
REV = "932bcdba9d7d9590704d4f20bc70fc2c3a1bbad7"
IU = (
    "https://huggingface.co/datasets/sasi2004/chest-xrays-indiana-university/"
    "resolve/818dcc0da303e14f4b8b5378b99ff8f202ad31bb/"
)


def get(url, **kwargs):
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=(12, 45), **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    seen = set()
    counts = {"adult": 0, "nih_child": 0}
    for offset in range(0, 10000, 100):
        params = {
            "dataset": NIH,
            "config": "default",
            "split": "train",
            "offset": offset,
            "length": 100,
        }
        batch = get("https://datasets-server.huggingface.co/rows", params=params).json()["rows"]
        if not batch:
            break
        for item in batch:
            row = item["row"]
            age, patient = int(row["Patient Age"]), str(row["Patient ID"])
            if row["View Position"] not in ("AP", "PA") or not 1 <= age <= 100:
                continue
            category = "adult" if age >= 18 else "nih_child"
            if patient in seen or counts[category] >= {"adult": 300, "nih_child": 120}[category]:
                continue
            seen.add(patient)
            counts[category] += 1
            url = row["image"]["src"]
            if REV not in url:
                raise RuntimeError("Ревизия NIH изменилась")
            entries.append(
                (category, "NIH-" + patient, str(item["row_idx"]), url, age, row["View Position"])
            )
        if min(counts["adult"] / 300, counts["nih_child"] / 120) >= 1:
            break
    print("Selected NIH", counts, flush=True)
    rows = list(csv.DictReader(io.StringIO(get(IU + "indiana_projections.csv").text)))
    rows = [r for r in rows if r["projection"] == "Lateral"]
    random.Random(42).shuffle(rows)
    iu_seen = set()
    for row in rows:
        group = row["uid"]
        if group in iu_seen:
            continue
        iu_seen.add(group)
        name = row["filename"]
        entries.append(
            ("lateral", "IU-" + group, name, IU + "images/images_normalized/" + name, "", "Lateral")
        )
        if len(iu_seen) == 220:
            break

    def save(entry):
        category, group, source_id, url, age, view = entry
        path = folder / category / (group + ".png")
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            image = Image.open(io.BytesIO(get(url).content))
            image = (
                ImageOps.exif_transpose(image)
                .convert("L")
                .resize((224, 224), Image.Resampling.BILINEAR)
            )
            image.save(path)
        return [
            category,
            group,
            source_id,
            age,
            view,
            path.relative_to(folder).as_posix(),
            hashlib.sha256(path.read_bytes()).hexdigest(),
        ]

    with (
        ThreadPoolExecutor(8) as pool,
        (folder / "views.csv.part").open("w", newline="", encoding="utf-8") as file,
    ):
        writer = csv.writer(file)
        writer.writerow(["category", "group", "source_id", "age", "view", "path", "sha256"])
        for record in pool.map(save, entries):
            writer.writerow(record)
    (folder / "views.csv.part").replace(folder / "views.csv")
    print("Downloaded", len(entries), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
