"""Выборка Caltech-101; сами фотографии не включаются в Git."""

import argparse
import csv
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from scripts.fetch_gate_views import get


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for offset in range(0, 3000, 350):
        params = {
            "dataset": "dpdl-benchmark/caltech101",
            "config": "default",
            "split": "train",
            "offset": offset,
            "length": 50,
        }
        for item in get("https://datasets-server.huggingface.co/rows", params=params).json()[
            "rows"
        ]:
            row = item["row"]
            url = row["image"]["src"]
            if "0546d19e9991f4f14d3015a75aacebc596f8db23" not in url:
                raise ValueError("Caltech revision changed")
            entries.append((str(item["row_idx"]), str(row["label"]), url))

    def save(row):
        idx, label, url = row
        path = folder / (idx + ".png")
        if not path.exists():
            with Image.open(io.BytesIO(get(url).content)) as im:
                im.convert("L").resize((224, 224), Image.Resampling.BILINEAR).save(path)
        return [idx, label, path.name]

    with (
        ThreadPoolExecutor(8) as pool,
        (folder / "photos.csv.part").open("w", encoding="utf8", newline="") as f,
    ):
        w = csv.writer(f)
        w.writerow(["row", "category", "path"])
        w.writerows(pool.map(save, entries))
    (folder / "photos.csv.part").replace(folder / "photos.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
