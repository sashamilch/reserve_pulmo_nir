"""Выбрать эксперимент по валидации и оценить сохранённую модель на тесте."""

import argparse
import csv
import io
import json
import shutil
import zipfile
from pathlib import Path

import torch
from PIL import Image

from pneumonia.model import load_artifact, prepare_image
from pneumonia.train import checksum, metrics, read_split


def evaluate(root):
    results = [
        (d.parent, json.loads(d.read_text(encoding="utf-8")))
        for d in sorted((root / "runs").glob("*/result.json"))
    ]
    if len(results) < 3:
        raise ValueError("Для сравнения необходимы три завершённых эксперимента")
    if len({r["split_sha256"] for _, r in results}) != 1:
        raise ValueError("Манифесты выборок различаются")
    best_dir, best = max(results, key=lambda pair: pair[1]["validation"]["roc_auc"])
    folder = root / "models"
    folder.mkdir(exist_ok=True)
    if (folder / "test_metrics.json").exists():
        raise FileExistsError("Итоговая оценка уже зафиксирована")
    model_path = folder / "model.pt"
    shutil.copyfile(best_dir / "model.pt", model_path)
    model, transform, artifact = load_artifact(model_path)
    torch.set_num_threads(best["config"]["threads"])
    rows = read_split(root, "test")
    predictions = []
    with (
        zipfile.ZipFile(root / "sources/pediatric-pneumonia-chest-xray.zip") as source,
        torch.inference_mode(),
    ):
        for i in range(0, len(rows), 8):
            batch = []
            for row in rows[i : i + 8]:
                with Image.open(io.BytesIO(source.read(row["path"]))) as image:
                    batch.append(prepare_image(image, transform))
            predictions.extend(torch.sigmoid(model(torch.stack(batch))).tolist())
    with (folder / "test_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "filename_group", "label", "score", "prediction"])
        for row, score in zip(rows, predictions, strict=True):
            writer.writerow(
                [
                    row["path"],
                    row["filename_group"],
                    row["label"],
                    score,
                    "PNEUMONIA" if score >= artifact["threshold"] else "NORMAL",
                ]
            )
    result = {
        "architecture": artifact["architecture"],
        "model_sha256": checksum(model_path),
        "threshold": artifact["threshold"],
        "test_size": len(rows),
        "test": metrics(
            [r["label"] == "PNEUMONIA" for r in rows], predictions, artifact["threshold"]
        ),
    }
    (folder / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    evaluate(parser.parse_args().root)
