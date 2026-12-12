"""Paired replay of the frozen classifier and gate on the original held-out images."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image

from pneumonia.input_gate import load_gate, passes_gate
from pneumonia.model import load_artifact, prepare_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.root
    weights = root / "models/model.pt"
    gate_file = root / "models/input_gate.pt"
    model, transform, cfg = load_artifact(weights)
    gate = load_gate(weights)
    torch.set_num_threads(2)
    with (root / "models/test_predictions.csv").open(encoding="utf-8") as file:
        reference = list(csv.DictReader(file))
    with (root / "data/splits.csv").open(encoding="utf-8") as file:
        test = {r["path"] for r in csv.DictReader(file) if r["split"] == "test"}
    assert len(reference) == len(test) and {r["path"] for r in reference} == test
    counts, records, worst = Counter(), [], 0.0
    with (
        ZipFile(root / "sources/pediatric-pneumonia-chest-xray.zip") as archive,
        torch.inference_mode(),
    ):
        for row in reference:
            with Image.open(io.BytesIO(archive.read(row["path"]))) as image:
                features = model.encoder(prepare_image(image.convert("L"), transform)[None])
                accepted = bool(passes_gate(features, gate))
                score = model(prepare_image(image, transform)[None]).sigmoid().item()
            prediction = "PNEUMONIA" if score >= cfg["threshold"] else "NORMAL"
            counts[f"{row['label']}/{prediction}/{'accept' if accepted else 'reject'}"] += 1
            worst = max(worst, abs(score - float(row["score"])))
            if prediction != row["prediction"]:
                raise ValueError(f"Different fixed-model decision on {row['path']}")
            records.append({**row, "score_replay": score, "accepted": int(accepted)})
    with (args.output / "cascade.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    result = {
        "n": len(records),
        "counts": dict(counts),
        "max_score_delta": worst,
        "threshold": cfg["threshold"],
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "gate_sha256": hashlib.sha256(gate_file.read_bytes()).hexdigest(),
    }
    (args.output / "cascade.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
