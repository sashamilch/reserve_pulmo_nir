"""Exploratory paired checks on the reserved demonstration cases, with fixed weights."""

import argparse
import csv
import io
import json
from pathlib import Path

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
    torch.set_num_threads(2)
    root = args.root
    models = {
        k: load_artifact(root / "runs" / k / "model.pt")
        for k in ("efficientnet", "mobilenet", "deit")
    }
    gate = load_gate(root / "models/model.pt")
    rows = []
    with (root / "data/manual_key.csv").open() as key, torch.inference_mode():
        for row in sorted(csv.DictReader(key), key=lambda r: r["file"]):
            with Image.open(root / "data/manual" / row["file"]) as source:
                image = source.convert("RGB")
            predictions = {}
            for name, (model, transform, settings) in models.items():
                score = model(prepare_image(image, transform)[None]).sigmoid().item()
                predictions[name] = {
                    "score": score,
                    "class": "PNEUMONIA" if score >= settings["threshold"] else "NORMAL",
                    "threshold": settings["threshold"],
                }
            model, transform, settings = models["efficientnet"]
            versions = {}
            for quality in (None, 90, 50):
                if quality is None:
                    view = image
                else:
                    buffer = io.BytesIO()
                    image.save(buffer, format="JPEG", quality=quality)
                    with Image.open(io.BytesIO(buffer.getvalue())) as jpeg:
                        view = jpeg.convert("RGB")
                vec = model.encoder(prepare_image(view.convert("L"), transform)[None])
                accepted = passes_gate(vec, gate)
                score = model(prepare_image(view, transform)[None]).sigmoid().item()
                versions[str(quality or "original")] = {
                    "accepted": accepted,
                    "class": "PNEUMONIA" if score >= settings["threshold"] else "NORMAL",
                    "score": score,
                }
            rows.append(
                {
                    "file": row["file"],
                    "truth": row["label"],
                    "models": predictions,
                    "jpeg": versions,
                }
            )
    groups = {
        str(q): {
            "changed_gate": sum(
                r["jpeg"][str(q)]["accepted"] != r["jpeg"]["original"]["accepted"] for r in rows
            ),
            "changed_class": sum(
                r["jpeg"][str(q)]["class"] != r["jpeg"]["original"]["class"] for r in rows
            ),
            "max_score_shift": max(
                abs(r["jpeg"][str(q)]["score"] - r["jpeg"]["original"]["score"]) for r in rows
            ),
        }
        for q in (90, 50)
    }
    differing = [r["file"] for r in rows if len({v["class"] for v in r["models"].values()}) > 1]
    result = {"n": len(rows), "differing": differing, "compression": groups, "records": rows}
    (args.output / "manual_experiments.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(differing, groups)


if __name__ == "__main__":
    main()
