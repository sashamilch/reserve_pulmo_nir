"""Replay the released pipeline directly on each test image with separate stage timers."""

import argparse
import csv
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from pneumonia.deployment import StudyPredictor
from pneumonia.input_gate import load_gate, passes_gate
from pneumonia.model import load_artifact, prepare_image
from scripts.optimizer_pilot import evaluate
from scripts.study_data import manifest


def main(root, dest, bundle):
    torch.set_num_threads(2)
    model, tf, _ = load_artifact(bundle / "model.pt")
    gate = load_gate(bundle / "model.pt")
    predictor = StudyPredictor(bundle / "study_head.pt", model.encoder, tf, gate["encoder_sha256"])
    rows, digest = manifest(root)
    study = json.loads((dest / "study.json").read_text(encoding="utf-8"))
    assert digest == study["manifest"] and predictor.name == study["winner"]
    rows = [r for r in rows if r["split"] == "test"]
    with (dest / "scores.csv").open(encoding="utf-8") as f:
        ref = list(csv.DictReader(f))
    assert len(rows) == len(ref) == 598
    accepted, labels, pred, error, timings = [], [], [], [], []
    with (
        torch.inference_mode(),
        ZipFile(root / "sources/pediatric-pneumonia-chest-xray.zip") as archive,
    ):
        for i, (row, old) in enumerate(zip(rows, ref, strict=True)):
            data = archive.read(row["path"])
            assert hashlib.sha256(data).hexdigest() == row["sha256"]
            with Image.open(io.BytesIO(data)) as im:
                image = im.convert("RGB")
            start = time.perf_counter()
            ok = passes_gate(model.encoder(prepare_image(image.convert("L"), tf)[None]), gate)
            mid = time.perf_counter()
            # Also run rejected images offline to compare with the classifier-only experiment.
            value = predictor.score(image)
            stop = time.perf_counter()
            y = int(row["label"] == "PNEUMONIA")
            assert y == int(old["label"]) and int(old["test_index"]) == i
            accepted.append(ok)
            labels.append(y)
            pred.append(value)
            error.append(abs(value - float(old[predictor.name])))
            timings.append([(mid - start) * 1000, (stop - mid) * 1000])
            if i % 100 == 0:
                print(i, "max error", max(error), flush=True)
    mask = np.array(accepted)
    y = np.array(labels)
    scores = np.array(pred)
    assert max(error) < 1e-4
    stats = {
        "model": predictor.name,
        "n": len(y),
        "accepted": int(mask.sum()),
        "rejected_positive": int(y[~mask].sum()),
        "max_abs_error": max(error),
        "accepted_only": evaluate(y[mask], scores[mask], predictor.threshold),
        "full": evaluate(y, scores, predictor.threshold),
        "milliseconds_after_first": dict(
            zip(
                ("gate", "classifier"),
                np.percentile(timings[1:], [50, 95], axis=0).T.tolist(),
                strict=True,
            )
        ),
    }
    assert all(
        stats["full"][key] == study["records"][predictor.name]["test"][key]
        for key in ["tn", "fp", "fn", "tp"]
    )
    (dest / "replay.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dest", "bundle"):
        parser.add_argument(name, type=Path)
    p = parser.parse_args()
    main(p.root, p.dest, p.bundle)
