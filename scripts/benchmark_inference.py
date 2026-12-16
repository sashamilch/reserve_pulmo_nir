"""Time the classification stage on decoded images, with no gate, HTTP or queue."""

import argparse
import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image

from pneumonia.deployment import StudyPredictor
from pneumonia.input_gate import load_gate
from pneumonia.model import load_artifact


def main(manual, bundle, dest):
    torch.set_num_threads(2)
    model, tf, _ = load_artifact(bundle / "model.pt")
    gate = load_gate(bundle / "model.pt")
    m = StudyPredictor(bundle / "study_head.pt", model.encoder, tf, gate["encoder_sha256"])
    images = []
    for p in sorted(manual.glob("*.jpeg")):
        with Image.open(p) as im:
            images.append(im.convert("RGB"))
    assert len(images) == 20

    def run(im):
        start = time.perf_counter()
        score = m.score(im)
        return score, (time.perf_counter() - start) * 1000

    run(images[0])
    out = []
    for clients in [1, 2, 4]:
        with ThreadPoolExecutor(clients) as pool:
            values = list(pool.map(run, images))
        if clients == 1:
            ref = [x[0] for x in values]
        assert max(abs(x[0] - p) for x, p in zip(values, ref, strict=True)) < 1e-5
        t = sorted(x[1] for x in values)
        out.append(
            {
                "clients": clients,
                "n": len(t),
                "median_ms": statistics.median(t),
                "p95_ms": t[math.ceil(0.95 * len(t)) - 1],
                "milliseconds": [x[1] for x in values],
            }
        )
        print(clients, out[-1]["median_ms"], out[-1]["p95_ms"], flush=True)
    (dest / "inference.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["manual", "bundle", "dest"]:
        p.add_argument(key, type=Path)
    args = p.parse_args()
    main(args.manual, args.bundle, args.dest)
