"""Cache images in manifest order and fit PCA on training rows only."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from scripts.optimizer_pilot import Tracking, fit_projection, load_pixels, project


def manifest(root):
    data = root / "data/splits.csv"
    with data.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] != "manual"]
    return rows, hashlib.sha256(data.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--experiment", default="2")
    args = parser.parse_args()
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    rows, sha = manifest(args.root)
    tracking = Tracking("http://127.0.0.1:5000", args.experiment)
    with tracking.run("H3 · grayscale · full training PCA", {"manifest": sha, "side": 128}):
        start = time.perf_counter()
        pixels = load_pixels(args.root, rows, tracking)
        np.save(dest / "pixels.npy", pixels)
        decoded = time.perf_counter() - start
        fit = np.flatnonzero([r["split"] == "train" for r in rows])
        start = time.perf_counter()
        projection = fit_projection(pixels, fit)
        x = project(pixels, projection)
        stats = {
            "decode_s": decoded,
            "pca_s": time.perf_counter() - start,
            "rank": x.shape[1],
            "variance": projection["explained"],
        }
        np.savez(dest / "projection.npz", **projection)
        np.save(dest / "pixels95.npy", x)
        tracking.log(len(rows), **stats)
        print(stats)
        (dest / "pca.json").write_text(json.dumps(dict(stats, manifest=sha), indent=2))


if __name__ == "__main__":
    main()
