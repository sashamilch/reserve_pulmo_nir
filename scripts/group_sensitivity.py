"""Audit an alternative key and repeat the linear B2 comparison on the same test."""

import argparse
import csv
import hashlib
import io
import json
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pneumonia.model import load_artifact, prepare_image
from scripts.optimizer_pilot import Tracking, evaluate, select_threshold
from scripts.study import SEEDS, inner, manifest, run_model


def key(row):
    m = re.search(r"(person\d+_(?:bacteria|virus))_", row["path"], re.IGNORECASE)
    return m.group(1).upper() if m else row["filename_group"]


def main(root, d, exp):
    torch.set_num_threads(2)
    rows, sha = manifest(root)
    with (root / "data/splits.csv").open(encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    seen = {r["gray_sha256"] for r in all_rows}
    protected = {key(r) for r in all_rows if r["split"] != "train"}
    kept = {r["path"] for r in all_rows}
    more = []
    with (root / "audit/source_manifest.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (
                r["source_split"] != "train"
                or r["path"] in kept
                or key(r) in protected
                or r["gray_sha256"] in seen
            ):
                continue
            seen.add(r["gray_sha256"])
            more.append(r)
    old_n = len(rows)
    a, b = inner(rows)
    tuning = {key(rows[i]) for i in b}
    extra_inner = [old_n + i for i, r in enumerate(more) if key(r) not in tuning]
    print("Additional", len(more), len(extra_inner), flush=True)
    model, tf, _ = load_artifact(root / "models/model.pt")
    extra = []
    start = time.perf_counter()
    tracker = Tracking("http://127.0.0.1:5000", exp)
    with (
        torch.inference_mode(),
        zipfile.ZipFile(root / "sources/pediatric-pneumonia-chest-xray.zip") as z,
    ):
        for i in range(0, len(more), 16):
            batch = []
            for row in more[i : i + 16]:
                raw = z.read(row["path"])
                assert hashlib.sha256(raw).hexdigest() == row["sha256"]
                with Image.open(io.BytesIO(raw)) as im:
                    batch.append(prepare_image(im, tf))
            extra.append(model.encoder(torch.stack(batch)))
    timing = time.perf_counter() - start
    x = torch.cat([torch.from_numpy(np.load(d / "b2.npy")), *extra])
    y = np.array([r["label"] == "PNEUMONIA" for r in rows + more])
    refit = np.r_[np.flatnonzero([r["split"] == "train" for r in rows]), np.arange(old_n, len(x))]
    test = np.flatnonzero([r["split"] == "test" for r in rows])
    val = np.flatnonzero([r["split"] == "val" for r in rows])
    summary = {
        "extra": len(more),
        "train": len(refit),
        "inner_extra": len(extra_inner),
        "encoding_seconds": timing,
        "runs": [],
    }
    for seed in SEEDS:
        p = {
            "feature": "b2",
            "kind": "Linear",
            "method": "Adam",
            "lr": 0.001,
            "drop": 0.3,
            "seed": seed,
            "manifest": sha,
        }
        k = f"subtype-{seed}"
        pred, _ = run_model(x, y, np.r_[a, extra_inner], b, dict(p, key=k + "-inner"), tracker, d)
        t = select_threshold(y[b], pred)
        v, fit = run_model(x, y, refit, val, dict(p, key=k + "-refit"), tracker, d)
        model = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(x.size(1), 1))
        model.load_state_dict(
            torch.load(d / (k + "-refit.pt"), map_location="cpu", weights_only=True)
        )
        with torch.no_grad():
            s = model.eval()(x[test]).sigmoid().flatten().numpy()
        np.save(d / (k + ".npy"), s)
        summary["runs"].append(
            {
                "seed": seed,
                "threshold": t,
                "seconds": fit["seconds"],
                "val": evaluate(y[val], v, t),
                "test": evaluate(y[test], s, t),
            }
        )
    (d / "sensitivity.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--experiment", default="2")
    args = p.parse_args()
    main(args.root, args.dest, args.experiment)
