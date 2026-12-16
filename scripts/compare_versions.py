"""Paired, exploratory comparison of the two frozen service variants."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.summarize_pilot import bootstrap_metrics


def main(root, dest):
    with (root / "data/splits.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    with (root / "models/test_predictions.csv").open(encoding="utf-8") as f:
        old = {r["path"]: r for r in csv.DictReader(f)}
    with (dest / "scores.csv").open(encoding="utf-8") as f:
        new = list(csv.DictReader(f))
    s = json.loads((dest / "study.json").read_text(encoding="utf-8"))
    y = np.array([r["label"] == "PNEUMONIA" for r in rows])
    assert len(rows) == len(old) == len(new) == 598
    assert all(
        int(r["label"]) == y[i] and rows[i]["label"] == old[rows[i]["path"]]["label"]
        for i, r in enumerate(new)
    )
    p = np.array([float(old[r["path"]]["score"]) for r in rows])
    q = np.array([float(r[s["winner"]]) for r in new])
    a = json.loads((root / "models/test_metrics.json").read_text())["threshold"]
    b = s["records"][s["winner"]]["threshold"]
    group = np.array([int(r["group_index"]) for r in new])
    n = group.max() + 1
    w = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=5000)[:, group]

    def metrics(x, t):
        return bootstrap_metrics(y, x, t, np.ones((1, len(y))))[0], bootstrap_metrics(y, x, t, w)

    before, wi = metrics(p, a)
    after, wj = metrics(q, b)
    out = {
        "groups": int(n),
        "old_threshold": a,
        "new_threshold": b,
        "new_fp": int(((p < a) & (q >= b) & ~y).sum()),
        "resolved_fp": int(((p >= a) & (q < b) & ~y).sum()),
    }
    for i, m in enumerate(["auc", "f2"]):
        out[m] = {
            "old": before[i],
            "new": after[i],
            "delta": after[i] - before[i],
            "ci": np.quantile((wj - wi)[:, i], [0.025, 0.975]).tolist(),
        }
    (dest / "versions.json").write_text(json.dumps(out, indent=2))
    with (dest / "legacy.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["test_index", "legacy_score"])
        writer.writerows(enumerate(p))
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.root, args.dest)
