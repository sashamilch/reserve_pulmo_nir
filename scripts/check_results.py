"""Verify the published results directly from indexed scores. Requires no source images."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def main():
    d = Path("results/study")
    study = json.loads((d / "study.json").read_text(encoding="utf-8"))
    locked = json.loads((d / "selection.json").read_text(encoding="utf-8"))
    with (d / "scores.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    with (d / "legacy.csv").open(encoding="utf-8") as file:
        legacy = list(csv.DictReader(file))
    y = np.array([int(r["label"]) for r in rows], dtype=bool)
    assert len(rows) == len(legacy) == 598 and sum(y) == 377
    assert len({r["group_index"] for r in rows}) == 406
    assert all(
        int(r["test_index"]) == int(v["test_index"]) == i
        for i, (r, v) in enumerate(zip(rows, legacy, strict=True))
    )
    assert len(study["records"]) == 54 and len(locked["families"]) == 18

    def key(k):
        a = locked["families"][k]
        return a["val"]["f2"], a["val"]["specificity"], -a["seconds"]

    winner = max(locked["eligible"], key=key) + "-42"
    assert winner == locked["winner"] == study["winner"]

    def score(p, t):
        assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
        z = p >= t
        tp, tn, fp, fn = map(int, [(y & z).sum(), (~y & ~z).sum(), (~y & z).sum(), (y & ~z).sum()])
        return {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "auc": roc_auc_score(y, p),
            "f2": 5 * tp / (5 * tp + fp + 4 * fn),
            "ap": average_precision_score(y, p),
            "brier": np.mean((y - p) ** 2),
            "precision": tp / (tp + fp),
            "recall": tp / (tp + fn),
            "specificity": tn / (tn + fp),
        }

    for k, r in study["records"].items():
        m = score(np.array([float(v[k]) for v in rows]), r["threshold"])
        for name, value in m.items():
            assert abs(value - r["test"][name]) < 1e-6, (k, name)
    control = json.loads((d / "logistic.json").read_text())
    with (d / "logistic.csv").open(encoding="utf-8") as file:
        logistic = list(csv.DictReader(file))
    assert control["params"]["manifest"] == study["manifest"]
    assert all(
        all(r[col] == c[col] for col in ("test_index", "label", "group_index"))
        for r, c in zip(rows, logistic, strict=True)
    )
    with np.load(d / "logistic.npz") as weights:
        assert weights["coef"].shape == (1, 169) and weights["inner_coef"].shape == (1, 166)
        assert weights["threshold"].item() == control["threshold"]
    baseline = score(np.array([float(r["score"]) for r in logistic]), control["threshold"])
    for metric, reported in control["test"].items():
        assert abs(baseline[metric] - reported) < 1e-10
    for kind, comparison in control["contrasts"].items():
        for metric in ("auc", "f2"):
            neural = study["families"][f"pca-{kind}-Adam-0.001-0.2"]["test"][metric]
            assert abs(neural - baseline[metric] - comparison[metric]["delta"]) < 1e-9
    v = json.loads((d / "versions.json").read_text())
    old = score(np.array([float(r["legacy_score"]) for r in legacy]), v["old_threshold"])
    for name in ("auc", "f2"):
        assert abs(study["records"][winner]["test"][name] - old[name] - v[name]["delta"]) < 1e-8
    for name, r in study["intervals"].items():
        if "a" not in r:
            continue
        for metric in ("auc", "f2"):
            diff = (
                study["families"][r["a"]]["test"][metric]
                - study["families"][r["b"]]["test"][metric]
            )
            assert abs(diff - r["delta"][metric]) < 1e-8, (name, metric)
    replay = json.loads((d / "replay.json").read_text())
    margin = min(abs(float(r[winner]) - v["new_threshold"]) for r in rows)
    assert replay["max_abs_error"] < margin
    print(
        "Verified 54 runs, logistic control, 598 cases, 406 groups and service decisions.", winner
    )


if __name__ == "__main__":
    main()
