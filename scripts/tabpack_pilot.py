"""Exploratory TabPack run on inner-training PCA; no access to the project test."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tabpackage.sklearn import TabPackClassifier

from scripts.optimizer_pilot import Tracking, evaluate, select_threshold
from scripts.study import inner, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--experiment", default="2")
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows, sha = manifest(args.root)
    fit, tune = inner(rows)
    val = np.flatnonzero([r["split"] == "val" for r in rows])
    x = np.load(args.dest / "inner.npy")
    y = np.array([r["label"] == "PNEUMONIA" for r in rows])
    cfg = {
        "n_models": 8,
        "d_block": 128,
        "numerical_embeddings": "none",
        "max_epochs": 15,
        "batch_size": 128,
        "random_state": 42,
        "device": "cpu",
        "show_progress_bar": False,
    }
    tracker = Tracking("http://127.0.0.1:5000", args.experiment)
    with tracker.run("H3 · TabPack · pilot", dict(cfg, manifest=sha)):
        m = TabPackClassifier(**cfg)
        t = time.perf_counter()
        m.fit(x[fit], y[fit].astype(int), extra_set=(x[tune], y[tune].astype(int)))
        elapsed = time.perf_counter() - t
        threshold = select_threshold(y[tune], m.predict_proba(x[tune])[:, 1])
        prob = m.predict_proba(x[val])[:, 1]
        scores = evaluate(y[val], prob, threshold)
        tracker.log(15, **scores, seconds=elapsed)
        stats = {
            "config": cfg,
            "threshold": threshold,
            "seconds": elapsed,
            "val": scores,
            "fit": len(fit),
            "tune": len(tune),
            "features": x.shape[1],
        }
        print(stats)
        (args.dest / "tabpack.json").write_text(json.dumps(stats, indent=2))
        np.save(args.dest / "tabpack_val.npy", prob)
        import joblib

        joblib.dump(m, args.dest / "tabpack.joblib", compress=3)


if __name__ == "__main__":
    main()
