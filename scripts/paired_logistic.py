"""Post-hoc control using the exact two PCA matrices of the frozen MLP/TabM study."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from scripts.optimizer_pilot import Tracking, evaluate, select_threshold
from scripts.study import SEEDS, inner, manifest
from scripts.summarize_pilot import bootstrap_metrics


def fit_predict(x, y, train, check):
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1500, tol=1e-4)
    start = time.perf_counter()
    model.fit(x[train], y[train])
    elapsed = time.perf_counter() - start
    assert model.n_iter_.max() < 1500
    prob = model.predict_proba(x[check])[:, 1]
    assert np.allclose(expit(x[check] @ model.coef_[0] + model.intercept_[0]), prob)
    return model, prob, elapsed


def compare(y, groups, scores, threshold, paired):
    _, g = np.unique(groups, return_inverse=True)
    n = int(g.max() + 1)
    w = (
        np.random.default_rng(42)
        .multinomial(n, np.full(n, 1 / n), size=5000)[:, g]
        .astype("float32")
    )
    point = np.ones((1, len(y)))

    def diff(weights):
        baseline = bootstrap_metrics(y, scores, threshold, weights)
        return (
            np.mean(
                [bootstrap_metrics(y, p, t, weights) for p, t in paired], axis=0, dtype=np.float64
            )
            - baseline
        )

    ci = np.quantile(diff(w), [0.025, 0.975], axis=0)
    estimate = diff(point)[0]
    return {
        name: {"delta": float(estimate[j]), "ci": ci[:, j].tolist()}
        for j, name in enumerate(["auc", "f2"])
    }


def main(root, d, output, experiment):
    rows, sha = manifest(root)
    s = json.loads((d / "study.json").read_text(encoding="utf-8"))
    assert sha == s["manifest"]
    with (d / "scores.csv").open(encoding="utf-8") as f:
        ref = list(csv.DictReader(f))
    y = np.array([r["label"] == "PNEUMONIA" for r in rows])
    tr, val, test = [
        np.flatnonzero([r["split"] == k for r in rows]) for k in ["train", "val", "test"]
    ]
    fit, tune = inner(rows)
    assert (len(fit), len(tune), len(tr), len(val), len(test)) == (3041, 761, 3802, 951, 598)
    group = np.array([rows[i]["filename_group"] for i in test])
    ids = np.unique(group, return_inverse=True)[1]
    assert len(ref) == len(test) and all(
        int(r["label"]) == y[test[i]]
        and int(r["test_index"]) == i
        and int(r["group_index"]) == ids[i]
        for i, r in enumerate(ref)
    )
    xi, xf = [np.load(d / name) for name in ["inner.npy", "pixels95.npy"]]
    assert xi.shape == (len(rows), 166) and xf.shape == (len(rows), 169)
    output.mkdir(exist_ok=True, parents=True)
    params = {
        "C": 1.0,
        "solver": "lbfgs",
        "manifest": sha,
        "post_hoc": True,
        "paired_replicates": 5000,
        "random_seed": 42,
    }
    tracker = Tracking("http://127.0.0.1:5000", experiment)
    with tracker.run("PCA · logistic regression · paired control", params):
        mi, vi, si = fit_predict(xi, y, fit, tune)
        threshold = select_threshold(y[tune], vi)
        mf, vf, sf = fit_predict(xf, y, tr, np.r_[val, test])
        pv, pt = np.split(vf, [len(val)])
        result = {
            "params": params,
            "threshold": threshold,
            "val": evaluate(y[val], pv, threshold),
            "test": evaluate(y[test], pt, threshold),
            "fit_seconds": [si, sf],
            "iterations": [int(m.n_iter_[0]) for m in [mi, mf]],
            "matrix_sha256": [hashlib.sha256(x.tobytes()).hexdigest() for x in [xi, xf]],
            "contrasts": {},
        }
        for kind in ["TabM", "MLP"]:
            keys = [f"pca-{kind}-Adam-0.001-0.2-{seed}" for seed in SEEDS]
            pairs = [
                (np.array([float(r[key]) for r in ref]), s["records"][key]["threshold"])
                for key in keys
            ]
            result["contrasts"][kind] = compare(y[test], group, pt, threshold, pairs)
        tracker.log(1, **result["test"], threshold=threshold, fit_seconds=sf)
        (output / "logistic.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        np.savez(
            output / "logistic.npz",
            coef=mf.coef_,
            bias=mf.intercept_,
            threshold=threshold,
            inner_coef=mi.coef_,
            inner_bias=mi.intercept_,
        )
        with (output / "logistic.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["test_index", "group_index", "label", "score"])
            writer.writerows((i, int(ids[i]), int(y[test[i]]), float(v)) for i, v in enumerate(pt))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dest", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--experiment", default="0")
    args = p.parse_args()
    main(args.root, args.dest, args.output, args.experiment)
