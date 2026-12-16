"""Training-only nuisance controls and variance sweep, evaluated only on validation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from scripts.study_data import manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    d = args.dest
    rows, sha = manifest(args.root)
    fit, val = [np.flatnonzero([r["split"] == k for r in rows]) for k in ("train", "val")]
    y = np.array([r["label"] == "PNEUMONIA" for r in rows])
    pix = np.load(d / "pixels.npy", mmap_mode="r")
    dims = np.array([[int(r["width"]), int(r["height"])] for r in rows])
    x = np.column_stack([dims, dims[:, 0] / dims[:, 1], pix.mean(1), (pix <= 5).mean(1)])
    out = {"manifest": sha, "models": {}}

    def control(name, x):
        start = time.perf_counter()
        scaler = StandardScaler().fit(x[fit])
        clf = LogisticRegression(max_iter=1500, C=1.0).fit(scaler.transform(x[fit]), y[fit])
        p = clf.predict_proba(scaler.transform(x[val]))[:, 1]
        out["models"][name] = {
            "val_auc": float(roc_auc_score(y[val], p)),
            "seconds": time.perf_counter() - start,
            "d": x.shape[1],
        }
        np.savez(
            d / (name + "_control.npz"),
            mean=scaler.mean_,
            scale=scaler.scale_,
            coef=clf.coef_,
            bias=clf.intercept_,
            val=p,
        )

    control("geometry", x[:, :3])
    control("nuisance", x)
    start = time.perf_counter()
    gram = np.zeros((len(fit), len(fit)))
    for i in range(0, pix.shape[1], 512):
        block = pix[fit, i : i + 512].astype("float64")
        block -= block.mean(0)
        gram += block @ block.T
    eig, v = np.linalg.eigh(gram)
    eig = eig[::-1].clip(0)
    curve = eig.cumsum() / eig.sum()
    np.save(d / "variance.npy", curve)
    k = np.searchsorted(curve, 0.99) + 1
    # Compute only the validation projection, training scores follow from the SVD.
    projected = np.zeros((len(val), len(fit)))
    for i in range(0, pix.shape[1], 512):
        block = pix[fit, i : i + 512].astype("float64")
        mu = block.mean(0)
        projected += (pix[val, i : i + 512] - mu) @ (block - mu).T
    scores = np.zeros((len(y), k))
    scores[fit] = v[:, ::-1][:, :k] * np.sqrt(eig[:k])
    scores[val] = projected @ v[:, ::-1][:, :k] / np.sqrt(eig[:k])
    out["projection_seconds"] = time.perf_counter() - start
    for target in [90, 95, 99]:
        count = int(np.searchsorted(curve, target / 100)) + 1
        control("pca" + str(target), scores[:, :count])
    print(out)
    (d / "controls.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
