"""Matched Adam / Muon pilot. Uses only the training partition of splits.csv."""

import argparse
import csv
import hashlib
import io
import json
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image, ImageOps
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

SEEDS = (17, 42, 71)
RATES = {"Adam": (0.0003, 0.001, 0.003), "Muon": (0.005, 0.01, 0.02)}
EPOCHS = 15
BATCH = 128
SIDE = 128
AUX_LR = 0.001


class HiddenMuon(torch.optim.Optimizer):
    """Single-device Muon for dense hidden matrices, FP32, no weight decay.

    Newton-Schulz polynomial and shape scaling follow Keller Jordan's Muon
    (https://github.com/KellerJordan/Muon). PyTorch 2.8 has no native Muon.
    """

    def __init__(self, parameters, lr):
        super().__init__(parameters, {"lr": lr})
        if any(p.ndim != 2 for group in self.param_groups for p in group["params"]):
            raise ValueError("Muon requires two-dimensional hidden weights")

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "velocity" not in state:
                    state["velocity"] = torch.zeros_like(p)
                velocity = state["velocity"]
                velocity.lerp_(p.grad, 0.05)
                step = torch.lerp(p.grad, velocity, 0.95)
                tall = step.size(0) > step.size(1)
                if tall:
                    step = step.T
                step = step / (step.norm() + 1e-7)
                for _ in range(5):
                    gram = step @ step.T
                    polynomial = 2.0315 * (gram @ gram) - 4.775 * gram
                    step = 3.4445 * step + polynomial @ step
                scale = max(1, p.shape[0] / p.shape[1]) ** 0.5
                p.add_(step.T if tall else step, alpha=-group["lr"] * scale)


def build_network(dim):
    return nn.Sequential(
        nn.Linear(dim, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, 1),
    )


def make_optimizers(model, method, lr):
    hidden = [model[0].weight, model[3].weight]
    params = set(hidden)
    remaining = [p for p in model.parameters() if p not in params]
    optimizer = {"Adam": torch.optim.Adam, "Muon": HiddenMuon}[method]
    return optimizer(hidden, lr=lr), torch.optim.Adam(remaining, lr=AUX_LR)


def grouped_parts(rows):
    groups = [row["filename_group"] for row in rows]
    labels = [row["label"] for row in rows]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = [idx for _, idx in splitter.split(groups, labels, groups)]
    return np.concatenate(folds[:3]), folds[3], folds[4]


def fit_projection(pixels, fit):
    # Form the sample Gram matrix in blocks to avoid a 16384 x 16384 covariance.
    mean = np.empty(pixels.shape[1], dtype=np.float64)
    gram = np.zeros((len(fit), len(fit)), dtype=np.float64)
    for start in range(0, pixels.shape[1], 512):
        block = slice(start, start + 512)
        centered = pixels[fit, block].astype(np.float64)
        mean[block] = centered.mean(axis=0)
        centered -= mean[block]
        gram += centered @ centered.T
    values, vectors = np.linalg.eigh(gram)
    values = np.maximum(0, values[::-1])
    if not values[0]:
        raise ValueError("Training images have zero variance")
    explained = values.cumsum() / values.sum()
    rank = int(np.searchsorted(explained, 0.95)) + 1
    left = vectors[:, ::-1][:, :rank] / np.sqrt(values[:rank])
    basis = np.empty((rank, len(mean)), dtype=np.float32)
    for start in range(0, len(mean), 512):
        block = slice(start, start + 512)
        basis[:, block] = left.T @ (pixels[fit, block] - mean[block])
    return {
        "mean": mean.astype("float32"),
        "basis": basis,
        "scale": np.sqrt(values[:rank] / len(fit)).astype("float32"),
        "explained": float(explained[rank - 1]),
    }


def project(pixels, projection):
    result = np.empty((len(pixels), len(projection["basis"])), dtype=np.float32)
    for start in range(0, len(pixels), 128):
        batch = slice(start, start + 128)
        result[batch] = (pixels[batch] - projection["mean"]) @ projection["basis"].T
    return result / projection["scale"]


def select_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f2 = 5 * precision[:-1] * recall[:-1] / np.maximum(4 * precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.flatnonzero(f2 == f2.max())[-1]])


def evaluate(y, scores, threshold):
    pred = scores >= threshold
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    tn = int(np.sum(~pred & ~y))
    return {
        "auc": float(roc_auc_score(y, scores)),
        "precision": tp / max(1, tp + fp),
        "recall": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "f2": 5 * tp / (5 * tp + 4 * fn + fp),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


class Tracking:
    """Track local jobs through the REST API without importing the MLflow server."""

    def __init__(self, url, experiment):
        self.url = url.rstrip("/") + "/api/2.0/mlflow/runs/"
        self.experiment = experiment
        self.client = requests.Session()
        self.client.trust_env = False

    def post(self, endpoint, **payload):
        response = self.client.post(self.url + endpoint, json=payload, timeout=15)
        response.raise_for_status()
        return response.json()

    @contextmanager
    def run(self, name, params):
        data = self.post(
            "create",
            experiment_id=self.experiment,
            run_name=name,
            start_time=int(time.time() * 1000),
        )
        self.run_id = data["run"]["info"]["run_id"]
        status = "FAILED"
        try:
            self.post(
                "log-batch",
                run_id=self.run_id,
                params=[{"key": k, "value": str(v)} for k, v in params.items()],
            )
            yield self.run_id
            status = "FINISHED"
        finally:
            self.post("update", run_id=self.run_id, status=status, end_time=int(time.time() * 1000))

    def log(self, step, **metrics):
        timestamp = int(time.time() * 1000)
        self.post(
            "log-batch",
            run_id=self.run_id,
            metrics=[
                {"key": k, "value": float(v), "step": step, "timestamp": timestamp}
                for k, v in metrics.items()
            ],
        )


def load_pixels(root, rows, tracking):
    pixels = np.empty((len(rows), SIDE * SIDE), dtype=np.uint8)
    with zipfile.ZipFile(root / "sources/pediatric-pneumonia-chest-xray.zip") as archive:
        for i, row in enumerate(rows):
            payload = archive.read(row["path"])
            if hashlib.sha256(payload).hexdigest() != row["sha256"]:
                raise ValueError("Image checksum mismatch: " + row["path"])
            with Image.open(io.BytesIO(payload)) as img:
                frame = ImageOps.pad(img.convert("L"), (SIDE, SIDE), Image.Resampling.BILINEAR)
                pixels[i] = np.asarray(frame).reshape(-1)
            if (i + 1) % 250 == 0 or i + 1 == len(rows):
                tracking.log(i + 1, images_processed=i + 1, progress=(i + 1) / len(rows))
                print(f"Decoded {i + 1}/{len(rows)}", flush=True)
    return pixels


def train(x, y, parts, method, lr, seed, tracking, dest, params):
    fit, tune, _ = parts
    name = f"MLP · {method} · {lr:g} · seed {seed}"
    torch.manual_seed(seed)
    net = build_network(x.size(1))
    optimizers = make_optimizers(net, method, lr)
    labels = torch.from_numpy(y.astype("float32"))
    criterion = nn.BCEWithLogitsLoss()
    history = []
    elapsed = 0.0
    with tracking.run(name, dict(params, optimizer=method, hidden_lr=lr, seed=seed)) as run_id:
        for epoch in range(1, EPOCHS + 1):
            start = time.perf_counter()
            net.train()
            loss_sum = 0
            for ids in torch.as_tensor(fit)[torch.randperm(len(fit))].split(BATCH):
                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)
                loss = criterion(net(x[ids]).flatten(), labels[ids])
                loss.backward()
                for opt in optimizers:
                    opt.step()
                loss_sum += loss.item() * len(ids)
            elapsed += time.perf_counter() - start
            net.eval()
            with torch.no_grad():
                logits = net(x[tune]).flatten()
                scores = logits.sigmoid().numpy()
                val_loss = criterion(logits, labels[tune]).item()
            metrics = evaluate(y[tune], scores, 0.5)
            log = dict(
                train_loss=loss_sum / len(fit),
                inner_loss=val_loss,
                train_seconds=elapsed,
                **{"inner_" + k: v for k, v in metrics.items()},
            )
            tracking.log(epoch, **log)
            history.append(log)
        checkpoint = dest / f"{method}-{lr:g}-{seed}.pt"
        torch.save(net.state_dict(), checkpoint)
        item = {
            "method": method,
            "lr": lr,
            "seed": seed,
            "run_id": run_id,
            "history": history,
            "checkpoint": checkpoint.name,
            "threshold": select_threshold(y[tune], scores),
        }
        checkpoint.with_suffix(".json").write_text(json.dumps(item, indent=2))
    print(name, round(metrics["auc"], 4), round(elapsed, 2), flush=True)
    return item


def main(root, dest, url, experiment):
    torch.set_num_threads(2)
    manifest = root / "data/splits.csv"
    with manifest.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    parts = grouped_parts(rows)
    fit, tune, hold = parts
    y = np.array([r["label"] == "PNEUMONIA" for r in rows])
    tracking = Tracking(url, experiment)
    dest.mkdir(parents=True, exist_ok=False)
    params = {
        "split_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "partition": "train only",
        "fit": len(fit),
        "tune": len(tune),
        "hold": len(hold),
        "torch": str(torch.__version__),
        "side": SIDE,
        "variance": 0.95,
    }
    with tracking.run("PCA · train only · 128 px", params):
        start = time.perf_counter()
        pixels = load_pixels(root, rows, tracking)
        decode = time.perf_counter() - start
        start = time.perf_counter()
        projection = fit_projection(pixels, fit)
        x = torch.from_numpy(project(pixels, projection))
        del pixels
        seconds = time.perf_counter() - start
        np.savez(dest / "projection.npz", **projection)
        tracking.log(
            len(rows),
            pca_seconds=seconds,
            decode_seconds=decode,
            rank=x.size(1),
            explained=projection["explained"],
        )
    params.update(
        rank=x.size(1),
        batch_size=BATCH,
        epochs=EPOCHS,
        aux_lr=AUX_LR,
        hidden="128-64",
        dropout=0.2,
        weight_decay=0,
    )
    print(params, flush=True)
    results = []
    for i, seed in enumerate(SEEDS):
        for j in range(3):
            methods = list(RATES)
            if (i + j) % 2:
                methods.reverse()
            for method in methods:
                results.append(
                    train(x, y, parts, method, RATES[method][j], seed, tracking, dest, params)
                )
    summary = {
        "params": params,
        "decode_seconds": decode,
        "pca_seconds": seconds,
        "explained": projection["explained"],
        "runs": results,
    }
    (dest / "runs.json").write_text(json.dumps(summary, indent=2))
    compare(x, y, hold, rows, results, tracking, dest)


def compare(x, y, hold, rows, runs, tracking, dest):
    predictions = {}
    selected = []
    for method, rates in RATES.items():

        def score(lr, method=method):
            return np.mean(
                [
                    r["history"][-1]["inner_auc"]
                    for r in runs
                    if r["method"] == method and r["lr"] == lr
                ]
            )

        best = max(rates, key=score)
        for run in runs:
            if run["method"] != method or run["lr"] != best:
                continue
            net = build_network(x.size(1))
            net.load_state_dict(torch.load(dest / run["checkpoint"], weights_only=True))
            with torch.no_grad():
                scores = net.eval()(x[hold]).flatten().sigmoid().numpy()
            predictions[f"{method}_{run['seed']}"] = scores
            metrics = evaluate(y[hold], scores, run["threshold"])
            with tracking.run(
                f"Holdout · {method} · {run['seed']}",
                {
                    "source_run": run["run_id"],
                    "threshold": run["threshold"],
                    "optimizer": method,
                    "seed": run["seed"],
                    "hidden_lr": best,
                },
            ):
                tracking.log(EPOCHS, **metrics)
            selected.append(
                dict(
                    method=method, seed=run["seed"], lr=best, threshold=run["threshold"], **metrics
                )
            )
    groups = [rows[i]["filename_group"] for i in hold]
    np.savez(dest / "predictions.npz", indices=hold, y=y[hold], groups=groups, **predictions)
    (dest / "comparison.json").write_text(json.dumps(selected, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:5000")
    parser.add_argument("--experiment", required=True)
    opts = parser.parse_args()
    main(opts.root, opts.dest, opts.url, opts.experiment)
