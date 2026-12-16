"""Plot matched training curves and estimate paired group-bootstrap intervals."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def bootstrap_metrics(y, scores, threshold, weights):
    # Weighted Mann-Whitney statistic. Give tied positive-negative pairs half credit.
    order = scores.argsort()
    first = np.r_[0, 1 + np.flatnonzero(np.diff(scores[order]))]
    ordered_weights = weights[:, order]
    pos = np.add.reduceat(ordered_weights * y[order], first, axis=1)
    neg = np.add.reduceat(ordered_weights * ~y[order], first, axis=1)
    wins = (pos * (neg.cumsum(axis=1) - 0.5 * neg)).sum(axis=1)
    auc = wins / (pos.sum(axis=1) * neg.sum(axis=1))
    pred = scores >= threshold
    tp = weights[:, y & pred].sum(axis=1)
    fp = weights[:, ~y & pred].sum(axis=1)
    fn = weights[:, y & ~pred].sum(axis=1)
    return np.column_stack((auc, 5 * tp / (5 * tp + fp + 4 * fn)))


def paired_interval(data, selected, repetitions=5000):
    y = data["y"]
    _, group = np.unique(data["groups"], return_inverse=True)
    count = int(group.max()) + 1
    rng = np.random.default_rng(42)
    deltas = []
    for start in range(0, repetitions, 100):
        frequency = rng.multinomial(
            count, np.full(count, 1 / count), size=min(100, repetitions - start)
        )
        weights = frequency[:, group]
        weights = weights[(weights[:, y].sum(1) > 0) & (weights[:, ~y].sum(1) > 0)]
        differences = []
        for row in selected:
            method, seed = row["method"], row["seed"]
            values = bootstrap_metrics(y, data[f"{method}_{seed}"], row["threshold"], weights)
            differences.append(values if method == "Muon" else -values)
        deltas.append(np.sum(differences, axis=0) / (len(selected) // 2))
    bounds = np.quantile(np.vstack(deltas), [0.025, 0.975], axis=0)
    return {"auc": bounds[:, 0].tolist(), "f2": bounds[:, 1].tolist()}


def curves(dest, selected_runs):
    colors = {"Adam": "#10658B", "Muon": "#BA4D16"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.55))
    for ax, key, title in zip(axes, ["inner_loss", "inner_auc"], ["Кросс-энтропия", "ROC-AUC"]):
        for method, color in colors.items():
            runs = [r for r in selected_runs if r["method"] == method]
            history = np.array([[v[key] for v in run["history"]] for run in runs])
            steps = np.arange(1, history.shape[1] + 1)
            ax.fill_between(steps, history.min(0), history.max(0), color=color, alpha=0.12, lw=0)
            ax.plot(
                steps,
                history.mean(0),
                label=method,
                color=color,
                lw=2.1,
                linestyle="-" if method == "Adam" else "--",
            )
        ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
        ax.set_xlim(1, 15)
        ax.set_xlabel("Эпоха", color="#32495B")
        ax.set_title(title, loc="left", weight="bold", pad=9, color="#172F42", fontsize=13)
        ax.grid(axis="y", color="#DAE3E7", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#BDCCD4")
        ax.tick_params(length=0, pad=5, colors="#32495B")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.2f}".replace(".", ",")))
    axes[0].legend(frameon=False, loc="upper right", fontsize=11)
    fig.subplots_adjust(left=0.063, right=0.981, top=0.863, bottom=0.18, wspace=0.24)
    fig.savefig(dest / "curves.png", dpi=220)
    plt.close(fig)


def summarize(dest):
    report = json.loads((dest / "runs.json").read_text())
    selected = json.loads((dest / "comparison.json").read_text())
    best = {(r["method"], r["lr"]) for r in selected}
    runs = [r for r in report["runs"] if (r["method"], r["lr"]) in best]
    summary = {k: v for k, v in report.items() if k != "runs"}
    summary["grid"] = []
    summary["means"] = {}
    for method in ["Adam", "Muon"]:
        chosen = [r for r in selected if r["method"] == method]
        summary["means"][method] = {
            key: float(np.mean([r[key] for r in chosen]))
            for key in ["auc", "precision", "recall", "specificity", "f2"]
        }
        for lr in sorted({r["lr"] for r in report["runs"] if r["method"] == method}):
            history = [
                r["history"][-1] for r in report["runs"] if r["method"] == method and r["lr"] == lr
            ]
            summary["grid"].append(
                {
                    "method": method,
                    "lr": lr,
                    "mean_inner_auc": float(np.mean([r["inner_auc"] for r in history])),
                    "median_train_s": float(np.median([r["train_seconds"] for r in history])),
                }
            )
    with np.load(dest / "predictions.npz") as archive:
        data = dict(archive)
    for row in selected:
        scores = data[f"{row['method']}_{row['seed']}"]
        if not np.isclose(roc_auc_score(data["y"], scores), row["auc"]):
            raise ValueError("Prediction and metric mismatch")
    summary["groups"] = len(np.unique(data["groups"]))
    summary["positive"] = int(data["y"].sum())
    summary["paired_ci"] = paired_interval(data, selected)
    summary["selected"] = selected
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    curves(dest, runs)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    summarize(parser.parse_args().dest)
