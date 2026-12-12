"""Reproduce the two diagnostic plots from per-image predictions, without fitting a model."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.predictions.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    scores = np.array([float(r["score"]) for r in rows])
    labels = np.array([r["label"] == "PNEUMONIA" for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    precision, recall, _ = precision_recall_curve(labels, scores)
    ap = average_precision_score(labels, scores)
    axes[0].plot(recall, precision, color="#187b78", lw=2.4)
    axes[0].axhline(labels.mean(), color="#985033", linestyle="--", label="Доля PNEUMONIA")
    axes[0].set(
        xlabel="Полнота", ylabel="Точность положительного ответа", title=f"Кривая PR · AP {ap:.3f}"
    )
    axes[0].legend()
    bins = np.minimum((scores * 10).astype(int), 9)
    groups = []
    for k in sorted(set(bins)):
        mask = bins == k
        groups.append(
            {
                "bin": int(k),
                "n": int(mask.sum()),
                "mean_score": float(scores[mask].mean()),
                "observed": float(labels[mask].mean()),
            }
        )
    axes[1].plot([0, 1], [0, 1], "--", color="#777")
    axes[1].scatter(
        [r["mean_score"] for r in groups],
        [r["observed"] for r in groups],
        s=[14 + 2 * r["n"] for r in groups],
        color="#157c7b",
        alpha=0.78,
    )
    axes[1].set(
        xlabel="Средняя оценка группы", ylabel="Доля меток PNEUMONIA", title="Проверка калибровки"
    )
    for ax in axes:
        ax.set(xlim=(-0.035, 1.035), ylim=(-0.035, 1.035))
        ax.grid(alpha=0.22)
    fig.savefig(args.output / "pr-calibration.png", dpi=170)
    plt.close(fig)
    metrics = {
        "n": len(rows),
        "ap": float(ap),
        "prevalence": float(labels.mean()),
        "brier": float(brier_score_loss(labels, scores)),
        "groups": groups,
    }
    (args.output / "calibration.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(metrics["ap"], metrics["brier"])


if __name__ == "__main__":
    main()
