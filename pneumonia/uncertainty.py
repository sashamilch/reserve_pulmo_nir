"""Оценить неопределённость тестовых метрик по сохранённым прогнозам."""

import csv
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score


def bootstrap_intervals(predictions, threshold, repetitions=2000, seed=42):
    with predictions.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    y = np.array([r["label"] == "PNEUMONIA" for r in rows])
    score = np.array([float(r["score"]) for r in rows])
    positive = score >= threshold
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["filename_group"]].append(i)
    strata = [[], []]
    for indices in groups.values():
        if len(set(y[indices])) != 1:
            raise ValueError("Разные метки в одной тестовой серии")
        strata[int(y[indices[0]])].append(indices)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repetitions):
        sampled = [
            grouping[j]
            for grouping in strata
            for j in rng.integers(len(grouping), size=len(grouping))
        ]
        idx = np.concatenate(sampled)
        actual = y[idx]
        predicted = positive[idx]
        draws.append(
            (
                roc_auc_score(actual, score[idx]),
                predicted[actual].mean(),
                (~predicted[~actual]).mean(),
            )
        )
    limits = np.quantile(draws, [0.025, 0.975], axis=0).T
    return {
        "series": len(groups),
        "repetitions": repetitions,
        "seed": seed,
        "intervals": {
            k: v.tolist()
            for k, v in zip(["roc_auc", "sensitivity", "specificity"], limits, strict=True)
        },
    }
