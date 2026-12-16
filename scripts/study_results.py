"""Lock validation choice, then score saved models and compute paired group intervals."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from scripts.optimizer_pilot import Tracking, evaluate
from scripts.study import SEEDS, choose, manifest, network, probability
from scripts.summarize_pilot import bootstrap_metrics


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def features(dest, feature, kind):
    if feature == "pca":
        return np.load(dest / "pixels95.npy")
    x = np.load(dest / (feature + ".npy"))
    if kind != "Linear":
        with np.load(dest / (feature + "_scale.npz")) as stats:
            x = (x - stats["mean"]) / stats["std"]
    return x


def selected_candidates(families):
    chosen = {}
    for feature in ["b2", "pad"]:
        grid = [k for k in families if k.startswith(feature + "-Linear-")]
        if grid:
            chosen[feature] = max(grid, key=lambda k: families[k]["inner_auc"])
    return chosen


def lock_choices(records):
    families = {}
    for family in sorted({v["family"] for v in records.values()}):
        group = [records[family + "-" + str(seed)] for seed in SEEDS]
        families[family] = {
            "inner_auc": float(np.mean([r["inner_auc"] for r in group])),
            "val": {k: float(np.mean([r["val"][k] for r in group])) for k in group[0]["val"]},
            "seconds": float(np.median([r["seconds"] for r in group])),
            "params_n": group[0]["params_n"],
        }
    tuned = selected_candidates(families)
    candidates = {
        k: v
        for k, v in families.items()
        if not k.startswith(("b2-Linear", "pad-Linear"))
        or k.endswith("0.001-0.3")
        or k in tuned.values()
    }
    winner = choose(candidates)
    return {
        "families": families,
        "tuned": tuned,
        "winner": winner + "-42",
        "eligible": sorted(candidates),
    }


def intervals(scores, records, y, groups, reps=5000):
    _, g = np.unique(groups, return_inverse=True)
    count = g.max() + 1
    rng = np.random.default_rng(42)
    weights = rng.multinomial(count, np.full(count, 1 / count), size=reps)[:, g].astype("float32")
    boot = {}
    for family in sorted({r["family"] for r in records.values()}):
        estimates = []
        for seed in SEEDS:
            key = family + "-" + str(seed)
            estimates.append(bootstrap_metrics(y, scores[key], records[key]["threshold"], weights))
        boot[family] = np.mean(estimates, axis=0, dtype=np.float64)

    def report(z):
        return {
            name: np.quantile(z[:, i], [0.025, 0.975]).tolist()
            for i, name in enumerate(["auc", "f2"])
        }

    result = {}
    pairs = {}
    for f in ("pca", "b2"):
        pairs[f + "_H3"] = (f + "-TabM-Adam-0.001-0.2", f + "-MLP-Adam-0.001-0.2")
        for kind in ("MLP", "TabM"):
            pairs[f + "_" + kind + "_Muon"] = (
                f + "-" + kind + "-Muon-0.01-0.2",
                f + "-" + kind + "-Adam-0.001-0.2",
            )
    base = "-Linear-Adam-0.001-0.3"
    pairs["H1"] = ("v2" + base, "b2" + base)
    pairs["H2"] = ("pad" + base, "b2" + base)
    chosen = selected_candidates(
        {
            k: {
                "inner_auc": float(
                    np.mean([records[k + "-" + str(seed)]["inner_auc"] for seed in SEEDS])
                )
            }
            for k in boot
        }
    )
    if len(chosen) == 2:
        pairs["H2_tuned"] = (chosen["pad"], chosen["b2"])
        for f in chosen:
            pairs[f + "_tuning"] = (chosen[f], f + base)
    for name, (a, b) in pairs.items():
        if a not in boot or b not in boot:
            continue
        point = {
            key: float(
                np.mean(
                    [
                        records[a + "-" + str(s)]["test"][key]
                        - records[b + "-" + str(s)]["test"][key]
                        for s in SEEDS
                    ]
                )
            )
            for key in ("auc", "f2")
        }
        result[name] = {"a": a, "b": b, "delta": point, "ci": report(boot[a] - boot[b])}
    if "pca_H3" in result and "b2_H3" in result:
        for name, terms in [
            ("interaction", [(1, pairs["b2_H3"]), (-1, pairs["pca_H3"])]),
            ("geometry_tuning", [(1, pairs["H2_tuned"]), (-1, pairs["H2"])]),
        ]:
            result[name] = {
                "ci": report(sum(s * (boot[a] - boot[b]) for s, (a, b) in terms)),
                "delta": {
                    m: float(
                        sum(
                            s
                            * np.mean(
                                [
                                    records[a + "-" + str(i)]["test"][m]
                                    - records[b + "-" + str(i)]["test"][m]
                                    for i in SEEDS
                                ]
                            )
                            for s, (a, b) in terms
                        )
                    )
                    for m in ["auc", "f2"]
                },
            }
    return result


def main(args):
    torch.set_num_threads(2)
    d = args.dest
    rows, sha = manifest(args.root)
    records = {}
    for feature in ("pca", "b2", "pad", "v2"):
        records.update(read(d / (feature + "-runs.json")))
    assert len(records) == 54 and all(r["params"]["manifest"] == sha for r in records.values())
    frozen = lock_choices(records)
    lock = d / "selection.json"
    if lock.exists() and read(lock) != frozen:
        raise ValueError("Selection has changed")
    save(lock, frozen)
    print("Selected by validation", frozen["winner"], frozen["tuned"], flush=True)
    if args.lock_only:
        return
    test = np.flatnonzero([r["split"] == "test" for r in rows])
    val = np.flatnonzero([r["split"] == "val" for r in rows])
    y = np.array([rows[i]["label"] == "PNEUMONIA" for i in test])
    groups = np.array([rows[i]["filename_group"] for i in test])
    assert len(y) == 598 and sum(y) == 377
    tracker = Tracking("http://127.0.0.1:5000", args.experiment)
    scores = {}
    for key, r in records.items():
        p = r["params"]
        x = features(d, p["feature"], p["kind"])
        model = network(p["kind"], x.shape[1], p["drop"])
        model.load_state_dict(
            torch.load(d / (p["key"] + ".pt"), weights_only=True, map_location="cpu")
        )
        model.eval()
        with torch.inference_mode():

            def predict(ids, model=model, x=x):
                return torch.cat(
                    [probability(model(batch)) for batch in torch.from_numpy(x[ids]).split(256)]
                ).numpy()

            assert np.allclose(predict(val), np.load(d / (key + "-scores.npz"))["val"], atol=2e-6)
            pred = predict(test)
        scores[key] = pred
        r["test"] = dict(
            **evaluate(y, pred, r["threshold"]),
            ap=float(average_precision_score(y, pred)),
            brier=float(np.mean((pred - y) ** 2)),
        )
    np.savez(d / "test_scores.npz", y=y, groups=groups, **scores)
    for family, stats in frozen["families"].items():
        group = [records[family + "-" + str(s)] for s in SEEDS]
        stats["test"] = {m: float(np.mean([r["test"][m] for r in group])) for m in group[0]["test"]}
        stats["auc_sd"] = float(np.std([r["test"]["auc"] for r in group], ddof=1))
        with tracker.run("Test · " + family, {"seeds": "17,42,71", "manifest": sha}):
            tracker.log(15, **stats["test"])
    summary = dict(
        **frozen, manifest=sha, records=records, intervals=intervals(scores, records, y, groups)
    )
    save(d / "study.json", summary)
    print(json.dumps(summary["intervals"], indent=1))
    print("Service", frozen["winner"], records[frozen["winner"]])
    with (d / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file)
        w.writerow(["test_index", "group_index", "label", *scores])
        group_ids = np.unique(groups, return_inverse=True)[1]
        for j in range(len(test)):
            w.writerow([j, group_ids[j], int(y[j]), *[float(scores[k][j]) for k in scores]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--experiment", default="2")
    p.add_argument("--lock-only", action="store_true")
    main(p.parse_args())
