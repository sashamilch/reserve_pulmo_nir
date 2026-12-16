"""Train paired classifiers. Keep final test scoring in a separate command."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from pneumonia.heads import network, probability
from scripts.optimizer_pilot import (
    SEEDS,
    HiddenMuon,
    Tracking,
    evaluate,
    fit_projection,
    project,
    select_threshold,
)
from scripts.study_data import manifest


def inner(rows):
    ids = np.flatnonzero([r["split"] == "train" for r in rows])
    y = [rows[i]["label"] for i in ids]
    g = [rows[i]["filename_group"] for i in ids]
    a, b = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(ids, y, g))
    return ids[a], ids[b]


def optimizers(net, method, lr):
    if method == "Adam":
        return [torch.optim.Adam(net.parameters(), lr=lr)]
    hidden = {
        p
        for n, p in net.named_parameters()
        if n in {"0.weight", "3.weight", "backbone.blocks.0.0.weight", "backbone.blocks.1.0.weight"}
    }
    if len(hidden) != 2 or method != "Muon":
        raise ValueError("Muon is restricted to two shared hidden matrices")
    return [
        HiddenMuon(list(hidden), lr),
        torch.optim.Adam([p for p in net.parameters() if p not in hidden], lr=0.001),
    ]


def verify_order(rows, keys):
    index = {k: i for i, k in enumerate(keys)}
    if not all(r["sha256"] in index for r in rows):
        raise ValueError("Mismatched Kaggle version")
    return [index[r["sha256"]] for r in rows]


def choose(candidates):
    return max(
        candidates,
        key=lambda k: (
            candidates[k]["val"]["f2"],
            candidates[k]["val"]["specificity"],
            -candidates[k].get("seconds", 0),
        ),
    )


def run_model(x, y, fit, check, params, tracker, dest, epochs=15):
    seed = params["seed"]
    torch.manual_seed(seed)
    net = network(params["kind"], x.shape[1], params["drop"])
    opts = optimizers(net, params["method"], params["lr"])
    loss_fn = nn.BCEWithLogitsLoss()
    target = torch.from_numpy(y.astype(np.float32))
    gen = torch.Generator().manual_seed(seed)
    log = []
    total = 0.0
    key = params["key"]
    with tracker.run(key, params):
        for epoch in range(1, epochs + 1):
            t = time.perf_counter()
            net.train()
            loss_sum = 0.0
            for ids in torch.as_tensor(fit)[torch.randperm(len(fit), generator=gen)].split(128):
                net.zero_grad(set_to_none=True)
                z = net(x[ids]).view(len(ids), -1)
                loss = loss_fn(z, target[ids, None].expand_as(z))
                loss.backward()
                for opt in opts:
                    opt.step()
                loss_sum += loss.item() * len(ids)
            total += time.perf_counter() - t
            net.eval()
            with torch.no_grad():
                scores = torch.cat(
                    [probability(net(x[ix])) for ix in torch.as_tensor(check).split(256)]
                )
                metrics = evaluate(y[check], scores.numpy(), 0.5)
                vals = {
                    "train_loss": loss_sum / len(fit),
                    "check_loss": nn.functional.binary_cross_entropy(scores, target[check]).item(),
                    "check_auc": metrics["auc"],
                    "train_seconds": total,
                }
                log.append(vals)
                tracker.log(epoch, **vals)
        torch.save(net.state_dict(), dest / (key + ".pt"))
        info = {
            "params": params,
            "history": log,
            "seconds": total,
            "parameters": sum(p.numel() for p in net.parameters()),
        }
        (dest / (key + ".json")).write_text(json.dumps(info, indent=2))
    print(key, round(total, 3), metrics["auc"], flush=True)
    return scores.numpy(), info


def normalize(x, fit):
    mean = x[fit].mean(0)
    std = x[fit].std(0).clip(1e-6)
    return torch.tensor((x - mean) / std), mean, std


def main(args):
    torch.set_num_threads(2)
    dest = args.dest
    rows, sha = manifest(args.root)
    assert sha == json.loads((dest / "pca.json").read_text())["manifest"]
    y = np.array([r["label"] == "PNEUMONIA" for r in rows])
    train, val = [np.flatnonzero([r["split"] == s for r in rows]) for s in ("train", "val")]
    fit, tune = inner(rows)
    print("Inner subsets", len(fit), len(tune), flush=True)
    tracker = Tracking(args.url, args.experiment)
    if args.feature == "pca":
        pixels = np.load(dest / "pixels.npy", mmap_mode="r")
        if not (dest / "inner.npy").exists():
            a = fit_projection(pixels, fit)
            np.save(dest / "inner.npy", project(pixels, a))
        xi = torch.from_numpy(np.load(dest / "inner.npy"))
        xf = torch.from_numpy(np.load(dest / "pixels95.npy"))
    else:
        d = dest / "gpu"
        order = verify_order(rows, json.loads((d / "files.json").read_text()))
        x = np.load(d / (args.feature + ".npy"))[order]
        np.save(dest / (args.feature + ".npy"), x)
        xi, _, _ = normalize(x, fit)
        xf, mean, std = normalize(x, train)
        np.savez(dest / (args.feature + "_scale.npz"), mean=mean, std=std)
    result = {}
    configs = [("Linear", "Adam", 0.001, 0.3)]
    if args.feature in ("b2", "pca"):
        configs.extend(
            [
                (kind, opt, rate, 0.2)
                for kind in ("MLP", "TabM")
                for opt, rate in (("Adam", 0.001), ("Muon", 0.01))
            ]
        )
    if args.feature in ("b2", "pad"):
        configs.extend(
            [
                ("Linear", "Adam", lr, drop)
                for lr, drop in ((0.0003, 0.0), (0.0003, 0.3), (0.001, 0.0))
            ]
        )
    for kind, method, lr, drop in configs:
        family = f"{args.feature}-{kind}-{method}-{lr}-{drop}"
        for seed in SEEDS:
            key = f"{family}-{seed}"
            if (dest / (key + "-record.json")).exists():
                result[key] = json.loads((dest / (key + "-record.json")).read_text())
                continue
            params = {
                "feature": args.feature,
                "kind": kind,
                "method": method,
                "lr": lr,
                "drop": drop,
                "seed": seed,
                "manifest": sha,
            }
            tx = xi if kind != "Linear" or args.feature == "pca" else torch.from_numpy(x)
            fx = xf if kind != "Linear" or args.feature == "pca" else torch.from_numpy(x)
            # Fixed horizon keeps architecture comparisons at equal update counts.
            ins, info = run_model(tx, y, fit, tune, dict(params, key=key + "-inner"), tracker, dest)
            vals, final = run_model(
                fx, y, train, val, dict(params, key=key + "-refit"), tracker, dest
            )
            threshold = select_threshold(y[tune], ins)
            result[key] = {
                "params": final["params"],
                "family": family,
                "threshold": threshold,
                "val": evaluate(y[val], vals, threshold),
                "inner_auc": info["history"][-1]["check_auc"],
                "seconds": final["seconds"],
                "params_n": final["parameters"],
                "inner_seconds": info["seconds"],
            }
            np.savez(dest / (key + "-scores.npz"), inner=ins, val=vals)
            (dest / (key + "-record.json")).write_text(json.dumps(result[key], indent=2))
    (dest / (args.feature + "-runs.json")).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("feature", choices=["pca", "b2", "pad", "v2"])
    p.add_argument("--experiment", default="2")
    p.add_argument("--url", default="http://127.0.0.1:5000")
    main(p.parse_args())
