"""Обучить двоичный фильтр на неизменных признаках той же EfficientNetB2."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from pneumonia.model import load_artifact, prepare_image


def digest(s):
    return hashlib.sha256(("gate-v1:" + s).encode()).hexdigest()


def partition(key):
    b = int(digest(key)[:8], 16) % 100
    return "train" if b < 65 else "val" if b < 81 else "test"


def main(root, categories, output=None):
    gate = root / "gate"
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(3)
    model_path = root / "models/model.pt"
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    model, transform, _ = load_artifact(model_path)
    all_rows = []
    all_x = []
    for kind in categories:
        cache = gate / (kind + "-" + model_hash[:12] + ".pt")
        if not cache.exists():
            groups, data = [], []
            if kind == "child":
                with (root / "data/splits.csv").open(encoding="utf8") as file:
                    rows = list(csv.DictReader(file))
                with zipfile.ZipFile(root / "sources/pediatric-pneumonia-chest-xray.zip") as z:
                    for split, limit in (("train", 600), ("val", 140), ("test", 150)):
                        seen = set()
                        for row in sorted(rows, key=lambda a: digest(a["path"])):
                            if row["split"] != split or row["filename_group"] in seen:
                                continue
                            seen.add(row["filename_group"])
                            groups.append((kind, row["path"], row["filename_group"], split))
                            data.append(z.read(row["path"]))
                            if len(seen) == limit:
                                break
            elif kind == "limb":
                with zipfile.ZipFile(gate / "sources/frac.zip") as z:
                    names = sorted(
                        [p for p in z.namelist() if "/images/" in p and p.lower().endswith(".jpg")],
                        key=digest,
                    )[:400]
                    for name in names:
                        groups.append((kind, name, name, partition(name)))
                        data.append(z.read(name))
            elif kind == "photo":
                with (gate / "photos/photos.csv").open(encoding="utf8") as file:
                    for row in csv.DictReader(file):
                        group = "caltech/" + row["category"]
                        groups.append((kind, row["row"], group, partition(group)))
                        data.append((gate / "photos" / row["path"]).read_bytes())
            else:
                with (gate / "views/views.csv").open(encoding="utf8") as file:
                    for row in csv.DictReader(file):
                        if row["category"] == kind:
                            groups.append(
                                (kind, row["source_id"], row["group"], partition(row["group"]))
                            )
                            data.append((gate / "views" / row["path"]).read_bytes())
            if not data:
                raise ValueError(f"No data: {kind}")
            feats = []
            records = []
            with torch.inference_mode():
                for start in range(0, len(data), 8):
                    batch = []
                    for spec, raw in zip(
                        groups[start : start + 8], data[start : start + 8], strict=True
                    ):
                        try:
                            with Image.open(io.BytesIO(raw)) as im:
                                tensor = prepare_image(im.convert("L"), transform)
                        except OSError as exc:
                            print("Unreadable image excluded:", spec[1], str(exc), flush=True)
                            continue
                        batch.append(tensor)
                        records.append(
                            [*spec, hashlib.sha256(tensor.numpy().tobytes()).hexdigest()]
                        )
                    if batch:
                        feats.append(model.encoder(torch.stack(batch)).cpu())
            tmp = cache.with_suffix(".part")
            torch.save((records, torch.cat(feats)), tmp)
            tmp.replace(cache)
        records, features = torch.load(cache, weights_only=True)
        all_rows.extend(records)
        all_x.extend(features.numpy())
        print(kind, len(records), flush=True)
    if len(categories) < 6:
        return
    # При точном совпадении пикселей оставляем одну запись, отдавая приоритет тесту.
    seen = set()
    take = []
    for i in sorted(
        range(len(all_rows)), key=lambda i: {"test": 0, "val": 1, "train": 2}[all_rows[i][3]]
    ):
        sig = all_rows[i][4]
        if sig not in seen:
            take.append(i)
            seen.add(sig)
    x = np.array(all_x)[take]
    rows = [all_rows[i] for i in take]
    with ((output or gate) / "manifest.csv").open("w", newline="", encoding="utf8") as file:
        w = csv.writer(file)
        w.writerow(["category", "source", "group", "split", "pixel_sha256"])
        w.writerows(rows)
    cls = np.array([r[0] for r in rows])
    split = np.array([r[3] for r in rows])
    y = np.isin(cls, ["child", "nih_child"]).astype(int)
    train, val = split == "train", split == "val"
    norm = StandardScaler().fit(x[train])
    reg = LogisticRegression(C=0.02, max_iter=500, random_state=42, class_weight="balanced")
    reg.fit(norm.transform(x[train]), y[train])
    coef = (reg.coef_[0] / norm.scale_).astype("float32")
    bias = float(reg.intercept_[0] - np.dot(coef, norm.mean_))
    scores = torch.sigmoid(torch.from_numpy(x) @ torch.from_numpy(coef) + bias).numpy()
    neg = ["adult", "lateral", "limb", "photo"]
    threshold = max(
        float(
            np.nextafter(
                np.quantile(scores[val & (cls == k)], 0.95, method="higher"), 1.0, dtype=np.float64
            )
        )
        for k in neg
    )
    threshold = float(np.nextafter(np.float32(threshold), np.float32(1)))
    gate_file = (output or root / "models") / "input_gate.pt"
    torch.save(
        {
            "weight": torch.from_numpy(coef),
            "bias": bias,
            "threshold": threshold,
            "encoder_sha256": model_hash,
        },
        gate_file,
    )
    metrics = {"threshold": threshold, "encoder_sha256": model_hash, "categories": {}}
    for s in ("train", "val", "test"):
        mask = split == s
        metrics[s + "_auc"] = float(roc_auc_score(y[mask], scores[mask]))
        for k in categories:
            by = mask & (cls == k)
            metrics["categories"].setdefault(k, {})[s] = {
                "n": int(by.sum()),
                "accepted": int((scores[by] >= threshold).sum()),
            }
    ((output or gate) / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, help="Сохранить повторный опыт отдельно от рабочих весов")
    p.add_argument(
        "categories", nargs="*", default=["child", "limb", "photo", "adult", "nih_child", "lateral"]
    )
    args = p.parse_args()
    main(args.root, args.categories, args.output)
