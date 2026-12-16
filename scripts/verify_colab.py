"""Validate and import the two T4 jobs. Run with the original audit manifest."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from scripts.optimizer_pilot import Tracking, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("downloads", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--experiment", default="2")
    args = parser.parse_args()
    d = args.dest / "colab"
    d.mkdir(parents=True, exist_ok=True)
    for filename, members in [
        (
            "pulmo_t4.zip",
            ["files.json", "score.npy", "googlenet.pt", "googlenet.json", "repeat.py"],
        ),
        ("pulmo_resnet.zip", ["pred.npy", "resnet.pt", "history.json", "test.json", "resnet.py"]),
    ]:
        with ZipFile(args.downloads / filename) as z:
            assert z.testzip() is None
            for name in members:
                (d / name).write_bytes(z.read(name))

    def read(name):
        return json.loads((d / name).read_text())

    with (args.root / "audit/source_manifest.csv").open(encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: (r["source_split"] == "test", r["path"]))
    assert len(rows) == 5856 and [r["sha256"] for r in rows] == read("files.json")
    y = np.array([r["label"] == "PNEUMONIA" for r in rows if r["source_split"] == "test"])
    assert len(y) == 624
    output = {}
    tracker = Tracking("http://127.0.0.1:5000", args.experiment)
    for name, file, hist, info in [
        ("GoogLeNet", "score.npy", read("googlenet.json")["epochs"], read("googlenet.json")),
        ("ResNet50", "pred.npy", read("history.json"), read("test.json")),
    ]:
        p = np.load(d / file)
        assert len(p) == len(y) and np.isfinite(p).all()
        assert np.isclose(roc_auc_score(y, p), info["auc"]) and np.isclose(
            f1_score(y, p >= 0.5), info["f1"]
        )
        assert confusion_matrix(y, p >= 0.5).tolist() == info["cm"]
        assert [(a.get("fold", 1), a["epoch"]) for a in hist] == [
            (f, e)
            for f in range(1, 6 if name == "ResNet50" else 2)
            for e in range(1, 31 if name == "ResNet50" else 11)
        ]
        output[name] = dict(
            **evaluate(y, p, 0.5),
            f1=info["f1"],
            accuracy=float(np.mean((p >= 0.5) == y)),
            train_s=sum(a["seconds"] for a in hist),
            epochs=len(hist),
            weights=hashlib.sha256(
                (d / ("googlenet.pt" if name == "GoogLeNet" else "resnet.pt")).read_bytes()
            ).hexdigest(),
        )
        if name == "ResNet50":
            output[name]["selected"] = max(hist, key=lambda a: a["auc"])
        else:
            output[name]["setup_s"] = info["setup"]
        print(name, output[name], flush=True)
        for fold in sorted({a.get("fold", 1) for a in hist}):
            with tracker.run(
                "Colab T4 · " + name + f" · {fold}",
                {"source": "Kaggle Larxel", "fold": fold, "imported": True, "device": "Tesla T4"},
            ):
                for a in hist:
                    if a.get("fold", 1) == fold:
                        tracker.log(
                            a["epoch"], **{k: v for k, v in a.items() if k not in ("fold", "epoch")}
                        )
    (d / "summary.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
