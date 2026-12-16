"""Assemble a weights-only release bundle after the validation choice has been frozen."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from pneumonia.model import RadiographModel


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(root, d, bundle, v2):
    bundle.mkdir(exist_ok=True, parents=True)
    name = json.loads((d / "selection.json").read_text())["winner"]
    record = json.loads((d / (name + "-record.json")).read_text())
    p = record["params"]
    feature = p["feature"]
    files = ["model.pt", "input_gate.pt"]
    for f in files:
        if (root / "models" / f).resolve() != (bundle / f).resolve():
            shutil.copyfile(root / "models" / f, bundle / f)
    old = digest(bundle / "model.pt")
    if (
        old
        != torch.load(bundle / "input_gate.pt", map_location="cpu", weights_only=True)[
            "encoder_sha256"
        ]
    ):
        raise ValueError("The gate is bound to the original encoder")
    data = {
        "name": name,
        "encoder_sha256": old,
        "feature": feature,
        "kind": p["kind"],
        "drop": p["drop"],
        "threshold": record["threshold"],
        "state": torch.load(d / (p["key"] + ".pt"), map_location="cpu", weights_only=True),
    }
    if feature == "pca":
        a = np.load(d / "projection.npz")
        data.update({k: torch.from_numpy(a[k]) for k in ("mean", "scale", "basis")})
    elif p["kind"] == "Linear":
        dim = data["state"]["1.weight"].shape[1]
        data.update(mean=torch.zeros(dim), scale=torch.ones(dim))
        if feature == "v2":
            data["encoder"] = RadiographModel(
                "tf_efficientnetv2_b2.in1k", 0.0, v2
            ).encoder.state_dict()
    else:
        a = np.load(d / (feature + "_scale.npz"))
        data.update(mean=torch.from_numpy(a["mean"]), scale=torch.from_numpy(a["std"]))
    files.append("study_head.pt")
    torch.save(data, bundle / files[-1])
    (bundle / "SHA256SUMS").write_text(
        "".join(f"{digest(bundle / f)}  {f}\n" for f in files), encoding="ascii", newline="\n"
    )
    print(name, data["threshold"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["root", "dest", "bundle", "v2"]:
        parser.add_argument(key, type=Path)
    p = parser.parse_args()
    export(p.root, p.dest, p.bundle, p.v2)
