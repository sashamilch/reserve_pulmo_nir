"""Recreate the Colab feature arrays locally, without transferring photographs."""

import argparse
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from pneumonia.model import RadiographModel, image_transform
from scripts.optimizer_pilot import Tracking
from scripts.study_data import manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("v2", type=Path)
    parser.add_argument("--experiment", default="2")
    args = parser.parse_args()
    torch.set_num_threads(3)
    dest = args.dest / "gpu"
    dest.mkdir(exist_ok=True, parents=True)
    tracker = Tracking("http://127.0.0.1:5000", args.experiment)
    rows, sha = manifest(args.root)
    keys = [r["sha256"] for r in rows]
    if (dest / "files.json").exists() and json.loads((dest / "files.json").read_text()) != keys:
        raise ValueError("Use a new folder for the local cache")
    (dest / "files.json").write_text(json.dumps(keys))
    for name in ["b2", "v2", "pad"]:
        if (dest / (name + ".npy")).exists():
            continue
        arch = "tf_efficientnetv2_b2.in1k" if name == "v2" else "tf_efficientnet_b2.in1k"
        weights = args.v2 if name == "v2" else args.root / "pretrained" / (arch + ".safetensors")
        fp = hashlib.sha256(weights.read_bytes()).hexdigest()
        model = RadiographModel(arch, 0.0, weights).eval()
        tf = image_transform(model, 224)
        features = []
        with (
            torch.inference_mode(),
            zipfile.ZipFile(args.root / "sources/pediatric-pneumonia-chest-xray.zip") as archive,
            tracker.run("CPU · " + name, {"arch": arch, "weights": fp, "manifest": sha}),
        ):
            t = time.perf_counter()
            for i in range(0, len(rows), 16):
                batch = []
                for r in rows[i : i + 16]:
                    raw = archive.read(r["path"])
                    assert hashlib.sha256(raw).hexdigest() == r["sha256"]
                    with Image.open(io.BytesIO(raw)) as im:
                        image = im.convert("RGB")
                        if name == "pad":
                            image = ImageOps.pad(image, (224, 224), Image.Resampling.BILINEAR)
                        batch.append(tf(image))
                features.append(model.encoder(torch.stack(batch)))
                if i % 320 == 0:
                    tracker.log(i, images=i + len(batch), elapsed=time.perf_counter() - t)
                    print(name, i + len(batch), time.perf_counter() - t, flush=True)
            z = torch.cat(features).numpy()
            np.save(dest / (name + ".npy"), z)
            (dest / (name + ".json")).write_text(
                json.dumps({"seconds": time.perf_counter() - t, "shape": z.shape, "sha256": fp})
            )


if __name__ == "__main__":
    main()
