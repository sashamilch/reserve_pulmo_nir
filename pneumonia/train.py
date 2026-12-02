"""Обучение классификатора на признаках замороженной сети."""

import argparse
import csv
import hashlib
import io
import json
import logging
import random
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from pneumonia.model import RadiographModel, image_transform, prepare_image

log = logging.getLogger(__name__)


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_split(root, split):
    with (root / "data/splits.csv").open(encoding="utf-8") as file:
        return [r for r in csv.DictReader(file) if r["split"] == split]


@torch.inference_mode()
def extract(model, transform, archive, rows, batch_size):
    """Вычислить признаки каждого снимка один раз при фиксированном энкодере."""
    features = []
    model.encoder.eval()
    with zipfile.ZipFile(archive) as source:
        for offset in range(0, len(rows), batch_size):
            batch = []
            for row in rows[offset : offset + batch_size]:
                with Image.open(io.BytesIO(source.read(row["path"]))) as image:
                    batch.append(prepare_image(image, transform))
            images = torch.stack(batch).contiguous(memory_format=torch.channels_last)
            features.append(model.encoder(images).cpu())
            if offset % (batch_size * 40) == 0:
                log.info("Признаки: %d / %d", min(offset + len(batch), len(rows)), len(rows))
    return torch.cat(features), torch.tensor([r["label"] == "PNEUMONIA" for r in rows]).float()


def metrics(y, score, threshold):
    pred = np.asarray(score) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def validation_threshold(y, scores):
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    valid = np.isfinite(thresholds)
    return float(thresholds[valid][np.argmax((tpr - fpr)[valid])])


def train(root, config_path, output):
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cfg["threads"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        raise FileExistsError(f"Завершённый эксперимент уже существует: {output}")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output / "train.log", encoding="utf-8"),
        ],
    )
    start = time.monotonic()
    weights = root / "pretrained" / (cfg["architecture"] + ".safetensors")
    model = RadiographModel(cfg["architecture"], cfg["dropout"], weights).to(
        memory_format=torch.channels_last
    )
    transform = image_transform(model, cfg["size"])
    archive = root / "sources/pediatric-pneumonia-chest-xray.zip"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    provenance = {
        "config": cfg,
        "revision": revision,
        "split_sha256": checksum(root / "data/splits.csv"),
        "archive_sha256": json.loads((root / "audit/source_audit.json").read_text())[
            "archive_sha256"
        ],
        "pretrained_sha256": checksum(weights),
        "torch_version": str(torch.__version__),
    }
    (output / "parameters.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    tr_x, tr_y = extract(model, transform, archive, read_split(root, "train"), cfg["batch_size"])
    va_x, va_y = extract(model, transform, archive, read_split(root, "val"), cfg["batch_size"])
    counts = torch.bincount(tr_y.long())
    if counts.max() > 2 * counts.min():
        log.warning(
            "Дисбаланс классов: %s. Используются веса по обучающей выборке.", counts.tolist()
        )
    class_weights = len(tr_y) / (2 * counts.float())
    optimizer = torch.optim.Adam(model.head.parameters(), lr=cfg["learning_rate"])
    best_auc = -1
    history = []
    with SummaryWriter(str(output / "tensorboard")) as writer:
        writer.add_text("configuration", json.dumps(provenance))
        for epoch in range(1, cfg["epochs"] + 1):
            model.head.train()
            total = 0
            for ids in torch.randperm(len(tr_y)).split(cfg["batch_size"]):
                optimizer.zero_grad()
                loss = F.binary_cross_entropy_with_logits(
                    model.head(tr_x[ids]).flatten(),
                    tr_y[ids],
                    weight=class_weights[tr_y[ids].long()],
                )
                loss.backward()
                optimizer.step()
                total += loss.item() * len(ids)
            model.head.eval()
            with torch.no_grad():
                scores = torch.sigmoid(model.head(va_x).flatten()).numpy()
            values = metrics(va_y.numpy(), scores, 0.5)
            values["train_loss"] = total / len(tr_y)
            history.append(dict(epoch=epoch, **values))
            for name, value in values.items():
                writer.add_scalar(name, value, epoch)
            log.info(
                "epoch=%d train_loss=%.4f val_auc=%.4f",
                epoch,
                values["train_loss"],
                values["roc_auc"],
            )
            if values["roc_auc"] > best_auc:
                best_auc = values["roc_auc"]
                best_epoch = epoch
                threshold = validation_threshold(va_y.numpy(), scores)
                best_metrics = metrics(va_y.numpy(), scores, threshold)
                torch.save(
                    {
                        "architecture": cfg["architecture"],
                        "dropout": cfg["dropout"],
                        "size": cfg["size"],
                        "threshold": threshold,
                        "state_dict": model.state_dict(),
                        "revision": revision,
                    },
                    output / "model.pt",
                )
    result = dict(
        **provenance,
        best_epoch=best_epoch,
        threshold=threshold,
        validation=best_metrics,
        history=history,
        duration_seconds=time.monotonic() - start,
    )
    (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        train(args.root, args.config, args.output)
    except Exception:
        log.exception("Обучение прервано")
        raise
