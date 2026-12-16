"""Скачать публичные файлы исследования с проверкой SHA-256."""

import argparse
import hashlib
import subprocess
from pathlib import Path

ARCHIVE = "70bfe0fda05ed1ba2a9d1ab3599ef3a8f06eb4818449f8b1738fbb25e7a760c6"
WEIGHTS = {
    "tf_efficientnetv2_b2.in1k": "fb7414f94d45bea889443285959a90113e17a4e2d0308ff130f0aa1e1779c2ee",
    "tf_efficientnet_b2.in1k": "7baae812d58f483b6c3ada0e445b93c40740776a5d007bf0fdbf8a4adfa5f348",
    "mobilenetv3_small_100.lamb_in1k": "46d2c063b18125884c48937afa4c49e18128869e52e8db96df48bf0a4d7ff697",
    "deit_tiny_patch16_224.fb_in1k": "21d4764d94f6c3ffdb6da3581115a0a1ee2d505537d96883b540e54766407c9e",
}


def fetch(url, target, digest):
    target.parent.mkdir(parents=True, exist_ok=True)
    candidate = target
    if not target.exists():
        candidate = target.with_suffix(target.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "4",
                "--continue-at",
                "-",
                "--output",
                str(candidate),
                url,
            ],
            check=True,
        )
    with candidate.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Контрольная сумма файла {candidate} отличается от ожидаемой: {actual}")
    if candidate != target:
        candidate.replace(target)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    fetch(
        "https://www.kaggle.com/api/v1/datasets/download/andrewmvd/pediatric-pneumonia-chest-xray",
        args.root / "sources/pediatric-pneumonia-chest-xray.zip",
        ARCHIVE,
    )
    for architecture, expected in WEIGHTS.items():
        fetch(
            f"https://huggingface.co/timm/{architecture}/resolve/main/model.safetensors",
            args.root / "pretrained" / (architecture + ".safetensors"),
            expected,
        )
