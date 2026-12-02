"""Скачать из uv.lock проверенные дистрибутивы для автономной Ubuntu 24.04 x86_64."""

import argparse
import concurrent.futures
import hashlib
import subprocess
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlsplit


def linux_score(item):
    name = unquote(urlsplit(item["url"]).path.rsplit("/", 1)[-1])
    python, abi, platform = name[:-4].rsplit("-", 3)[-3:]
    if "win" in platform or "macos" in platform:
        return 0
    if platform != "any" and not ("x86_64" in platform and "linux" in platform):
        return 0
    if python.startswith("cp") and python != "cp312" and (
        abi != "abi3" or not python[2:].isdigit() or int(python[2:]) > 312
    ):
        return 0
    return 2 if "manylinux" in platform else 1


def fetch(item, folder):
    url = item["url"]
    path = folder / unquote(urlsplit(url).path.rsplit("/", 1)[-1])
    partial = path.with_suffix(path.suffix + ".part")
    if not path.exists():
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "4",
                "--connect-timeout",
                "20",
                "--output",
                str(partial),
                url,
            ],
            check=True,
        )
        candidate = partial
    else:
        candidate = path
    with candidate.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if "sha256:" + digest != item["hash"]:
        raise ValueError(f"Контрольная сумма не совпала: {path.name}")
    if candidate == partial:
        partial.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    artifacts = []
    for package in tomllib.loads(Path("uv.lock").read_text(encoding="utf-8"))["package"]:
        wheels = sorted(package.get("wheels", []), key=linux_score, reverse=True)
        if wheels and linux_score(wheels[0]):
            artifacts.append(wheels[0])
        elif package.get("sdist") and not wheels:
            artifacts.append(package["sdist"])
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda item: fetch(item, args.folder), artifacts))
    print(f"Проверено дистрибутивов: {len(artifacts)}")
