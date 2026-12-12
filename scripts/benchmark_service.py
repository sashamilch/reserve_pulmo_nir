"""Small local load test. One warm-up, then real inference from the manual JPEG set."""

import argparse
import base64
import csv
import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def send(url, payload):
    start = time.perf_counter()
    code = 0
    valid = False
    try:
        req = Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=90) as response:
            code = response.status
            body = json.load(response)
            valid = body["label"] in ("NORMAL", "PNEUMONIA") and 0 <= body["score"] <= 1
    except HTTPError as exc:
        code = exc.code
    except (URLError, TimeoutError, ValueError, KeyError):
        pass
    return code, valid, (time.perf_counter() - start) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manual", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = []
    for image in sorted(args.manual.glob("*.jpeg")):
        inputs.append(
            (
                image.name,
                json.dumps(
                    {
                        "image_base64": base64.b64encode(image.read_bytes()).decode(),
                        "confirmed_pediatric_frontal": True,
                    }
                ).encode(),
            )
        )
    if not inputs or not send(args.url, inputs[0][1])[1]:
        raise RuntimeError("The warm-up did not return a valid prediction")
    summary, requests = [], []
    for clients in (1, 2, 4):
        start = time.perf_counter()
        with ThreadPoolExecutor(clients) as pool:
            outputs = list(pool.map(lambda value: send(args.url, value[1]), inputs))
        duration = time.perf_counter() - start
        times = sorted(x[2] for x in outputs)
        summary.append(
            {
                "clients": clients,
                "n": len(inputs),
                "successful": sum(x[1] for x in outputs),
                "median_ms": statistics.median(times),
                "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
                "throughput_per_s": len(inputs) / duration,
            }
        )
        for (name, _), (code, valid, latency) in zip(inputs, outputs, strict=True):
            requests.append((clients, name, code, valid, latency))
    (args.output / "load.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output / "load.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["clients", "file", "status", "valid", "latency_ms"])
        writer.writerows(requests)
    print(json.dumps(summary))
    if any(r["successful"] != r["n"] for r in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
