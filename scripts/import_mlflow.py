# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlflow==3.18.0"]
# ///
"""Import the three completed runs from the published result files into MLflow Tracking."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import mlflow

RUNS = {"efficientnet": "EfficientNetB2", "mobilenet": "MobileNetV3-Small", "deit": "DeiT-Tiny"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    args = parser.parse_args()
    # Keep console output readable on Windows terminals using a legacy encoding.
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    mlflow.set_tracking_uri(args.tracking_uri)
    experiment = mlflow.set_experiment("Pediatric pneumonia - completed runs")
    client = mlflow.MlflowClient()

    for key, name in RUNS.items():
        path = args.results / f"{key}.json"
        raw = path.read_bytes()
        data = json.loads(raw)
        digest = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
        existing = client.search_runs(
            [experiment.experiment_id],
            f"tags.result_sha256 = '{digest}' AND attributes.status = 'FINISHED'",
            max_results=1,
        )
        if existing:
            print(f"{name}: already imported {existing[0].info.run_id}")
            continue
        tags = {
            "result_sha256": digest,
            "source": "completed training",
            "revision": data["revision"],
        }
        with mlflow.start_run(run_name=name, tags=tags) as run:
            mlflow.log_params(data["config"])
            mlflow.log_param("split_sha256", data["split_sha256"])
            for row in data["history"]:
                mlflow.log_metrics(
                    {"val_roc_auc": row["roc_auc"], "train_loss": row["train_loss"]},
                    step=row["epoch"],
                )
            mlflow.log_metrics(
                {
                    "best_val_roc_auc": data["validation"]["roc_auc"],
                    "best_epoch": data["best_epoch"],
                }
            )
            mlflow.log_artifact(str(path))
            print(f"{name}: {run.info.run_id}")


if __name__ == "__main__":
    main()
