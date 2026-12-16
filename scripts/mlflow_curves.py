"""Verify MLflow epoch histories and reconstruct the two validation panels."""

import argparse
import json
from pathlib import Path

import requests

from scripts import study_figures as figures


def export(url, experiment, archive, dest):
    api = url.rstrip("/") + "/api/2.0/mlflow/"
    client = requests.Session()
    client.trust_env = False
    dest.mkdir(parents=True, exist_ok=True)
    for feature in ("pca", "b2"):
        for model in ("MLP", "TabM"):
            for seed in (17, 42, 71):
                name = f"{feature}-{model}-Adam-0.001-0.2-{seed}-refit"
                path = archive / (name + ".json")
                saved = json.loads(path.read_text(encoding="utf-8"))
                response = client.post(
                    api + "runs/search",
                    json={
                        "experiment_ids": [str(experiment)],
                        "filter": f"attributes.run_name = '{name}' AND attributes.status = 'FINISHED'",
                    },
                    timeout=20,
                )
                response.raise_for_status()
                runs = response.json().get("runs", [])
                if len(runs) != 1:
                    raise ValueError(f"{name}: expected one completed run, got {len(runs)}")
                run = runs[0]
                run_id = run["info"]["run_id"]
                params = {p["key"]: p["value"] for p in run["data"]["params"]}
                if params["manifest"] != saved["params"]["manifest"]:
                    raise ValueError(f"{name}: different split")
                history = [{} for _ in range(15)]
                for key in ("check_loss", "check_auc", "train_loss", "train_seconds"):
                    response = client.get(
                        api + "metrics/get-history",
                        params={"run_id": run_id, "metric_key": key},
                        timeout=20,
                    )
                    response.raise_for_status()
                    values = sorted(response.json()["metrics"], key=lambda x: int(x.get("step", 0)))
                    if [int(v.get("step", 0)) for v in values] != list(range(1, 16)):
                        raise ValueError(f"{name}: invalid steps for {key}")
                    for row, metric in zip(history, values, strict=True):
                        row[key] = metric["value"]
                if history != saved["history"]:
                    raise ValueError(f"{name}: history differs from archive")
                result = {"run_id": run_id, "manifest": params["manifest"], "history": history}
                (dest / path.name).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                print(name, "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("figdir", type=Path)
    parser.add_argument(
        "--archive", type=Path, help="Cross-check a live MLflow server against these logs"
    )
    parser.add_argument("--url", default="http://127.0.0.1:5000")
    parser.add_argument("--experiment", default="0")
    args = parser.parse_args()
    if args.archive:
        export(args.url, args.experiment, args.archive, args.dest)
    figures.dest, figures.figdir = args.dest, args.figdir
    figures.figdir.mkdir(parents=True, exist_ok=True)
    for source in ("pca", "b2"):
        figures.training(source, source + "_curves")
