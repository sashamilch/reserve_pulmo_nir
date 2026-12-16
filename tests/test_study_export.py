from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from pneumonia.api import classify
from pneumonia.deployment import StudyPredictor
from pneumonia.heads import network, probability
from scripts.study_results import lock_choices


@pytest.mark.parametrize("kind", ["Linear", "MLP", "TabM"])
def test_exported_head(tmp_path, kind):
    net = network(kind, 6, 0.2).eval()
    mean = torch.linspace(0.1, 0.6, 6)
    scale = torch.arange(1, 7)
    bundle = {
        "encoder_sha256": "hash",
        "feature": "b2",
        "kind": kind,
        "drop": 0.2,
        "name": "study",
        "threshold": 0.61,
        "mean": mean,
        "scale": scale,
        "state": net.state_dict(),
    }
    f = tmp_path / "test.pt"
    torch.save(bundle, f)
    with pytest.raises(ValueError):
        StudyPredictor(f, None, None, "mismatch")
    pred = StudyPredictor(f, torch.nn.Identity(), lambda x: torch.ones(6), "hash")
    image = Image.new("L", (15, 21))
    actual, _ = classify(image, SimpleNamespace(study=pred))
    expected = probability(net((1 - mean[None]) / scale)).item()
    assert actual.score == pytest.approx(expected)
    assert (actual.label == "PNEUMONIA") == (expected >= 0.61)


def test_mean_selection_does_not_pick_a_lucky_seed():
    records = {}
    for family, values in [("pca-MLP", (0.8, 0.99, 0.7)), ("pca-TabM", (0.88, 0.9, 0.91))]:
        for seed, score in zip([17, 42, 71], values):
            records[family + "-" + str(seed)] = {
                "family": family,
                "val": {"f2": score, "specificity": 1},
                "seconds": 2,
                "inner_auc": 0.8,
                "params_n": 100,
                "test": {"f2": 1 - score},
            }
    assert lock_choices(records)["winner"] == "pca-TabM-42"
