"""Run against the complete deployed app with PULMO_TEST_ROOT set."""

import base64
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pneumonia.api import app


@pytest.fixture(scope="module")
def demo():
    if not os.getenv("PULMO_TEST_ROOT"):
        pytest.skip("needs local model bundle and sample images")
    root = Path(os.environ["PULMO_TEST_ROOT"])
    with TestClient(app) as client:
        yield client, root


def test_unconfirmed_or_invalid(demo):
    c, root = demo
    data = base64.b64encode((root / "data/manual/case_01.jpeg").read_bytes()).decode()
    for payload in (
        {"image_base64": data},
        {"image_base64": "!!!!", "confirmed_pediatric_frontal": True},
        {"image_base64": data, "confirmed_pediatric_frontal": "yes"},
    ):
        assert c.post("/predict", json=payload).status_code == 422


def test_real_inference(demo):
    c, root = demo
    assert c.get("/health").json()["status"] == "ok"
    paths = sorted((root / "data/manual").glob("*.jpeg"))
    assert len(paths) == 20
    for path in paths:
        data = base64.b64encode(path.read_bytes()).decode()
        r = c.post("/predict", json={"image_base64": data, "confirmed_pediatric_frontal": True})
        assert r.status_code == 200
        d = r.json()
        assert 0 <= d["score"] <= 1 and (d["score"] >= d["threshold"]) == (
            d["label"] == "PNEUMONIA"
        )


def test_study_explanation_and_negative(demo):
    c, root = demo

    def body(path):
        return {
            "image_base64": base64.b64encode(path.read_bytes()).decode(),
            "confirmed_pediatric_frontal": True,
        }

    if c.get("/health").json()["architecture"] != "tf_efficientnet_b2.in1k":
        assert c.post("/explain", json=body(root / "data/manual/case_01.jpeg")).status_code == 409
    for route in ["/predict", "/explain"]:
        assert c.post(route, json=body(root / "gate/photos/2.png")).status_code == 422
