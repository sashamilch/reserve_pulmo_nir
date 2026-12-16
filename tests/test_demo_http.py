"""Run against the complete deployed app with PULMO_TEST_ROOT set."""

import base64
import io
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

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

    for name in ("case_02.jpeg", "case_07.jpeg"):
        payload = body(root / "data/manual" / name)
        prediction = c.post("/predict", json=payload).json()
        legacy = prediction["architecture"] == "tf_efficientnet_b2.in1k"
        assert c.post("/explain", json=payload).status_code == (200 if legacy else 409)
        response = c.post("/explain/cnn", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["architecture"] == "tf_efficientnet_b2.in1k" and data["method"] == "Grad-CAM"
        assert (data["score"] >= data["threshold"]) == (data["label"] == "PNEUMONIA")
        if legacy:
            assert all(data[k] == value for k, value in prediction.items())
        else:
            assert prediction["architecture"] != data["architecture"]
        image = Image.open(io.BytesIO(base64.b64decode(data["overlay_png"])))
        assert image.format == "PNG" and max(image.size) <= 640
        assert min(data["grid"]) > 1
        if name == "case_02.jpeg":
            assert image.getchannel("R").tobytes() != image.getchannel("B").tobytes()
        assert c.post("/predict", json=payload).json() == prediction
        assert (
            c.post(
                "/explain/cnn", json={**payload, "confirmed_pediatric_frontal": False}
            ).status_code
            == 422
        )
    for route in ["/predict", "/explain", "/explain/cnn"]:
        assert c.post(route, json=body(root / "gate/photos/2.png")).status_code == 422
