import base64
import io
from types import SimpleNamespace

import pytest
import torch
from fastapi import HTTPException
from PIL import Image

from pneumonia.api import ImageRequest, explain_prediction
from pneumonia.explain import overlay, spatial_evidence


def test_cam_reconstructs_gap_linear_logit():
    features = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4)
    head = torch.nn.Linear(3, 1)
    logit = head(features.mean(dim=(2, 3))).flatten()
    torch.testing.assert_close(
        spatial_evidence(features, head.weight).mean((1, 2)) + head.bias, logit
    )


def test_no_positive_evidence_leaves_grayscale_unchanged():
    image = Image.new("L", (19, 13), 90)
    result = Image.open(io.BytesIO(base64.b64decode(overlay(image, -torch.ones(7, 7)))))
    assert result.size == image.size
    assert result.getextrema() == ((90, 90), (90, 90), (90, 90))


def test_explanation_rejects_malformed_file_before_inference():
    payload = ImageRequest(image_base64="dGV4dA==", confirmed_pediatric_frontal=True)
    with pytest.raises(HTTPException) as exc:
        explain_prediction(payload, SimpleNamespace(app=SimpleNamespace(state=None)))
    assert exc.value.status_code == 422
