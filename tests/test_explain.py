import base64
import io
from types import SimpleNamespace

import pytest
import torch
from fastapi import HTTPException
from PIL import Image

from pneumonia.api import ImageRequest, explain_prediction
from pneumonia.explain import grad_evidence, overlay, spatial_evidence


@pytest.mark.parametrize("positive", [True, False])
def test_grad_cam_matches_linear_cam_up_to_scale(positive):
    features = torch.tensor([[[[1.0, -1.0], [2.0, -2.0]]]], requires_grad=True)
    logits = features.mean((2, 3)) * 4
    actual = grad_evidence(features, logits, positive)
    expected = features.detach()[0, 0] * (1 if positive else -1)
    torch.testing.assert_close(actual, expected)
    assert features.grad is None


def test_grad_cam_matches_linear_classifier_for_multiple_channels():
    features = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4).requires_grad_()
    weights = torch.tensor([1.0, -2.0, 0.3])
    logit = (features.mean((2, 3)) * weights).sum()
    actual = grad_evidence(features, logit, True)
    torch.testing.assert_close(actual * 8, spatial_evidence(features.detach(), weights)[0])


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
