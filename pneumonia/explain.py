"""Class activation map for a GAP + linear classifier in evaluation mode."""

import base64
import io

import torch
from PIL import Image


def spatial_evidence(features, weight):
    return (features * weight.reshape(1, -1, 1, 1)).sum(dim=1)


def overlay(image, evidence):
    positive = evidence.detach().cpu().clamp(min=0)
    maximum = positive.max().item()
    if maximum > 0:
        positive = positive / maximum
    small = Image.fromarray((positive.numpy() * 255).round().astype("uint8"))
    background = image.convert("L").convert("RGB")
    background.thumbnail((640, 640))
    alpha = small.resize(background.size, Image.Resampling.BILINEAR).point(
        lambda p: round(p * 0.65)
    )
    tint = Image.new("RGB", background.size, (255, 104, 35))
    out = io.BytesIO()
    Image.composite(tint, background, alpha).save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def explain(model, batch, image, positive):
    with torch.inference_mode():
        features = model.encoder.forward_features(batch)
        evidence = spatial_evidence(features, model.head[-1].weight)[0]
        if not positive:
            evidence = -evidence
        return overlay(image, evidence), list(features.shape[-2:])
