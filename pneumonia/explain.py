"""Grad-CAM for the standalone EfficientNet-B2 with its original linear head."""

import base64
import io

import torch
from PIL import Image


def spatial_evidence(features, weight):
    return (features * weight.reshape(1, -1, 1, 1)).sum(dim=1)


def grad_evidence(features, logit, positive):
    # The binary CNN uses a single logit. Reverse it for the NORMAL class.
    target = logit.reshape(()) if positive else -logit.reshape(())
    (gradient,) = torch.autograd.grad(target, features)
    weights = gradient.mean(dim=(-2, -1), keepdim=True)
    return (weights * features.detach()).sum(dim=1)[0]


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


def explain(model, batch, image, positive, score):
    with torch.no_grad():
        activations = model.encoder.forward_features(batch)
    with torch.enable_grad():
        features = activations.detach().requires_grad_(True)
        logit = model.head(model.encoder.forward_head(features))
        if not abs(logit.detach().sigmoid().item() - score) <= 1e-6:
            raise RuntimeError("CNN score differs from explanation")
        evidence = grad_evidence(features, logit, positive)
    if not torch.isfinite(evidence).all():
        raise RuntimeError("Non-finite Grad-CAM")
    return overlay(image, evidence), list(features.shape[-2:])
