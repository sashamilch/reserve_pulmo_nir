"""Inference for an independently selected classifier. Keep the v1.1 detector intact."""

import math
from pathlib import Path

import torch
from PIL import Image, ImageOps

from pneumonia.heads import network, probability
from pneumonia.model import RadiographModel, image_transform, prepare_image


class StudyPredictor:
    def __init__(self, path: Path, encoder, transform, gate_hash):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["encoder_sha256"] != gate_hash:
            raise ValueError("Detector weights do not match the study artifact")
        self.name = saved["name"]
        self.feature = saved["feature"]
        self.threshold = saved["threshold"]
        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid operating point")
        self.encoder = encoder
        self.transform = transform
        if self.feature == "v2":
            alt = RadiographModel("tf_efficientnetv2_b2.in1k", 0.0)
            alt.encoder.load_state_dict(saved["encoder"])
            self.encoder = alt.encoder.eval()
            self.transform = image_transform(alt, 224)
        if self.feature == "pca":
            self.basis = saved["basis"]
        self.mean = saved["mean"]
        self.scale = saved["scale"]
        self.net = network(saved["kind"], len(self.scale), saved["drop"])
        self.net.load_state_dict(saved["state"])
        self.net.eval()

    @torch.inference_mode()
    def score(self, image):
        if self.feature == "pca":
            im = ImageOps.pad(image.convert("L"), (128, 128), Image.Resampling.BILINEAR)
            x = torch.tensor(list(im.getdata()), dtype=torch.float32).reshape(1, -1)
            x = (x - self.mean) @ self.basis.T
        else:
            if self.feature == "pad":
                image = ImageOps.pad(image.convert("RGB"), (224, 224), Image.Resampling.BILINEAR)
            x = self.encoder(prepare_image(image, self.transform)[None]) - self.mean
        score = probability(self.net(x / self.scale)).item()
        if not math.isfinite(score):
            raise ValueError("Non-finite model output")
        return score
