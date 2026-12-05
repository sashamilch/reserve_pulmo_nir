import hashlib

import torch


def load_gate(model_path):
    gate = torch.load(model_path.with_name("input_gate.pt"), map_location="cpu", weights_only=True)
    with model_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != gate["encoder_sha256"]:
            raise ValueError("Фильтр обучен с другим энкодером")
    return gate


def passes_gate(features, gate):
    score = torch.sigmoid(features @ gate["weight"] + gate["bias"]).item()
    return score >= gate["threshold"]
