import base64
import io
from types import SimpleNamespace

import pytest
import torch
from fastapi import HTTPException
from PIL import Image

from pneumonia.api import ImageRequest, predict
from pneumonia.input_gate import passes_gate


def test_threshold_includes_equality():
    gate = {"weight": torch.tensor([1.0]), "bias": 0.0, "threshold": 0.5}
    assert passes_gate(torch.tensor([[0.0]]), gate)
    assert not passes_gate(torch.tensor([[-0.1]]), gate)


@pytest.mark.parametrize("confirmed", [False, True])
def test_stop_before_pneumonia_head(confirmed):
    buffer = io.BytesIO()
    Image.new("L", (32, 32)).save(buffer, "PNG")
    payload = ImageRequest(
        image_base64=base64.b64encode(buffer.getvalue()).decode(),
        confirmed_pediatric_frontal=confirmed,
    )
    # Объект не имеет вызываемой головы пневмонии. Любая попытка её вызвать нарушит тест.
    state = SimpleNamespace(
        transform=lambda image: torch.zeros(3, 32, 32),
        model=SimpleNamespace(encoder=lambda batch: torch.zeros(1, 1)),
        input_gate={"weight": torch.zeros(1), "bias": -1, "threshold": 0.5},
    )
    with pytest.raises(HTTPException) as error:
        predict(payload, SimpleNamespace(app=SimpleNamespace(state=state)))
    assert error.value.status_code == 422
    expected = "Не удалось подтвердить" if confirmed else "Подтвердите"
    assert expected in error.value.detail
