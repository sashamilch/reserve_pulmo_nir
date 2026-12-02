import base64
import io

import pytest
from PIL import Image
from pydantic import ValidationError

from pneumonia.api import ImageRequest, Prediction, decode_image
from scripts.audit_dataset import filename_group


@pytest.mark.parametrize(
    ("stem", "group"),
    [
        ("person123_virus_87", "PERSON123"),
        ("NORMAL2-IM-0520-0001", "NORMAL2-IM-0520"),
        ("IM-0001-0001", "IM-0001"),
    ],
)
def test_filename_group(stem, group):
    assert filename_group(stem) == group


def test_decode_grayscale():
    buffer = io.BytesIO()
    Image.new("L", (23, 31), 145).save(buffer, "PNG")
    image = decode_image(base64.b64encode(buffer.getvalue()).decode())
    assert image.mode == "RGB"
    assert image.size == (23, 31)


@pytest.mark.parametrize("value", ["not-base64", "dGV4dA=="])
def test_reject_invalid_image(value):
    with pytest.raises(ValueError):
        decode_image(value)


def test_schema_limits():
    with pytest.raises(ValidationError):
        ImageRequest(image_base64="x")
    with pytest.raises(ValidationError):
        Prediction(label="NORMAL", score=1.1, threshold=0.5, architecture="test")
