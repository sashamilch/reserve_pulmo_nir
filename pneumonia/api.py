import base64
import binascii
import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from pneumonia.explain import explain
from pneumonia.input_gate import load_gate, passes_gate
from pneumonia.model import load_artifact, prepare_image

log = logging.getLogger("uvicorn.error")
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000


class ImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirmed_pediatric_frontal: bool = Field(
        default=False,
        strict=True,
        description="Из сведений об исследовании известно, что пациент младше 18 лет и проекция фронтальная.",
    )
    image_base64: str = Field(
        min_length=4,
        max_length=4 * ((MAX_BYTES + 2) // 3),
        description="Изображение JPEG или PNG в Base64, до 8 МиБ.",
    )


class Prediction(BaseModel):
    label: Literal["NORMAL", "PNEUMONIA"]
    score: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    architecture: str


class Health(BaseModel):
    status: Literal["ok"]
    architecture: str


class Explanation(Prediction):
    method: Literal["Grad-CAM"]
    overlay_png: str
    grid: list[int]


def decode_image(encoded):
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > MAX_BYTES:
            raise ValueError("Размер файла превышает 8 МиБ")
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise ValueError("Поддерживаются JPEG и PNG")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Размер изображения превышает 20 мегапикселей")
            return image.convert("RGB")
    except (
        ValueError,
        binascii.Error,
        OSError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
    ) as error:
        raise ValueError("Требуется читаемый JPEG или PNG до 8 МиБ и 20 мегапикселей") from error


@asynccontextmanager
async def lifespan(app):
    model_path = Path(os.getenv("MODEL_PATH", "models/model.pt"))
    try:
        torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "2")))
        app.state.model, app.state.transform, app.state.artifact = load_artifact(model_path)
        app.state.input_gate = load_gate(model_path)
        study_path = model_path.with_name("study_head.pt")
        app.state.study = None
        if study_path.exists():
            from pneumonia.deployment import StudyPredictor

            app.state.study = StudyPredictor(
                study_path,
                app.state.model.encoder,
                app.state.transform,
                app.state.input_gate["encoder_sha256"],
            )
    except Exception:
        log.exception("Ошибка загрузки модели")
        raise
    log.info("Модель загружена: %s", app.state.artifact["architecture"])
    yield


app = FastAPI(title="Классификация детских рентгенограмм", version="2.0", lifespan=lifespan)


@app.middleware("http")
async def log_request(request: Request, call_next):
    response = await call_next(request)
    log.info("%s %s -> %s", request.method, request.url.path, response.status_code)
    return response


@app.get("/health", response_model=Health)
def health(request: Request):
    state = request.app.state
    return Health(
        status="ok",
        architecture=state.study.name if state.study else state.artifact["architecture"],
    )


@app.post("/predict", response_model=Prediction)
def predict(payload: ImageRequest, request: Request):
    state = request.app.state
    image = accepted_image(payload, state)
    return classify(image, state)[0]


def accepted_image(payload, state):
    try:
        image = decode_image(payload.image_base64)
    except ValueError as error:
        log.warning("Отклонено некорректное изображение")
        raise HTTPException(422, str(error)) from error
    if not payload.confirmed_pediatric_frontal:
        raise HTTPException(
            422, "Подтвердите по сведениям об исследовании детский возраст и фронтальную проекцию."
        )
    with torch.inference_mode():
        gray = prepare_image(image.convert("L"), state.transform).unsqueeze(0)
        if not passes_gate(state.model.encoder(gray), state.input_gate):
            log.warning("Фильтр входа отклонил изображение")
            raise HTTPException(
                422,
                "Не удалось подтвердить тип снимка. Загрузите другую фронтальную рентгенограмму грудной клетки ребёнка.",
            )
    return image


def classify(image, state):
    if getattr(state, "study", None) is not None:
        predictor = state.study
        score = predictor.score(image)
        return Prediction(
            label="PNEUMONIA" if score >= predictor.threshold else "NORMAL",
            score=score,
            threshold=predictor.threshold,
            architecture=predictor.name,
        ), None
    return classify_cnn(image, state)


def classify_cnn(image, state):
    with torch.inference_mode():
        inputs = prepare_image(image, state.transform).unsqueeze(0)
        score = torch.sigmoid(state.model(inputs)).item()
    threshold = state.artifact["threshold"]
    label = "PNEUMONIA" if score >= threshold else "NORMAL"
    log.info("Предсказание выполнено: %s", label)
    return Prediction(
        label=label, score=score, threshold=threshold, architecture=state.artifact["architecture"]
    ), inputs


@app.post("/explain", response_model=Explanation)
def explain_prediction(payload: ImageRequest, request: Request):
    state = request.app.state
    image = accepted_image(payload, state)
    if getattr(state, "study", None) is not None:
        raise HTTPException(409, "Для TabM пространственная карта не выводится.")
    return cnn_map(image, state)


@app.post("/explain/cnn", response_model=Explanation)
def explain_cnn(payload: ImageRequest, request: Request):
    """Run the standalone CNN on a gated image, independently of the study classifier."""
    state = request.app.state
    return cnn_map(accepted_image(payload, state), state)


def cnn_map(image, state):
    if state.artifact["architecture"] != "tf_efficientnet_b2.in1k":
        raise HTTPException(409, "Карта доступна только для исследованной EfficientNetB2.")
    pred, inputs = classify_cnn(image, state)
    try:
        png, grid = explain(state.model, inputs, image, pred.label == "PNEUMONIA", pred.score)
    except RuntimeError as error:
        raise HTTPException(503, "Расчёт карты временно недоступен.") from error
    return Explanation(**pred.model_dump(), method="Grad-CAM", overlay_png=png, grid=grid)
