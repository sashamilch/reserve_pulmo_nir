import base64
import os

import requests
import streamlit as st

st.set_page_config(page_title="Проверка рентгенограммы", layout="centered")
st.title("Проверка рентгенограммы")
st.caption("Учебная модель для детских рентгенограмм грудной клетки.")
upload = st.file_uploader("Загрузите снимок", type=["jpeg", "jpg", "png"])
if upload:
    st.image(upload, width=320)
confirmed = st.checkbox(
    "По данным исследования пациент младше 18 лет, проекция фронтальная.",
    key=f"confirmed-{upload.file_id}" if upload else "confirmed-empty",
    disabled=upload is None,
)
if st.button("Проверить снимок", disabled=upload is None):
    if upload.size > 8 * 1024 * 1024:
        st.error("Выберите файл размером до 8 МиБ.")
        st.stop()
    try:
        with st.spinner("Обработка снимка"):
            result = requests.post(
                os.getenv("API_URL", "http://localhost:8000") + "/predict",
                json={
                    "image_base64": base64.b64encode(upload.getvalue()).decode("ascii"),
                    "confirmed_pediatric_frontal": confirmed,
                },
                timeout=60,
            )
            result.raise_for_status()
            prediction = result.json()
    except requests.HTTPError as error:
        if error.response.status_code == 422:
            detail = error.response.json().get("detail")
            st.warning(
                detail if isinstance(detail, str) else "Проверьте размер и формат изображения."
            )
        else:
            st.error("Ошибка API. Проверьте доступность сервиса.")
    except requests.RequestException:
        st.error("Не удалось обработать файл. Проверьте формат снимка и доступность сервиса.")
    else:
        st.subheader(
            {"NORMAL": "Класс NORMAL", "PNEUMONIA": "Класс PNEUMONIA"}[prediction["label"]]
        )
        st.write(
            f"Оценка класса PNEUMONIA: {prediction['score']:.3f}. Порог: {prediction['threshold']:.3f}."
        )
        st.caption("Результат учебной классификации. Клиническую интерпретацию выполняет врач.")
