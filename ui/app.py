import base64
import io
import os
import sqlite3
from pathlib import Path

import requests
import streamlit as st
from archive_store import AGREE, DISAGREE, ROUTE, archive_review, demo_patient, download_packet
from PIL import Image, UnidentifiedImageError

ASSETS = Path(__file__).parent
ROOT = Path(os.getenv("ARCHIVE_DIR", "archive"))
API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Pulmo Consilium | Рабочее место врача", layout="wide")


@st.cache_data
def background():
    return base64.b64encode((ASSETS / "lungs.png").read_bytes()).decode()


st.markdown(
    """
<style>
.stApp{background:#f5f8f8;color:#152f33}
.block-container{max-width:1160px;padding-top:2.3rem}
[data-testid="stHeader"]{background:transparent}
h1,h2,h3{letter-spacing:-.025em}
.pc-hero{position:relative;overflow:hidden;padding:32px 38px;border:1px solid #c5dcd9;
border-radius:18px;background:#e8f4f3;min-height:180px;margin-bottom:1.1rem;isolation:isolate}
.pc-hero:before{content:"";position:absolute;inset:0;z-index:-1;
background-image:linear-gradient(90deg,#e8f4f3 44%,transparent 78%),url(data:image/png;base64,IMAGE);
background-repeat:no-repeat;background-size:100% 100%,auto 96%;background-position:center,92% center;
mix-blend-mode:multiply}
.pc-hero h1{font:500 clamp(38px,5vw,63px)/1.12 Georgia,serif;color:#164846;margin:8px 0}
.pc-hero p{margin:0;color:#315653;font-size:16px;max-width:60%}
.pc-hero small{font-weight:650;color:#386764}
@media(max-width:600px){.pc-hero{padding:20px}.pc-hero:before{opacity:.42}.pc-hero p{max-width:88%}}
</style><section class="pc-hero"><small>Учебная радиология</small><h1>Pulmo Consilium</h1>
<p>Рабочее место врача для просмотра детских рентгенограмм грудной клетки</p></section>
""".replace("IMAGE", background()),
    unsafe_allow_html=True,
)

with st.expander("Рентгенологический пример и границы применения"):
    a, b = st.columns([1, 2])
    a.image(str(ASSETS / "round-pneumonia.png"), width=245)
    b.write(
        "Фронтальная рентгенограмма пятилетней девочки. Звёздочкой авторы обозначили "
        "округлую тень справа. Эта отметка относится только к опубликованному примеру."
    )
    b.markdown(
        "[A. Hart, E. Y. Lee, рис. 10.7](https://doi.org/10.1007/978-3-030-11149-6_10) · "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)"
    )
    b.caption(
        "Модель обучена на снимках детей от 1 до 5 лет. Она оценивает весь кадр. "
        "Клиническое решение принимает врач с учётом осмотра и других данных."
    )

st.subheader("Снимки исследования")
uploads = st.file_uploader(
    "Выберите один или несколько JPEG или PNG",
    type=["jpeg", "jpg", "png"],
    accept_multiple_files=True,
    max_upload_size=8,
)
cases = st.session_state.setdefault("cases", {})
files = {f.file_id: f for f in uploads}
for removed in cases.keys() - files.keys():
    del cases[removed]
if not files:
    st.caption("После загрузки можно переключаться между снимками и заполнять отдельный протокол.")
    st.stop()
ids = list(files)


def remember_previous():
    previous = st.session_state.get("last_case")
    if previous in cases:
        for field in ("decision", "comment"):
            key = f"{previous}_{field}"
            if key in st.session_state and cases[previous].get(field) != st.session_state[key]:
                cases[previous][field] = st.session_state[key]
                cases[previous].pop("saved", None)


active = st.radio(
    "Текущий снимок",
    ids,
    horizontal=True,
    on_change=remember_previous,
    format_func=lambda k: f"{ids.index(k) + 1}. {files[k].name}",
)
item = files[active]
st.session_state["last_case"] = active
case = cases.setdefault(active, {})
raw = item.getvalue()
left, right = st.columns([1, 1], gap="large")
with left:
    st.markdown("#### Просмотр снимка")
    try:
        if len(raw) > 8 * 1024**2:
            raise ValueError
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in {"JPEG", "PNG"} or im.width * im.height > 20_000_000:
                raise ValueError
            dims = im.size
            im.thumbnail((680, 480))
            st.image(im.copy(), width="stretch")
        st.caption(f"{item.name} · {dims[0]} × {dims[1]} пикселей")
    except (ValueError, OSError, Image.DecompressionBombError, UnidentifiedImageError):
        st.error("Не удалось прочитать файл. Выберите JPEG или PNG до 8 МиБ и 20 мегапикселей.")
        st.stop()


def persist(file_id, field):
    case = st.session_state["cases"][file_id]
    case[field] = st.session_state[f"{file_id}_{field}"]
    case.pop("saved", None)
    if field == "confirmed" and not case[field]:
        case.pop("cam", None)
        case.pop("result", None)
        case.pop("error", None)


with right:
    st.markdown("#### Оценка модели")
    confirmed = st.checkbox(
        "Подтверждаю детский возраст и фронтальную проекцию",
        value=case.get("confirmed", False),
        key=active + "_confirmed",
        on_change=persist,
        args=(active, "confirmed"),
    )
    if st.button("Проверить снимок", type="primary", disabled=not confirmed):
        case.pop("cam", None)
        case.pop("result", None)
        case.pop("error", None)
        case.pop("saved", None)
        try:
            with st.spinner("Обработка снимка"):
                response = requests.post(
                    API + "/predict",
                    json={
                        "image_base64": base64.b64encode(raw).decode(),
                        "confirmed_pediatric_frontal": confirmed,
                    },
                    timeout=60,
                )
                if response.status_code == 422:
                    reason = response.json().get("detail")
                    case["error"] = (
                        reason if isinstance(reason, str) else "Проверьте входные данные."
                    )
                else:
                    response.raise_for_status()
                    case["result"] = response.json()
        except (requests.RequestException, ValueError):
            case["error"] = "API недоступен. Повторите проверку, когда соединение восстановится."
    if case.get("error"):
        st.warning(case["error"])
    result = case.get("result")
    if result and confirmed:
        st.metric("Оценка класса PNEUMONIA", f"{result['score']:.4f}")
        st.write(f"Класс модели: **{result['label']}** · Порог: {result['threshold']:.6f}")
        st.caption(
            f"Модель {result['architecture']}. Оценка не калибрована для клинического применения."
        )
        if result["architecture"] == "b2-TabM-Muon-0.01-0.2-42":
            st.caption(
                "На внутреннем тесте модель дала 148 ложных тревог на 221 контрольном снимке."
            )
if not result or not confirmed:
    st.stop()
with right:
    legacy = result["architecture"] == "tf_efficientnet_b2.in1k"
    if not legacy:
        st.caption("Карта доступна отдельно для исходной CNN. Она не объясняет ответ TabM.")
    if st.button("Показать Grad-CAM" if legacy else "Сравнить с CNN и показать Grad-CAM"):
        try:
            response = requests.post(
                API + "/explain/cnn",
                json={
                    "image_base64": base64.b64encode(raw).decode(),
                    "confirmed_pediatric_frontal": confirmed,
                },
                timeout=60,
            )
            response.raise_for_status()
            explained = response.json()
            if explained["architecture"] != "tf_efficientnet_b2.in1k":
                raise ValueError("Разные модели")
            if legacy and (
                explained["label"] != result["label"]
                or explained["architecture"] != result["architecture"]
                or explained["threshold"] != result["threshold"]
                or abs(explained["score"] - result["score"]) > 1e-5
            ):
                raise ValueError("Разные ответы модели")
            case["cam"] = explained
        except (requests.RequestException, ValueError, KeyError):
            st.warning("Карта недоступна. Повторите проверку снимка.")
if case.get("cam"):
    cam = case["cam"]
    st.divider()
    st.subheader("Отдельный прогноз CNN" if not legacy else "Прогноз CNN")
    original, mapped = st.columns(2, gap="large")
    with original:
        st.markdown("#### Исходная рентгенограмма")
        st.image(raw, width="stretch")
    with mapped:
        st.markdown(f"#### Grad-CAM · EfficientNet-B2 · {cam['label']}")
        st.image(base64.b64decode(cam["overlay_png"]), width="stretch")
    st.write(f"**CNN** · Оценка PNEUMONIA {cam['score']:.4f} · Порог CNN {cam['threshold']:.6f}")
    if not legacy:
        st.caption("Карта относится только к CNN. В протоколе сохраняется исходный ответ TabM.")
    st.caption(
        f"Оранжевым выделены области, поддерживающие ответ модели. "
        f"Исходная сетка {cam['grid'][0]} × {cam['grid'][1]}. "
        "Карта не определяет границы поражения и не подтверждает диагноз."
    )
st.divider()
st.subheader("Протокол врача")
st.caption(
    "Только учебные данные. Автозаполнение имитирует поля DICOM, сведения из снимка не считываются."
)
if st.button("Заполнить демонстрационную анкету", disabled="patient" in case):
    case["patient"] = demo_patient()
if "patient" not in case:
    st.stop()
patient = case["patient"]
st.write(
    f"**{patient['name']}** · Пол: {patient.get('sex', 'Не указан')} · "
    f"Возраст, лет: {patient['age']} · Исследование: {patient['study']}"
)
choices = [AGREE, DISAGREE]
decision = st.radio(
    "Оценка врача",
    choices,
    index=choices.index(case["decision"]) if case.get("decision") in choices else None,
    horizontal=True,
    key=active + "_decision",
    on_change=persist,
    args=(active, "decision"),
)
if decision == DISAGREE:
    st.caption("Укажите основание несогласия в комментарии.")
comment = st.text_area(
    "Комментарий врача",
    value=case.get("comment", ""),
    max_chars=2500,
    key=active + "_comment",
    on_change=persist,
    args=(active, "comment"),
)
st.caption(ROUTE)
if st.button(
    "Сохранить протокол и снимок",
    type="primary",
    disabled=not decision or (decision == DISAGREE and not comment.strip()),
):
    try:
        case["saved"] = archive_review(ROOT, raw, patient, result, decision, comment)
    except (OSError, sqlite3.Error, ValueError):
        st.error(
            "Запись не завершена. Проверьте доступность каталога архива и повторите сохранение."
        )
if case.get("saved"):
    key = case["saved"]
    st.success(f"Протокол сохранён в локальном архиве. Номер {key[:12]}.")
    try:
        st.download_button(
            "Скачать отчёт со снимком (ZIP)",
            download_packet(ROOT, key),
            file_name=f"{patient['study']}.zip",
            mime="application/zip",
        )
    except OSError:
        st.error("Каталог экспорта недоступен. Повторите сохранение для восстановления файлов.")
