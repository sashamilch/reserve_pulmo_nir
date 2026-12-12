"""One local SQLite transaction per reviewed image; printable offline exports."""

import hashlib
import html
import io
import json
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

AGREE = "Согласен с моделью"
DISAGREE = "Не согласен с моделью"
ROUTE = "Вымышленное направление: доктор Л. А. Примерова, учебная клиника «Пульмо-Демо». Запись и передача данных не выполняются."


def demo_patient():
    return {
        "name": "Оценка Рандомная",
        "sex": "Женский",
        "age": 5,
        "study": "DEMO-" + uuid4().hex[:8].upper(),
    }


def printable(record, image_name):
    fields = {
        "Исследование": record["patient"]["study"],
        "Демонстрационное имя": record["patient"]["name"],
        "Демонстрационный пол": record["patient"].get("sex", "Не указан"),
        "Демонстрационный возраст, лет": record["patient"]["age"],
        "Класс модели": record["prediction"]["label"],
        "Оценка класса PNEUMONIA": f"{record['prediction']['score']:.6f}",
        "Порог": f"{record['prediction']['threshold']:.6f}",
        "Архитектура": record["prediction"]["architecture"],
        "Решение врача": record["decision"],
        "Комментарий врача": record["comment"],
        "Дата сохранения (UTC)": record["created"],
        "SHA-256 снимка": record["sha256"],
    }
    rows = "".join(f"<dt>{k}</dt><dd>{html.escape(str(v))}</dd>" for k, v in fields.items())
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>Учебный протокол</title>
<style>body{{font:16px/1.45 Arial;max-width:780px;margin:2em auto;padding:1em;color:#173737}}
dt{{font-weight:bold}} dd{{margin:0 0 .55em;overflow-wrap:anywhere;white-space:pre-wrap}}
img{{width:50%;max-height:360px;object-fit:contain;background:#121c22}}</style>
<h1>Pulmo Consilium</h1><h2>Учебный протокол просмотра</h2>
<p>Анкета синтетическая. Данные DICOM не считывались. Протокол демонстрационный.</p>
<img src="{image_name}" alt="Исходный загруженный снимок"><dl>{rows}</dl><p>{ROUTE}</p></html>"""


def archive_review(root, raw, patient, prediction, decision, comment):
    if decision not in (AGREE, DISAGREE) or (decision == DISAGREE and not comment.strip()):
        raise ValueError("Для несогласия требуется комментарий.")
    if not raw or not prediction or prediction.get("label") not in {"NORMAL", "PNEUMONIA"}:
        raise ValueError("Требуется успешно проверенный снимок.")
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    name = "image.png" if raw.startswith(b"\x89PNG") else "image.jpeg"
    data = {
        "patient": patient,
        "synthetic_metadata": True,
        "dicom_read": False,
        "prediction": prediction,
        "decision": decision,
        "comment": comment.strip(),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "image": name,
        "external_transfer": False,
        "demonstration_referral": ROUTE,
    }
    key = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    data["created"] = datetime.now(UTC).isoformat(timespec="seconds")
    encoded = json.dumps(data, ensure_ascii=False, indent=2)
    with closing(sqlite3.connect(root / "reviews.sqlite3", timeout=20)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS reviews
            (id TEXT PRIMARY KEY, created TEXT NOT NULL, payload TEXT NOT NULL, image BLOB NOT NULL)""")
        db.execute(
            "INSERT OR IGNORE INTO reviews VALUES(?,?,?,?)", (key, data["created"], encoded, raw)
        )
        encoded, raw = db.execute("SELECT payload,image FROM reviews WHERE id=?", (key,)).fetchone()
    data = json.loads(encoded)
    files = {
        name: raw,
        "report.json": encoded.encode(),
        "report.html": printable(data, name).encode(),
    }
    folder = root / key
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        for filename, content in files.items():
            (stage / filename).write_bytes(content)
        try:
            stage.rename(folder)
        except OSError:
            if not folder.is_dir():
                raise
            if any(
                not (folder / f).is_file() or (folder / f).read_bytes() != b
                for f, b in files.items()
            ):
                raise OSError("Содержимое каталога отличается от записи архива.") from None
    return key


def download_packet(root, key):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((Path(root) / key).iterdir()):
            archive.write(path, path.name)
    return buffer.getvalue()
