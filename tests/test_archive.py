import io
import json
import sqlite3
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest

from ui.archive_store import AGREE, DISAGREE, archive_review, demo_patient, download_packet


@pytest.fixture
def case():
    return (
        b"\x89PNG-test",
        demo_patient(),
        {"label": "NORMAL", "score": 0.12, "threshold": 0.57, "architecture": "test"},
    )


def test_demo_patient_is_fixed_for_separate_studies():
    first, second = demo_patient(), demo_patient()
    assert first["study"] != second["study"]
    for patient in (first, second):
        assert (patient["name"], patient["sex"], patient["age"]) == (
            "Оценка Рандомная",
            "Женский",
            5,
        )


def test_archive_roundtrip(tmp_path, case):
    key = archive_review(tmp_path, *case, DISAGREE, "Уточнить <снимок>")
    with zipfile.ZipFile(io.BytesIO(download_packet(tmp_path, key))) as bundle:
        assert set(bundle.namelist()) == {"image.png", "report.json", "report.html"}
        assert bundle.read("image.png") == case[0]
        record = json.loads(bundle.read("report.json"))
        assert record["comment"] == "Уточнить <снимок>"
        assert record["patient"] == case[1] and record["prediction"] == case[2]
        assert record["synthetic_metadata"] and not record["external_transfer"]
        assert "&lt;снимок&gt;" in bundle.read("report.html").decode()
    with sqlite3.connect(tmp_path / "reviews.sqlite3") as db:
        assert db.execute("SELECT id,image FROM reviews").fetchone() == (key, case[0])


def test_archive_concurrent_repeat_and_amendment(tmp_path, case):
    def save(_):
        return archive_review(tmp_path, *case, AGREE, "")

    with ThreadPoolExecutor(max_workers=4) as pool:
        keys = set(pool.map(save, range(8)))
    assert len(keys) == 1
    assert archive_review(tmp_path, *case, DISAGREE, "Повторный просмотр") not in keys
    with sqlite3.connect(tmp_path / "reviews.sqlite3") as db:
        assert db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 2


@pytest.mark.parametrize("decision,comment", [(DISAGREE, " "), ("", ""), ("другое", "текст")])
def test_review_requires_explicit_decision(tmp_path, case, decision, comment):
    with pytest.raises(ValueError):
        archive_review(tmp_path, *case, decision, comment)
    assert not list(tmp_path.iterdir())


def test_no_archive_after_rejection(tmp_path, case):
    with pytest.raises(ValueError):
        archive_review(tmp_path, case[0], case[1], None, AGREE, "")
