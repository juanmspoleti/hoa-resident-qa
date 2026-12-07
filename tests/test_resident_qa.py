from __future__ import annotations

from pathlib import Path

from hoa_qa.resident_qa.service import ResidentQAService

KNOWLEDGE = Path(__file__).resolve().parents[1] / "knowledge"


def qa() -> ResidentQAService:
    return ResidentQAService(
        knowledge_dir=KNOWLEDGE,
        openai_api_key="",
        xai_api_key="",
        admin_contact="admin@costadelago.example",
    )


def test_laguna_prohibido() -> None:
    r = qa().answer("¿Se puede nadar en la laguna?")
    assert r.source == "faq"
    assert r.faq_id == "laguna"
    assert "prohibido" in r.text.lower()
    assert r.retrieval_context


def test_residuos_horario() -> None:
    r = qa().answer("a q hora pasa el basurero???")
    assert r.faq_id == "residuos"
    assert "mañana" in r.text.lower()


def test_zoom_is_club_house() -> None:
    r = qa().answer("como reservo el zoom y q sale")
    assert r.faq_id == "club-house-reserva"
    assert "ResidentApp" in r.text
    assert "50" in r.text


def test_correa_todos() -> None:
    r = qa().answer("El perro tiene que ir atado con correa?")
    assert r.faq_id == "mascotas"
    assert "correa" in r.text.lower()


def test_velocidad() -> None:
    r = qa().answer("Cuál es la velocidad máxima dentro del barrio?")
    assert r.faq_id == "velocidad-maxima"
    assert "20" in r.text and "30" in r.text


def test_unknown_derives() -> None:
    r = qa().answer("color exacto de las baldosas inventadas xyz123")
    assert r.source == "unknown"
    assert "administración" in r.text.lower()
