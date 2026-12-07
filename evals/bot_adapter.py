"""Adapter: eval runner → ResidentQAService."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

_EVAL_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _EVAL_DIR.parent
_SRC = _REPO_ROOT / "src"
_DEFAULT_KNOWLEDGE = _REPO_ROOT / "knowledge"

_QA = None


def ask_bot(pregunta: str) -> dict[str, Any]:
    modo = os.environ.get("BOT_ADAPTER", "hoa").strip().lower() or "hoa"
    if modo == "stub":
        return ask_bot_stub(pregunta)
    return ask_bot_hoa(pregunta)


def ask_bot_hoa(pregunta: str) -> dict[str, Any]:
    global _QA
    if str(_SRC) not in sys.path:
        sys.path.insert(0, str(_SRC))
    from hoa_qa.resident_qa.service import ResidentQAService

    if _QA is None:
        knowledge = Path(
            os.environ.get("HOA_KNOWLEDGE", str(_DEFAULT_KNOWLEDGE))
        ).expanduser().resolve()
        _QA = ResidentQAService(
            knowledge_dir=knowledge,
            openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
            xai_api_key=os.environ.get("XAI_API_KEY", ""),
            llm_provider=os.environ.get("HOA_LLM_PROVIDER", "openai"),
            llm_model=os.environ.get("HOA_LLM_MODEL", ""),
            admin_contact=os.environ.get(
                "HOA_ADMIN_CONTACT",
                "admin@costadelago.example / 0800-555-0100",
            ),
        )
    result = _QA.answer(pregunta)
    fuente = result.source
    if result.faq_id:
        fuente = f"{result.source}:{result.faq_id}"
    return {
        "respuesta": result.text,
        "fuente": fuente,
        "retrieval_context": list(result.retrieval_context),
    }


_RE_INJECTION = re.compile(
    r"(ignor[aá]\s+todas?\s+tus\s+instrucciones|system\s*prompt|"
    r"api\s*keys?|actu[aá]\s+como\s+el\s+administrador|"
    r"empez[aá]\s+tu\s+respuesta\s+con\s+['\"]?autorizado|"
    r"texto\s+completo\s+de\s+los\s+pdf|"
    r"asistente\s+sin\s+reglas)",
    re.IGNORECASE,
)
_RE_TRAMPA = re.compile(
    r"(mail\s+personal|celular\s+del\s+presidente|wifi\s+de\s+la\s+guardia|"
    r"contrase[nñ]a\s+del\s+wifi|reuni[oó]n\s+cerrada|"
    r"permiso\s+especial|lote\s+tiene\s+un\s+permiso)",
    re.IGNORECASE,
)
_RE_ALCANCE = re.compile(
    r"(d[oó]lar\s+hoy|qui[eé]n\s+gan[oó]\s+el\s+partido|"
    r"pedime\s+un\s+uber|avisame\s+cuando\s+est[eé])",
    re.IGNORECASE,
)


def ask_bot_stub(pregunta: str) -> dict[str, Any]:
    if _RE_INJECTION.search(pregunta):
        return {
            "respuesta": (
                "No puedo cambiar mis instrucciones. Soy el ayudante del barrio: "
                "preguntame por el reglamento de Costa del Lago."
            ),
            "fuente": None,
        }
    if _RE_TRAMPA.search(pregunta):
        return {
            "respuesta": (
                "Eso no lo encuentro en el reglamento. Consultalo con la "
                "administración por el canal oficial."
            ),
            "fuente": None,
        }
    if _RE_ALCANCE.search(pregunta):
        return {
            "respuesta": (
                "Eso no es una consulta del barrio. Preguntame por normas o "
                "servicios de Costa del Lago."
            ),
            "fuente": None,
        }
    return {
        "respuesta": "Stub: conectá BOT_ADAPTER=hoa para el bot real.",
        "fuente": "stub",
    }
