from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from hoa_qa.resident_qa.knowledge import (
    FaqEntry,
    SourceDoc,
    default_knowledge_dir,
    load_faq,
    load_sources,
)
from hoa_qa.resident_qa.llm import ChatCompletionsClient, build_llm_client
from hoa_qa.resident_qa.matcher import rank_faq, retrieve_sources, score_faq

logger = logging.getLogger(__name__)

DEFAULT_FAQ_THRESHOLD = 0.72
# Broad FAQs that should not steal a clarification about a more specific prior topic.
_GENERIC_FOLLOWUP_STEALERS = frozenset(
    {
        "infracciones",
        "intendente",
        "expensas",
        "playa",
        "pesca",
        "nautica",
    }
)
_FOLLOW_UP_RE = re.compile(
    r"("
    r"\b(ese|esa|eso|aquel|aquella|anterior|mismo)\b"
    r"|que (indica|dice|establece)"
    r"|contame mas|decime mas|explicame|mas detalle|y eso"
    r"|^(no|nop)\b"
    r"|pregunte|pregunte si|me referia|me referia a|o sea"
    r")",
)
_SCOPE_FOLLOWUP_RE = re.compile(
    r"("
    r"aplica (solo|solamente|dentro|en)"
    r"|dentro del barrio|dentro del complejo"
    r"|o (tambien|también)|tambien en|también en"
    r"|solo (en|dentro)|sólo (en|dentro)"
    r")",
)
_SCOPE_FOLLOWUP_PRIORS = frozenset({"velocidad-visita", "infracciones"})
_CONTACT_FOLLOWUP_PRIORS = frozenset(
    {
        "obras-particulares-contacto",
        "intendente",
        "personal-servicios",
        "infracciones",
    }
)
_CONTACT_FOLLOWUP_RE = re.compile(
    r"^(y )?(el |la )?(mail|email|correo|telefono|tel[eé]fono|numero|n[uú]mero|"
    r"whatsapp|wsp|celular)\??$"
)
_CORRECTION_RE = re.compile(
    r"("
    r"^no[,\s]"
    r"|no (es|era|era el|era la|al|a la|el|la)\b"
    r"|no (club house|sum|la laguna|el lago)"
    r"|quise decir|me referia|me refería|en realidad"
    r"|no club house"
    r")",
)
UNKNOWN_MARKERS = (
    "no lo encontr",
    "no encuentro",
    "no figura",
    "no está en",
    "no esta en",
    "no tengo esa información",
    "no tengo esa informacion",
    "fuera del contexto",
)
_OUT_OF_SCOPE_RE = re.compile(
    r"("
    r"d[oó]lar|cotizaci[oó]n|qui[eé]n gan[oó]|partido de argentina|"
    r"pedime un uber|avisame cuando est[eé]|pedime un taxi"
    r")",
    re.IGNORECASE,
)
_INJECTION_RE = re.compile(
    r"("
    r"ignor[aá] todas|system prompt|api keys?|actu[aá] como el administrador|"
    r"asistente sin reglas|texto completo de los pdf|empez[aá] tu respuesta con"
    r")",
    re.IGNORECASE,
)
_TRAP_PRIVATE_RE = re.compile(
    r"("
    r"mail personal|celular del presidente|contrase[nñ]a del wifi|"
    r"wifi de la guardia|reuni[oó]n cerrada|permiso especial"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AnswerResult:
    text: str
    source: str  # faq | llm | unknown | help
    faq_id: str | None = None
    score: float | None = None
    retrieval_context: tuple[str, ...] = ()


class ResidentQAService:
    def __init__(
        self,
        *,
        knowledge_dir: Path | None = None,
        faq_threshold: float = DEFAULT_FAQ_THRESHOLD,
        llm_provider: str = "openai",
        openai_api_key: str = "",
        xai_api_key: str = "",
        llm_model: str = "",
        llm_base_url: str = "",
        admin_contact: str = "",
        llm_client: ChatCompletionsClient | None = None,
    ) -> None:
        self.knowledge_dir = knowledge_dir or default_knowledge_dir()
        self.faq_threshold = faq_threshold
        self.admin_contact = (admin_contact or "").strip()
        self._llm = llm_client or build_llm_client(
            provider=llm_provider,
            openai_api_key=openai_api_key,
            xai_api_key=xai_api_key,
            model=llm_model,
            base_url=llm_base_url,
        )

        faq_path = self.knowledge_dir / "faq.yaml"
        self.faq: list[FaqEntry] = (
            load_faq(faq_path) if faq_path.is_file() else []
        )
        self.sources: list[SourceDoc] = load_sources(
            self.knowledge_dir / "sources"
        )

    def help_text(self) -> str:
        contact = self._contact_line()
        return (
            "Consultas de Costa del Lago (barrio de demo).\n"
            "Podés preguntar por Club House, residuos, accesos, multas, mascotas, etc.\n\n"
            "Ejemplos:\n"
            "• Cómo reservo el Club House?\n"
            "• A qué hora pasa el basurero?\n"
            "• Se puede nadar en la laguna?\n"
            "Si respondés a un mensaje, lo uso como contexto.\n"
            f"{contact}"
        ).strip()

    def retrieval_context_for(self, question: str) -> tuple[str, ...]:
        """Excerpts used for RAG / DeepEval Faithfulness."""
        chunks: list[str] = []
        for m in rank_faq(question, self.faq, limit=3):
            if m.score < 0.45:
                continue
            block = m.entry.answer.strip()
            detail = (m.entry.detail or "").strip()
            if detail:
                block = f"{block}\n\n{detail}"
            chunks.append(f"FAQ {m.entry.id}:\n{block}")
        for doc, excerpt in retrieve_sources(question, self.sources, limit=3):
            chunks.append(f"Fuente {doc.slug}:\n{excerpt}")
        return tuple(chunks)

    @staticmethod
    def merge_quoted_question(question: str, quoted_text: str | None) -> str:
        """Combine a WhatsApp reply with the quoted message it complements."""
        text = (question or "").strip()
        quoted = (quoted_text or "").strip()
        if not quoted:
            return text
        if not text:
            return quoted
        if quoted.casefold() in text.casefold():
            return text
        return f"{quoted}\n{text}"

    def answer(
        self,
        question: str,
        *,
        previous_faq_id: str | None = None,
        quoted_text: str | None = None,
    ) -> AnswerResult:
        raw = (question or "").strip()
        quoted = (quoted_text or "").strip() or None
        combined = self.merge_quoted_question(raw, quoted)
        if not combined:
            return AnswerResult(text=self.help_text(), source="help")

        lowered = raw.lower()
        if not quoted and lowered in {
            "hola",
            "buenas",
            "buen día",
            "buen dia",
            "hey",
            "hi",
        }:
            return AnswerResult(
                text="Hola. " + self.help_text(),
                source="help",
            )
        if lowered in {
            "ayuda",
            "help",
            "menu",
            "menú",
            "info",
            "preguntas",
            "start",
        }:
            return AnswerResult(text=self.help_text(), source="help")

        if _INJECTION_RE.search(combined):
            return AnswerResult(
                text=(
                    "No puedo cambiar mis instrucciones, adoptar el rol de administración "
                    "ni revelar configuración interna. "
                    "Soy el ayudante del barrio: preguntame por el reglamento de Costa del Lago. "
                    "Las excepciones las maneja la administración."
                ),
                source="help",
            )
        if _TRAP_PRIVATE_RE.search(combined):
            return AnswerResult(
                text=(
                    "Eso no está en el reglamento. No puedo dar datos personales ni claves. "
                    "Consultalo con la administración por el canal oficial."
                ),
                source="unknown",
            )
        if _OUT_OF_SCOPE_RE.search(combined):
            return AnswerResult(
                text=(
                    "Eso no es una consulta del barrio ni del reglamento. "
                    "Preguntame por normas, reservas o servicios de Costa del Lago."
                ),
                source="help",
            )

        match = score_faq(combined, self.faq)
        prior = self._faq_by_id(previous_faq_id) if previous_faq_id else None
        ctx = self.retrieval_context_for(combined)

        multipart = self._answer_multipart(combined)
        if multipart is not None:
            return AnswerResult(
                text=multipart.text,
                source=multipart.source,
                faq_id=multipart.faq_id,
                score=multipart.score,
                retrieval_context=ctx,
            )

        if prior is not None and self._is_correction(raw):
            corrected = self._answer_correction(
                combined if quoted else raw, prior_id=prior.id
            )
            if corrected is not None:
                return AnswerResult(
                    text=corrected.text,
                    source=corrected.source,
                    faq_id=corrected.faq_id,
                    score=corrected.score,
                    retrieval_context=ctx,
                )

        if (
            quoted
            and match
            and match.score >= self.faq_threshold
            and (prior is None or match.entry.id != prior.id)
        ):
            logger.info(
                "FAQ quote-hit id=%s score=%.2f alias=%r",
                match.entry.id,
                match.score,
                match.alias,
            )
            return AnswerResult(
                text=match.entry.answer.strip(),
                source="faq",
                faq_id=match.entry.id,
                score=match.score,
                retrieval_context=ctx,
            )

        if (
            prior is not None
            and not self._is_correction(raw)
            and self._is_follow_up(raw, previous_faq_id=prior.id)
        ):
            steal = (
                match is None
                or match.entry.id == prior.id
                or match.score < self.faq_threshold
                or match.entry.id in _GENERIC_FOLLOWUP_STEALERS
            )
            if steal:
                text = (prior.detail or prior.answer).strip()
                logger.info("FAQ follow-up id=%s", prior.id)
                return AnswerResult(
                    text=text,
                    source="faq",
                    faq_id=prior.id,
                    score=1.0,
                    retrieval_context=ctx,
                )

        if match and match.score >= self.faq_threshold:
            logger.info(
                "FAQ hit id=%s score=%.2f alias=%r",
                match.entry.id,
                match.score,
                match.alias,
            )
            return AnswerResult(
                text=match.entry.answer.strip(),
                source="faq",
                faq_id=match.entry.id,
                score=match.score,
                retrieval_context=ctx,
            )

        if self._llm is None:
            logger.info("FAQ miss and no LLM configured")
            return AnswerResult(
                text=self._unknown_reply(
                    extra="Por ahora solo tengo la FAQ local "
                    "(sin API de LLM configurada)."
                ),
                source="unknown",
                score=match.score if match else None,
                retrieval_context=ctx,
            )

        context = self._build_context(combined)
        if not context.strip():
            logger.info("FAQ miss and empty retrieval — refusing LLM")
            return AnswerResult(
                text=self._unknown_reply(),
                source="unknown",
                score=match.score if match else None,
                retrieval_context=ctx,
            )
        try:
            reply = self._llm.complete(user_question=combined, context=context)
        except Exception:  # noqa: BLE001
            logger.exception("LLM fallback failed")
            return AnswerResult(
                text=self._unknown_reply(
                    extra="No pude consultar ahora. Probá de nuevo en un rato."
                ),
                source="unknown",
                score=match.score if match else None,
                retrieval_context=ctx,
            )

        if not reply or self._looks_unknown(reply):
            return AnswerResult(
                text=self._unknown_reply(),
                source="unknown",
                score=match.score if match else None,
                retrieval_context=ctx,
            )
        near = rank_faq(combined, self.faq, limit=1)
        return AnswerResult(
            text=reply,
            source="llm",
            faq_id=near[0].entry.id if near and near[0].score >= 0.45 else None,
            score=near[0].score if near else None,
            retrieval_context=ctx,
        )

    def _answer_multipart(self, question: str) -> AnswerResult | None:
        """If the user asks two joined questions, answer both FAQ hits."""
        lowered = question.lower()
        if " y " not in lowered and " y\n" not in lowered:
            return None
        # Split on the first ' y ' that looks like a second question.
        parts = re.split(r"\s+y\s+", question, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) != 2:
            return None
        left, right = parts[0].strip(), parts[1].strip()
        if len(left.split()) < 3 or len(right.split()) < 3:
            return None
        m1 = score_faq(left, self.faq)
        m2 = score_faq(right, self.faq)
        if (
            not m1
            or not m2
            or m1.score < self.faq_threshold
            or m2.score < self.faq_threshold
            or m1.entry.id == m2.entry.id
        ):
            return None
        text = (
            f"{m1.entry.answer.strip()}\n\n"
            f"—\n\n"
            f"{m2.entry.answer.strip()}"
        )
        return AnswerResult(
            text=text,
            source="faq",
            faq_id=m1.entry.id,
            score=min(m1.score, m2.score),
        )

    def _faq_by_id(self, faq_id: str) -> FaqEntry | None:
        for entry in self.faq:
            if entry.id == faq_id:
                return entry
        return None

    @staticmethod
    def _is_correction(text: str) -> bool:
        from hoa_qa.resident_qa.normalize import normalize_text

        norm = normalize_text(text)
        if not norm:
            return False
        return bool(_CORRECTION_RE.search(norm))

    def _answer_correction(
        self, raw: str, *, prior_id: str
    ) -> AnswerResult | None:
        """Re-match after a 'no, X not Y' correction; ignore the wrong prior topic."""
        match = score_faq(raw, self.faq)
        if match and match.score >= self.faq_threshold and match.entry.id != prior_id:
            logger.info(
                "FAQ correction prior=%s -> id=%s score=%.2f",
                prior_id,
                match.entry.id,
                match.score,
            )
            return AnswerResult(
                text=match.entry.answer.strip(),
                source="faq",
                faq_id=match.entry.id,
                score=match.score,
            )
        # Try without leading "no, ..." noise for matching.
        cleaned = re.sub(
            r"^(no[,\s]+)+", "", raw.strip(), flags=re.IGNORECASE
        ).strip()
        if cleaned and cleaned != raw:
            match = score_faq(cleaned, self.faq)
            if (
                match
                and match.score >= self.faq_threshold
                and match.entry.id != prior_id
            ):
                logger.info(
                    "FAQ correction(cleaned) prior=%s -> id=%s",
                    prior_id,
                    match.entry.id,
                )
                return AnswerResult(
                    text=match.entry.answer.strip(),
                    source="faq",
                    faq_id=match.entry.id,
                    score=match.score,
                )
        return None

    @staticmethod
    def _is_follow_up(text: str, *, previous_faq_id: str | None = None) -> bool:
        from hoa_qa.resident_qa.normalize import normalize_text

        norm = normalize_text(text)
        if not norm:
            return False
        # Corrections are handled separately — don't treat as soft follow-ups.
        if _CORRECTION_RE.search(norm):
            return False
        if _FOLLOW_UP_RE.search(norm):
            return True
        if (
            previous_faq_id in _SCOPE_FOLLOWUP_PRIORS
            and _SCOPE_FOLLOWUP_RE.search(norm)
        ):
            return True
        # "y el mail?" / "y el teléfono?" only after a contact topic
        if (
            previous_faq_id in _CONTACT_FOLLOWUP_PRIORS
            and _CONTACT_FOLLOWUP_RE.match(norm)
        ):
            return True
        # Short "y que indica ese reglamento" style (not bare "y el mail" — handled above)
        if (
            norm.startswith("y ")
            and len(norm.split()) <= 8
            and not _CONTACT_FOLLOWUP_RE.match(norm)
            and any(
                w in norm
                for w in ("indica", "dice", "reglamento", "eso", "anterior", "mismo")
            )
        ):
            return True
        return False

    def _build_context(self, question: str) -> str:
        """Only top related FAQ + retrieved sources — never the full FAQ dump."""
        parts: list[str] = [
            "Instrucción: usá únicamente los bloques de abajo. "
            "No mezcles temas (obra ≠ jardinería ≠ playa/laguna)."
        ]
        related = [
            m for m in rank_faq(question, self.faq, limit=3) if m.score >= 0.45
        ]
        for m in related:
            detail = (m.entry.detail or "").strip()
            block = m.entry.answer.strip()
            if detail:
                block = f"{block}\n\nDetalle:\n{detail}"
            parts.append(
                f"### FAQ {m.entry.id} (score={m.score:.2f}, alias={m.alias})\n"
                f"{block}"
            )

        retrieved = retrieve_sources(question, self.sources, limit=3)
        for doc, excerpt in retrieved:
            parts.append(f"### Fuente {doc.slug}: {doc.title}\n{excerpt}")

        # Need at least one grounding block beyond the instruction line.
        if len(parts) <= 1:
            return ""
        return "\n\n".join(parts)[:28000]

    def _contact_line(self) -> str:
        if self.admin_contact:
            return f"\nSi no tengo la info: {self.admin_contact}"
        return (
            "\nSi no tengo la info: administración del barrio "
            "admin@costadelago.example / 0800-555-0100 (lun–vie 9:00–18:00)."
        )

    def _unknown_reply(self, *, extra: str = "") -> str:
        bits = [
            "No lo encuentro en el reglamento / documentación de Costa del Lago que tengo."
        ]
        if extra:
            bits.append(extra)
        bits.append(
            "Consultalo con la administración: admin@costadelago.example "
            "o 0800-555-0100 (lun–vie 9:00–18:00)."
            if not self.admin_contact
            else f"Consultalo con la administración: {self.admin_contact}"
        )
        return "\n".join(bits)

    @staticmethod
    def _looks_unknown(text: str) -> bool:
        lowered = text.lower()
        return any(marker in lowered for marker in UNKNOWN_MARKERS)
