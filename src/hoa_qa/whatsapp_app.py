"""WhatsApp Q&A webhook for Costa del Lago (Evolution API) — demo surface."""

from __future__ import annotations

import logging
import os

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from hoa_qa.evolution_client import EvolutionClient
from hoa_qa.resident_qa import ResidentQAService
from hoa_qa.settings import Settings, get_settings
from hoa_qa.whatsapp_extract import (
    chunk_whatsapp_text,
    extract_quoted_text,
    extract_remote_jid,
    extract_text,
    is_from_me,
    unwrap_payload,
)

logger = logging.getLogger(__name__)

MEDIA_DECLINE = (
    "Por ahora solo texto sobre el barrio (reglamentos, Club House, accesos). "
    "Escribí la pregunta o *ayuda*."
)


def _verify_webhook_secret(
    settings: Settings,
    *,
    x_webhook_secret: str | None,
    authorization: str | None,
) -> None:
    expected = (settings.whatsapp_webhook_secret or "").strip()
    if not expected:
        return
    if x_webhook_secret and x_webhook_secret.strip() == expected:
        return
    if authorization:
        auth = authorization.strip()
        if auth == expected:
            return
        if auth.lower().startswith("bearer ") and auth[7:].strip() == expected:
            return
    raise HTTPException(status_code=401, detail="Unauthorized webhook")


def create_app(settings: Settings | None = None) -> FastAPI:
    from contextlib import asynccontextmanager

    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg: Settings = app.state.settings
        app.state.qa_context = {}
        app.state.qa = ResidentQAService(
            knowledge_dir=cfg.knowledge_path(),
            faq_threshold=cfg.faq_threshold,
            llm_provider=cfg.llm_provider,
            openai_api_key=cfg.openai_api_key,
            xai_api_key=cfg.xai_api_key,
            llm_model=cfg.llm_model,
            llm_base_url=cfg.llm_base_url,
            admin_contact=cfg.admin_contact,
        )
        logger.info(
            "HOA Q&A ready knowledge=%s faq=%d sources=%d",
            cfg.knowledge_path(),
            len(app.state.qa.faq),
            len(app.state.qa.sources),
        )
        yield

    app = FastAPI(title="Costa del Lago WhatsApp Q&A", lifespan=lifespan)
    app.state.settings = settings

    @app.get("/healthz")
    async def healthz() -> dict:
        qa: ResidentQAService | None = getattr(app.state, "qa", None)
        return {
            "ok": True,
            "service": "hoa-resident-qa",
            "faq": len(qa.faq) if qa else 0,
            "sources": len(qa.sources) if qa else 0,
        }

    @app.post("/webhook/evolution")
    async def webhook_evolution(
        request: Request,
        x_webhook_secret: str | None = Header(default=None, alias="x-webhook-secret"),
        authorization: str | None = Header(default=None),
    ) -> JSONResponse:
        cfg: Settings = app.state.settings
        _verify_webhook_secret(
            cfg,
            x_webhook_secret=x_webhook_secret,
            authorization=authorization,
        )
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            raise HTTPException(status_code=400, detail="Invalid JSON") from None
        if not isinstance(body, dict):
            return JSONResponse({"ok": True, "ignored": "not_object"})

        event = str(body.get("event") or body.get("type") or "").lower()
        if event and "messages.upsert" not in event and "messages_upsert" not in event:
            if "upsert" not in event and "message" not in event:
                return JSONResponse({"ok": True, "ignored": "event", "event": event})

        payload = unwrap_payload(body)
        if is_from_me(payload):
            return JSONResponse({"ok": True, "ignored": "fromMe"})

        remote_jid = extract_remote_jid(payload)
        if not remote_jid:
            return JSONResponse({"ok": True, "ignored": "no_jid"})
        if "@g.us" in remote_jid:
            return JSONResponse({"ok": True, "ignored": "group"})

        phone = Settings.normalize_whatsapp_number(remote_jid.split("@")[0])
        if not phone:
            return JSONResponse({"ok": True, "ignored": "bad_phone"})
        if not cfg.is_user_allowed(phone):
            return JSONResponse({"ok": True, "ignored": "allowlist"})

        message = payload.get("message")
        if not isinstance(message, dict):
            return JSONResponse({"ok": True, "ignored": "no_message"})

        text = extract_text(message)
        quoted = extract_quoted_text(message)
        if (not text or not str(text).strip()) and quoted:
            text = quoted
            quoted = None
        if not text or not str(text).strip():
            return JSONResponse({"ok": True, "ignored": "no_text"})

        cfg.require_evolution()
        evo = EvolutionClient(
            cfg.evolution_api_url,
            cfg.evolution_api_key,
            cfg.evolution_instance,
        )
        qa: ResidentQAService = app.state.qa
        contexts: dict[str, str] = app.state.qa_context
        previous_faq_id = contexts.get(phone)

        result = qa.answer(
            str(text).strip(),
            previous_faq_id=previous_faq_id,
            quoted_text=quoted,
        )
        if result.faq_id:
            contexts[phone] = result.faq_id
        else:
            contexts.pop(phone, None)

        for chunk in chunk_whatsapp_text(result.text):
            evo.send_text(phone, chunk)
        return JSONResponse(
            {
                "ok": True,
                "handled": "qa",
                "source": result.source,
                "faq_id": result.faq_id,
            }
        )

    return app


app = create_app()


def run_whatsapp(settings: Settings | None = None) -> None:
    import uvicorn

    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO,
    )
    settings = settings or get_settings()
    port = int(os.environ.get("PORT") or settings.port or 8001)
    uvicorn.run(
        "hoa_qa.whatsapp_app:app",
        host="0.0.0.0",
        port=port,
        reload=False,
    )
