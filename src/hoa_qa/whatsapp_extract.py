"""Baileys/Evolution message helpers (text + quoted reply)."""

from __future__ import annotations


def unwrap_payload(body: dict) -> dict:
    data = body.get("data")
    if isinstance(data, dict):
        return data
    return body


def is_from_me(payload: dict) -> bool:
    key = payload.get("key")
    if isinstance(key, dict) and key.get("fromMe") is True:
        return True
    return payload.get("fromMe") is True


def extract_remote_jid(payload: dict) -> str | None:
    key = payload.get("key")
    if isinstance(key, dict) and key.get("remoteJid"):
        return str(key["remoteJid"])
    if payload.get("remoteJid"):
        return str(payload["remoteJid"])
    return None


def extract_text(message: dict | None) -> str | None:
    if not isinstance(message, dict):
        return None
    if isinstance(message.get("conversation"), str):
        return message["conversation"]
    ext = message.get("extendedTextMessage")
    if isinstance(ext, dict) and isinstance(ext.get("text"), str):
        return ext["text"]
    return None


def message_body_text(message: dict | None) -> str | None:
    if not isinstance(message, dict):
        return None
    text = extract_text(message)
    if text and str(text).strip():
        return str(text).strip()
    for key in ("imageMessage", "videoMessage", "documentMessage"):
        media = message.get(key)
        if isinstance(media, dict):
            caption = media.get("caption")
            if isinstance(caption, str) and caption.strip():
                return caption.strip()
    return None


def extract_quoted_text(message: dict | None) -> str | None:
    if not isinstance(message, dict):
        return None
    context = message.get("contextInfo")
    if not isinstance(context, dict):
        ext = message.get("extendedTextMessage")
        if isinstance(ext, dict):
            context = ext.get("contextInfo")
    if not isinstance(context, dict):
        return None
    quoted = context.get("quotedMessage")
    if not isinstance(quoted, dict):
        return None
    return message_body_text(quoted)


def chunk_whatsapp_text(text: str, *, limit: int = 3500) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    while text:
        chunks.append(text[:limit])
        text = text[limit:]
    return chunks
