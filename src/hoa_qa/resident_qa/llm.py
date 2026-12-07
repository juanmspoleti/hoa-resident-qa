from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Respondés consultas de vecinos de Costa del Lago por WhatsApp.\n"
    "Estilo: corto, simple, hablado. Sin tono de chatbot ni frases tipo "
    "\"según la documentación\", \"es importante destacar\", \"en resumen\".\n"
    "Usá SOLO el contexto. Si no alcanza, decí que no lo tenés y pasá Atención al Vecino.\n"
    "Si el mensaje incluye un texto citado + una respuesta corta, tratá ambos "
    "como una sola pregunta.\n"
    "No mezcles temas (obra ≠ jardinería ≠ playa ≠ Club House ≠ Club Costa del Lago).\n"
    "No inventes horarios, montos ni trámites. No digas que sos una IA."
)

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
    },
    "xai": {
        "base_url": "https://api.x.ai/v1",
        "model": "grok-2-latest",
    },
}


class ChatCompletionsClient:
    """Minimal OpenAI-compatible Chat Completions client (OpenAI, xAI, …)."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str,
        base_url: str,
        provider: str = "openai",
        timeout: float = 45.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.provider = provider
        self.timeout = timeout

    def complete(self, *, user_question: str, context: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Contexto:\n{context}\n\n"
                        f"Pregunta del vecino:\n{user_question}\n\n"
                        "Respuesta:"
                    ),
                },
            ],
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if response.is_error:
                logger.warning(
                    "%s error %s: %s",
                    self.provider,
                    response.status_code,
                    (response.text or "")[:400],
                )
            response.raise_for_status()
            data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"Unexpected {self.provider} response: {data!r}"
            ) from exc
        return str(content or "").strip()


# Backwards-compatible alias used by older tests/imports.
class GrokClient(ChatCompletionsClient):
    def __init__(
        self,
        api_key: str,
        *,
        model: str = "grok-2-latest",
        base_url: str = "https://api.x.ai/v1",
        timeout: float = 45.0,
    ) -> None:
        super().__init__(
            api_key,
            model=model,
            base_url=base_url,
            provider="xai",
            timeout=timeout,
        )


def build_llm_client(
    *,
    provider: str,
    openai_api_key: str = "",
    xai_api_key: str = "",
    model: str = "",
    base_url: str = "",
) -> ChatCompletionsClient | None:
    provider_norm = (provider or "").strip().lower() or "openai"
    defaults = PROVIDER_DEFAULTS.get(provider_norm, PROVIDER_DEFAULTS["openai"])

    if provider_norm == "xai":
        api_key = (xai_api_key or "").strip()
    else:
        api_key = (openai_api_key or "").strip()
        provider_norm = "openai"

    if not api_key:
        # Convenience: if provider unset/openai but only XAI key present, use xAI.
        if (xai_api_key or "").strip() and not (openai_api_key or "").strip():
            api_key = xai_api_key.strip()
            provider_norm = "xai"
            defaults = PROVIDER_DEFAULTS["xai"]
        else:
            return None

    return ChatCompletionsClient(
        api_key,
        model=(model or "").strip() or defaults["model"],
        base_url=(base_url or "").strip() or defaults["base_url"],
        provider=provider_norm,
    )
