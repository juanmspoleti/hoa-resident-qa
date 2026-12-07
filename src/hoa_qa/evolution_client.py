from __future__ import annotations

import logging
import re
from typing import Any

import httpx

logger = logging.getLogger(__name__)


def _digits_only(number: str) -> str:
    return re.sub(r"\D+", "", number or "")


class EvolutionClient:
    """Minimal Evolution API v2 HTTP client (text)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        instance: str,
        timeout: float = 25.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.instance = instance
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {"apikey": self.api_key, "Content-Type": "application/json"}

    def send_text(self, number: str, text: str) -> dict:
        number = _digits_only(number)
        body = {"number": number, "text": text}
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/message/sendText/{self.instance}",
                headers=self._headers(),
                json=body,
            )
            if response.is_error:
                logger.warning(
                    "Evolution sendText -> %s: %s",
                    response.status_code,
                    (response.text or "")[:500],
                )
            response.raise_for_status()
            data = response.json()
            return data if isinstance(data, dict) else {"data": data}
