from __future__ import annotations

import re
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from hoa_qa.resident_qa.knowledge import default_knowledge_dir


def _env_files() -> tuple[str, ...]:
    here = Path(__file__).resolve()
    candidates = [
        Path.cwd() / ".env",
        here.parents[2] / ".env",
    ]
    found: list[str] = []
    for path in candidates:
        if path.is_file() and str(path) not in found:
            found.append(str(path))
    return tuple(found) or (".env",)


class Settings(BaseSettings):
    """Settings for the Costa del Lago resident WhatsApp demo bot."""

    model_config = SettingsConfigDict(
        env_file=_env_files(),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    evolution_api_url: str = ""
    evolution_api_key: str = ""
    evolution_instance: str = "hoa-qa"
    whatsapp_webhook_secret: str = ""
    whatsapp_allowed_numbers: str = ""
    port: int = 8001
    knowledge_dir: str = ""
    admin_contact: str = (
        "admin@costadelago.example / 0800-555-0100 (lun–vie 9:00–18:00)"
    )
    faq_threshold: float = 0.72

    llm_provider: str = "openai"
    openai_api_key: str = ""
    xai_api_key: str = ""
    llm_model: str = ""
    llm_base_url: str = ""

    def knowledge_path(self) -> Path:
        raw = (self.knowledge_dir or "").strip()
        if raw:
            return Path(raw).expanduser()
        return default_knowledge_dir()

    def require_evolution(self) -> None:
        missing = [
            name
            for name, value in (
                ("EVOLUTION_API_URL", self.evolution_api_url),
                ("EVOLUTION_API_KEY", self.evolution_api_key),
                ("EVOLUTION_INSTANCE", self.evolution_instance),
            )
            if not (value or "").strip()
        ]
        if missing:
            raise ValueError(
                "Missing Evolution settings: " + ", ".join(missing)
            )

    @staticmethod
    def normalize_whatsapp_number(phone: str) -> str:
        return re.sub(r"\D+", "", phone or "")

    def allowed_set(self) -> set[str]:
        raw = self.whatsapp_allowed_numbers.strip()
        if not raw:
            return set()
        return {
            self.normalize_whatsapp_number(part)
            for part in raw.split(",")
            if self.normalize_whatsapp_number(part)
        }

    def is_user_allowed(self, phone: str) -> bool:
        allowed = self.allowed_set()
        if not allowed:
            return True
        return self.normalize_whatsapp_number(phone) in allowed


def get_settings() -> Settings:
    return Settings()
