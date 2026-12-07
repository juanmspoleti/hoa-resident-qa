from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from hoa_qa.resident_qa.normalize import normalize_text, tokens

logger = logging.getLogger(__name__)

_FRONT_MATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass(frozen=True)
class FaqEntry:
    id: str
    aliases: tuple[str, ...]
    answer: str
    source: str = ""
    detail: str = ""
    alias_norm: tuple[str, ...] = field(default_factory=tuple)
    alias_tokens: tuple[frozenset[str], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SourceDoc:
    slug: str
    title: str
    category: str
    path: Path
    body: str
    body_norm: str
    body_tokens: frozenset[str]


def default_knowledge_dir() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        Path.cwd() / "knowledge",
        here.parents[3] / "knowledge",  # repo/src/hoa_qa/resident_qa
        here.parents[2] / "knowledge",
    ]
    for path in candidates:
        if (path / "faq.yaml").is_file() or (path / "sources").is_dir():
            return path
    return candidates[0]


def load_faq(path: Path) -> list[FaqEntry]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries_raw = raw.get("entries") or []
    entries: list[FaqEntry] = []
    for item in entries_raw:
        if not isinstance(item, dict):
            continue
        eid = str(item.get("id") or "").strip()
        answer = str(item.get("answer") or "").strip()
        if not eid or not answer:
            continue
        aliases = tuple(
            str(a).strip()
            for a in (item.get("aliases") or [])
            if str(a).strip()
        )
        alias_norm = tuple(normalize_text(a) for a in aliases)
        alias_tokens = tuple(frozenset(tokens(a)) for a in aliases)
        entries.append(
            FaqEntry(
                id=eid,
                aliases=aliases,
                answer=answer,
                source=str(item.get("source") or "").strip(),
                detail=str(item.get("detail") or "").strip(),
                alias_norm=alias_norm,
                alias_tokens=alias_tokens,
            )
        )
    logger.info("Loaded %d FAQ entries from %s", len(entries), path)
    return entries


def _strip_front_matter(text: str) -> tuple[dict[str, str], str]:
    match = _FRONT_MATTER_RE.match(text)
    meta: dict[str, str] = {}
    if not match:
        return meta, text
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip('"').strip("'")
    return meta, text[match.end() :]


def load_sources(sources_dir: Path) -> list[SourceDoc]:
    if not sources_dir.is_dir():
        logger.warning("Sources dir missing: %s", sources_dir)
        return []
    docs: list[SourceDoc] = []
    for path in sorted(sources_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        meta, body = _strip_front_matter(text)
        body = body.strip()
        if len(body) < 40:
            continue
        title = meta.get("title") or path.stem
        docs.append(
            SourceDoc(
                slug=path.stem,
                title=title,
                category=meta.get("category") or "reglamento",
                path=path,
                body=body,
                body_norm=normalize_text(body),
                body_tokens=frozenset(tokens(body)),
            )
        )
    logger.info("Loaded %d Markdown sources from %s", len(docs), sources_dir)
    return docs
