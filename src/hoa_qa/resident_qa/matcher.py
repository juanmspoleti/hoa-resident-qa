from __future__ import annotations

from dataclasses import dataclass

from hoa_qa.resident_qa.knowledge import FaqEntry, SourceDoc
from hoa_qa.resident_qa.normalize import normalize_text, tokens

# Query tokens → preferred source slugs (keeps LLM from mixing nearby topics).
TOPIC_SOURCE_BOOSTS: dict[str, dict[str, float]] = {
    "obra": {"reglamento-obras": 4.0},
    "obras": {"reglamento-obras": 4.0},
    "hormigon": {"reglamento-obras": 4.0},
    "hormigonado": {"reglamento-obras": 4.0},
    "volquete": {"reglamento-obras": 3.0},
    "pasto": {"reglamento-convivencia": 3.0},
    "cesped": {"reglamento-convivencia": 3.0},
    "jardin": {"reglamento-convivencia": 3.0},
    "jardineria": {"reglamento-convivencia": 3.0},
    "laguna": {"reglamento-convivencia": 3.5, "reglamento-laguna": 4.0},
    "lago": {"reglamento-convivencia": 3.5, "reglamento-laguna": 4.0},
    "nadar": {"reglamento-laguna": 4.0},
    "banarse": {"reglamento-laguna": 4.0},
    "club": {"club-house": 3.0},
    "sum": {"club-house": 4.0},
    "zoom": {"club-house": 4.0},
    "zum": {"club-house": 4.0},
    "residentapp": {"club-house": 3.0},
    "basura": {"operativo-residuos": 4.0, "reglamento-obras": 2.0},
    "basurero": {"operativo-residuos": 4.0},
    "residuos": {"operativo-residuos": 4.0, "reglamento-obras": 2.0},
    "reciclable": {"operativo-residuos": 4.0},
    "reciclables": {"operativo-residuos": 4.0},
    "mascota": {"reglamento-convivencia": 4.0},
    "mascotas": {"reglamento-convivencia": 4.0},
    "perro": {"reglamento-convivencia": 4.0},
    "perros": {"reglamento-convivencia": 4.0},
    "correa": {"reglamento-convivencia": 4.0},
    "estacionar": {"reglamento-convivencia": 3.5},
    "estacionamiento": {"reglamento-convivencia": 3.5},
    "velocidad": {"reglamento-convivencia": 3.5},
    "visita": {"reglamento-accesos": 3.5},
    "infraccion": {"reglamento-infracciones": 3.5},
    "multa": {"reglamento-infracciones": 3.5},
    "radar": {"reglamento-infracciones": 3.5},
}


@dataclass(frozen=True)
class FaqMatch:
    entry: FaqEntry
    score: float
    alias: str


def _score_alias(
    q_norm: str, q_tokens: set[str], a_norm: str, a_toks: frozenset[str]
) -> float:
    if not a_norm:
        return 0.0
    if q_norm == a_norm:
        return 1.0
    if a_norm in q_norm or q_norm in a_norm:
        return 0.90 + min(0.09, len(a_norm) / 250)
    if a_toks and a_toks <= q_tokens:
        return 0.88
    if a_toks and q_tokens:
        overlap = len(a_toks & q_tokens) / max(len(a_toks), 1)
        if overlap >= 0.7:
            return 0.75 + 0.15 * overlap
        if overlap >= 0.5 and len(a_toks & q_tokens) >= 2:
            return 0.65 + 0.1 * overlap
    return 0.0


def rank_faq(query: str, entries: list[FaqEntry], *, limit: int = 5) -> list[FaqMatch]:
    """Rank FAQ entries by best alias score (highest first)."""
    q_norm = normalize_text(query)
    if not q_norm:
        return []
    q_tokens = tokens(query)
    best_by_id: dict[str, FaqMatch] = {}

    for entry in entries:
        for alias, a_norm, a_toks in zip(
            entry.aliases, entry.alias_norm, entry.alias_tokens, strict=False
        ):
            score = _score_alias(q_norm, q_tokens, a_norm, a_toks)
            if score <= 0:
                continue
            prev = best_by_id.get(entry.id)
            if prev is None or score > prev.score:
                best_by_id[entry.id] = FaqMatch(
                    entry=entry, score=score, alias=alias
                )

    ranked = sorted(best_by_id.values(), key=lambda m: m.score, reverse=True)
    return ranked[:limit]


def score_faq(query: str, entries: list[FaqEntry]) -> FaqMatch | None:
    ranked = rank_faq(query, entries, limit=1)
    return ranked[0] if ranked else None


def retrieve_sources(
    query: str,
    docs: list[SourceDoc],
    *,
    limit: int = 3,
    max_chars_each: int = 3500,
) -> list[tuple[SourceDoc, str]]:
    """Pick source docs by token overlap + topic boosts; return truncated excerpts."""
    q_tokens = tokens(query)
    if not q_tokens or not docs:
        return []

    boosts: dict[str, float] = {}
    for tok in q_tokens:
        for slug, weight in TOPIC_SOURCE_BOOSTS.get(tok, {}).items():
            boosts[slug] = max(boosts.get(slug, 0.0), weight)

    scored: list[tuple[float, SourceDoc]] = []
    q_norm = normalize_text(query)
    for doc in docs:
        if not doc.body_tokens:
            continue
        overlap = len(q_tokens & doc.body_tokens)
        topic_boost = boosts.get(doc.slug, 0.0)
        if overlap == 0 and topic_boost <= 0:
            continue
        score = overlap / (1.0 + 0.002 * len(doc.body_tokens))
        score += topic_boost
        if len(q_norm) >= 6 and q_norm in doc.body_norm:
            score += 2.0
        title_toks = tokens(doc.title) | tokens(doc.slug.replace("-", " "))
        score += 0.4 * len(q_tokens & title_toks)
        scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    out: list[tuple[SourceDoc, str]] = []
    for _, doc in scored[:limit]:
        excerpt = _excerpt_around(doc.body, q_tokens, max_chars=max_chars_each)
        out.append((doc, excerpt))
    return out


def _excerpt_around(body: str, q_tokens: set[str], *, max_chars: int) -> str:
    if len(body) <= max_chars:
        return body
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    if not paragraphs:
        return body[:max_chars]
    best_i = 0
    best_hits = -1
    for i, para in enumerate(paragraphs):
        hits = len(tokens(para) & q_tokens)
        if hits > best_hits:
            best_hits = hits
            best_i = i
    chunk = paragraphs[best_i]
    left = best_i - 1
    right = best_i + 1
    while len(chunk) < max_chars and (left >= 0 or right < len(paragraphs)):
        if left >= 0:
            candidate = paragraphs[left] + "\n\n" + chunk
            if len(candidate) > max_chars and len(chunk) > max_chars // 3:
                break
            chunk = candidate
            left -= 1
        if right < len(paragraphs) and len(chunk) < max_chars:
            candidate = chunk + "\n\n" + paragraphs[right]
            if len(candidate) > max_chars and len(chunk) > max_chars // 3:
                break
            chunk = candidate
            right += 1
    if len(chunk) > max_chars:
        chunk = chunk[: max_chars - 20].rstrip() + "\n…"
    return chunk
