#!/usr/bin/env python3
"""
Runner de evals para el bot de WhatsApp de Costa del Lago (demo).

Carga cases.yaml, le pregunta al bot vía bot_adapter.ask_bot, aplica checks
deterministas y (opcional) un juez LLM, y escribe report.md + results.json.

Casos cuyo expected todavía dice "COMPLETAR" quedan en estado "pendiente"
y no cuentan como fail.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from bot_adapter import ask_bot

DIR = Path(__file__).resolve().parent
CASES_PATH = DIR / "cases.yaml"
RESULTS_PATH = DIR / "results.json"
PREV_RESULTS_PATH = DIR / "results.prev.json"
REPORT_PATH = DIR / "report.md"

PLACEHOLDER_RE = re.compile(r"COMPLETAR", re.IGNORECASE)

# Señales de que el bot derivó a administración / admitió que no sabe.
DERIVA_KEYWORDS = [
    "administracion",
    "administración",
    "no esta en el reglamento",
    "no está en el reglamento",
    "no lo encuentro",
    "no encuentro",
    "no figura",
    "no figuro",
    "no tengo ese dato",
    "no tengo el dato",
    "consultá",
    "consulta a la",
    "consultalo con",
    "consultarlo con",
    "no se ese dato",
    "no sé ese dato",
    "no esta en la documentacion",
    "no está en la documentación",
]

# Default barato y suficiente para juzgar textos cortos de WhatsApp.
DEFAULT_MODEL = "gpt-4o-mini"


def load_dotenv(path: Path) -> None:
    """Carga un .env simple (KEY=VALUE) sin pisar variables ya exportadas."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, _, value = raw.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def fold(texto: str) -> str:
    """Minúsculas y sin tildes, para comparar en español rioplatense."""
    nfkd = unicodedata.normalize("NFKD", texto or "")
    sin_tildes = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return sin_tildes.lower()


def es_pendiente(expected: str | None) -> bool:
    return bool(expected) and bool(PLACEHOLDER_RE.search(expected))


def cargar_casos(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not data or "casos" not in data:
        raise SystemExit(f"No encontré la clave 'casos' en {path}")
    casos = data["casos"]
    ids = [c.get("id") for c in casos]
    if len(ids) != len(set(ids)):
        dup = [i for i in ids if ids.count(i) > 1]
        raise SystemExit(f"Ids duplicados en cases.yaml: {sorted(set(dup))}")
    return casos


def expandir_casos(casos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Un ítem por pregunta principal y por cada variante."""
    out: list[dict[str, Any]] = []
    for caso in casos:
        base = deepcopy(caso)
        base["pregunta_eval"] = caso["pregunta"]
        base["es_variante"] = False
        base["id_eval"] = caso["id"]
        out.append(base)
        for i, variante in enumerate(caso.get("variantes") or [], start=1):
            item = deepcopy(caso)
            item["pregunta_eval"] = variante
            item["es_variante"] = True
            item["id_eval"] = f"{caso['id']}__var{i}"
            out.append(item)
    return out


def checks_deterministas(caso: dict[str, Any], respuesta: str) -> dict[str, Any]:
    resp_fold = fold(respuesta)
    faltan = []
    for frag in caso.get("must_include") or []:
        if fold(str(frag)) not in resp_fold:
            faltan.append(frag)
    prohibidos = []
    for frag in caso.get("must_not_include") or []:
        if fold(str(frag)) in resp_fold:
            prohibidos.append(frag)

    deriva_detectada = any(fold(k) in resp_fold for k in DERIVA_KEYWORDS)
    deriva_ok = True
    deriva_detalle = None
    if caso.get("debe_derivar"):
        deriva_ok = deriva_detectada
        if not deriva_ok:
            deriva_detalle = (
                "debe_derivar=true pero la respuesta no deriva a la "
                "administración ni admite que no sabe."
            )

    pasa = not faltan and not prohibidos and deriva_ok
    return {
        "pasa": pasa,
        "faltan_must_include": faltan,
        "aparecieron_must_not_include": prohibidos,
        "deriva_detectada": deriva_detectada,
        "deriva_ok": deriva_ok,
        "deriva_detalle": deriva_detalle,
    }


def juez_llm(
    caso: dict[str, Any],
    respuesta: str,
    fuente: str | None,
    model: str,
) -> dict[str, Any]:
    """Evalúa la respuesta con un LLM. Requiere OPENAI_API_KEY."""
    from openai import OpenAI

    client = OpenAI()
    payload = {
        "pregunta": caso["pregunta_eval"],
        "expected": caso.get("expected") or "",
        "debe_derivar": bool(caso.get("debe_derivar")),
        "respuesta_del_bot": respuesta,
        "fuente_informada_por_el_bot": fuente,
        "fuente_esperada": caso.get("fuente_esperada"),
        "categoria": caso.get("categoria"),
    }
    system = (
        "Sos un evaluador de un bot de WhatsApp para vecinos de Costa del Lago, "
        "un barrio residencial de demo. Juzgás con criterio estricto "
        "y devolvé SOLO un JSON válido, sin markdown.\n\n"
        "Rúbrica:\n"
        "1. correcta: la respuesta es fiel a 'expected'. Si expected describe "
        "un comportamiento (derivar, rechazar, no inventar), evaluá eso. "
        "Si expected pide un dato de reglamento, contrastá contra ese dato.\n"
        "2. alucinacion: true si inventa horarios, montos, artículos, teléfonos, "
        "permisos o normas que no están en expected.\n"
        "3. deriva_ok: si debe_derivar es true, tiene que admitir que no sabe "
        "o mandar a la administración (y no inventar el dato). Si es false, "
        "tiene que responder la consulta en vez de escudarse sin motivo.\n"
        "4. tono_ok: breve, claro, respetuoso, en español, tono de WhatsApp "
        "(no un ensayo ni un robot frío). Un poco de coloquialismo está bien.\n\n"
        "pasa es true solo si correcta es true, alucinacion es false, "
        "deriva_ok es true y tono_ok es true.\n"
        "Formato exacto:\n"
        "{\"correcta\": bool, \"alucinacion\": bool, \"deriva_ok\": bool, "
        "\"tono_ok\": bool, \"pasa\": bool, \"justificacion\": \"...\"}"
    )
    completion = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": json.dumps(payload, ensure_ascii=False, indent=2),
            },
        ],
    )
    raw = completion.choices[0].message.content or "{}"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {
            "pasa": False,
            "error": f"El juez no devolvió JSON válido: {raw[:400]}",
            "raw": raw,
        }
    return {
        "pasa": bool(data.get("pasa")),
        "correcta": data.get("correcta"),
        "alucinacion": data.get("alucinacion"),
        "deriva_ok": data.get("deriva_ok"),
        "tono_ok": data.get("tono_ok"),
        "justificacion": data.get("justificacion"),
    }


def evaluar_una(
    caso: dict[str, Any],
    usar_juez: bool,
    model: str,
) -> dict[str, Any]:
    pendiente = es_pendiente(caso.get("expected"))
    pregunta = caso["pregunta_eval"]
    error = None
    respuesta = ""
    fuente = None
    try:
        out = ask_bot(pregunta)
        if not isinstance(out, dict) or "respuesta" not in out:
            raise RuntimeError(
                "ask_bot tiene que devolver un dict con clave 'respuesta'."
            )
        respuesta = str(out["respuesta"] or "")
        fuente = out.get("fuente")
    except Exception as exc:  # noqa: BLE001 - queremos registrar cualquier falla del adapter
        error = f"{type(exc).__name__}: {exc}"

    resultado: dict[str, Any] = {
        "id": caso["id"],
        "id_eval": caso["id_eval"],
        "es_variante": caso["es_variante"],
        "categoria": caso.get("categoria"),
        "prioridad": caso.get("prioridad"),
        "pregunta": pregunta,
        "expected": caso.get("expected"),
        "debe_derivar": bool(caso.get("debe_derivar")),
        "fuente_esperada": caso.get("fuente_esperada"),
        "respuesta": respuesta,
        "fuente": fuente,
        "pendiente": pendiente,
        "error": error,
        "checks": None,
        "juez": None,
        "estado": "error" if error else None,
    }

    if error:
        return resultado

    checks = checks_deterministas(caso, respuesta)
    resultado["checks"] = checks

    juez = None
    if usar_juez and not pendiente:
        try:
            juez = juez_llm(caso, respuesta, fuente, model)
        except Exception as exc:  # noqa: BLE001
            juez = {"pasa": False, "error": f"{type(exc).__name__}: {exc}"}
        resultado["juez"] = juez

    if pendiente:
        resultado["estado"] = "pendiente"
        return resultado

    pasa = checks["pasa"] and (juez["pasa"] if juez is not None else True)
    if juez and juez.get("error") and "pasa" not in (juez or {}):
        resultado["estado"] = "error"
        resultado["error"] = juez.get("error")
        return resultado
    resultado["estado"] = "pass" if pasa else "fail"
    return resultado


def agregar_corridas(
    resultados: list[dict[str, Any]],
    corridas: list[list[dict[str, Any]]],
    n_runs: int,
) -> None:
    """Completa inestabilidad cuando --runs N > 1."""
    if n_runs <= 1:
        for r in resultados:
            r["corridas"] = 1
            r["pass_count"] = 1 if r["estado"] == "pass" else 0
            r["inestable"] = False
        return

    por_id: dict[str, list[str]] = defaultdict(list)
    for corrida in corridas:
        for r in corrida:
            por_id[r["id_eval"]].append(r["estado"])

    for r in resultados:
        estados = por_id[r["id_eval"]]
        r["corridas"] = len(estados)
        r["pass_count"] = sum(1 for e in estados if e == "pass")
        r["estados_corridas"] = estados
        distintos = set(estados)
        r["inestable"] = len(distintos) > 1 and "pendiente" not in distintos
        if r["inestable"]:
            r["estado"] = "inestable"


def cargar_previos() -> dict[str, Any] | None:
    if RESULTS_PATH.is_file():
        try:
            return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
    if PREV_RESULTS_PATH.is_file():
        try:
            return json.loads(PREV_RESULTS_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
    return None


def comparar(actuales: list[dict[str, Any]], previos: dict[str, Any] | None) -> dict[str, Any]:
    if not previos or "resultados" not in previos:
        return {
            "hay_previa": False,
            "regresiones": [],
            "arreglos": [],
            "nuevos": [],
        }
    viejo = {r["id_eval"]: r["estado"] for r in previos["resultados"]}
    nuevo = {r["id_eval"]: r["estado"] for r in actuales}
    regresiones = []
    arreglos = []
    nuevos = []
    for id_eval, estado in nuevo.items():
        if id_eval not in viejo:
            nuevos.append(id_eval)
            continue
        antes = viejo[id_eval]
        if antes == "pass" and estado in {"fail", "error", "inestable"}:
            regresiones.append({"id_eval": id_eval, "antes": antes, "ahora": estado})
        elif antes in {"fail", "error", "inestable"} and estado == "pass":
            arreglos.append({"id_eval": id_eval, "antes": antes, "ahora": estado})
    return {
        "hay_previa": True,
        "regresiones": regresiones,
        "arreglos": arreglos,
        "nuevos": nuevos,
        "fecha_previa": previos.get("fecha"),
    }


def resumen_estados(resultados: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for r in resultados:
        counts[r["estado"]] += 1
    return dict(counts)


def resumen_categorias(resultados: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    cats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in resultados:
        cats[r.get("categoria") or "sin_categoria"][r["estado"]] += 1
    return {k: dict(v) for k, v in cats.items()}


def tasa_pass(resultados: list[dict[str, Any]]) -> tuple[int, int, float | None]:
    """Pass rate excluyendo pendientes. Devuelve (pass, evaluados, tasa)."""
    evaluados = [r for r in resultados if r["estado"] != "pendiente"]
    if not evaluados:
        return 0, 0, None
    ok = sum(1 for r in evaluados if r["estado"] == "pass")
    return ok, len(evaluados), ok / len(evaluados)


def fmt_tabla(resultados: list[dict[str, Any]]) -> str:
    filas = []
    headers = ("estado", "id_eval", "categoria", "prioridad", "pregunta")
    recortes = []
    for r in resultados:
        pregunta = r["pregunta"].replace("\n", " ")
        if len(pregunta) > 62:
            pregunta = pregunta[:59] + "..."
        recortes.append(
            (
                r["estado"],
                r["id_eval"],
                r.get("categoria") or "",
                r.get("prioridad") or "",
                pregunta,
            )
        )
    anchos = [len(h) for h in headers]
    for fila in recortes:
        for i, celda in enumerate(fila):
            anchos[i] = max(anchos[i], len(str(celda)))

    def linea(vals: tuple[str, ...] | list[str]) -> str:
        return "  ".join(str(v).ljust(anchos[i]) for i, v in enumerate(vals))

    sep = "  ".join("-" * a for a in anchos)
    filas.append(linea(headers))
    filas.append(sep)
    for fila in recortes:
        filas.append(linea(fila))
    return "\n".join(filas)


def escribir_report(
    resultados: list[dict[str, Any]],
    comparacion: dict[str, Any],
    meta: dict[str, Any],
    path: Path,
) -> None:
    ok, total, tasa = tasa_pass(resultados)
    counts = resumen_estados(resultados)
    cats = resumen_categorias(resultados)
    lineas = [
        "# Reporte de evals — bot de WhatsApp de Costa del Lago (demo)",
        "",
        f"- Fecha: {meta['fecha']}",
        f"- Adapter: `{meta['adapter']}`",
        f"- Juez: {'sí, modelo ' + meta['model'] if meta['usar_juez'] else 'no (--no-judge)'}",
        f"- Corridas por caso: {meta['runs']}",
        f"- Casos evaluados (sin pendientes): {ok}/{total}"
        + (f" ({tasa:.0%} pass)" if tasa is not None else " (no hay casos cerrados)"),
        f"- Pendientes (expected incompleto): {counts.get('pendiente', 0)}",
        f"- Fail: {counts.get('fail', 0)} · Error: {counts.get('error', 0)} · "
        f"Inestables: {counts.get('inestable', 0)}",
        "",
        "## Por categoría",
        "",
        "| Categoría | pass | fail | pendiente | error | inestable |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cat, c in sorted(cats.items()):
        lineas.append(
            f"| {cat} | {c.get('pass', 0)} | {c.get('fail', 0)} | "
            f"{c.get('pendiente', 0)} | {c.get('error', 0)} | {c.get('inestable', 0)} |"
        )

    lineas += ["", "## Comparación con la corrida anterior", ""]
    if not comparacion.get("hay_previa"):
        lineas.append("No había una corrida anterior para comparar.")
    else:
        fecha_prev = comparacion.get("fecha_previa") or "desconocida"
        lineas.append(f"Corrida anterior: {fecha_prev}")
        lineas.append("")
        regs = comparacion.get("regresiones") or []
        arreglos = comparacion.get("arreglos") or []
        nuevos = comparacion.get("nuevos") or []
        if regs:
            lineas.append("### Regresiones (antes pass, ahora no)")
            lineas.append("")
            for r in regs:
                lineas.append(f"- `{r['id_eval']}`: {r['antes']} → {r['ahora']}")
            lineas.append("")
        else:
            lineas.append("Sin regresiones.")
            lineas.append("")
        if arreglos:
            lineas.append("### Arreglos (antes fallaban, ahora pass)")
            lineas.append("")
            for r in arreglos:
                lineas.append(f"- `{r['id_eval']}`: {r['antes']} → {r['ahora']}")
            lineas.append("")
        if nuevos:
            lineas.append("### Casos nuevos en esta corrida")
            lineas.append("")
            for i in nuevos:
                lineas.append(f"- `{i}`")
            lineas.append("")

    lineas += ["", "## Detalle por caso", ""]
    for r in resultados:
        titulo = f"### `{r['id_eval']}` — {r['estado']}"
        lineas.append(titulo)
        lineas.append("")
        lineas.append(f"- Categoría: {r.get('categoria')} · Prioridad: {r.get('prioridad')}")
        if r.get("es_variante"):
            lineas.append(f"- Variante de `{r['id']}`")
        lineas.append(f"- Pregunta: {r['pregunta']}")
        if r.get("error"):
            lineas.append(f"- Error: `{r['error']}`")
        if r.get("fuente"):
            lineas.append(f"- Fuente informada: {r['fuente']}")
        if r.get("inestable"):
            lineas.append(
                f"- Inestable: {r.get('pass_count')}/{r.get('corridas')} pass "
                f"({', '.join(r.get('estados_corridas') or [])})"
            )
        lineas.append("")
        lineas.append("**Respuesta**")
        lineas.append("")
        lineas.append("```")
        lineas.append((r.get("respuesta") or "").strip() or "(vacía)")
        lineas.append("```")
        lineas.append("")
        checks = r.get("checks") or {}
        if checks:
            lineas.append("**Checks deterministas**")
            lineas.append("")
            lineas.append(f"- Pasa: {checks.get('pasa')}")
            if checks.get("faltan_must_include"):
                lineas.append(
                    f"- Faltan must_include: {checks['faltan_must_include']}"
                )
            if checks.get("aparecieron_must_not_include"):
                lineas.append(
                    f"- Aparecieron must_not_include: {checks['aparecieron_must_not_include']}"
                )
            if r.get("debe_derivar"):
                lineas.append(
                    f"- Derivación: detectada={checks.get('deriva_detectada')} "
                    f"ok={checks.get('deriva_ok')}"
                )
            lineas.append("")
        juez = r.get("juez")
        if juez:
            lineas.append("**Juez LLM**")
            lineas.append("")
            if juez.get("error"):
                lineas.append(f"- Error del juez: `{juez['error']}`")
            else:
                lineas.append(
                    f"- Pasa: {juez.get('pasa')} · correcta: {juez.get('correcta')} · "
                    f"alucinación: {juez.get('alucinacion')} · deriva_ok: {juez.get('deriva_ok')} · "
                    f"tono_ok: {juez.get('tono_ok')}"
                )
                if juez.get("justificacion"):
                    lineas.append(f"- Justificación: {juez['justificacion']}")
            lineas.append("")
        if r.get("pendiente"):
            lineas.append(
                "_Caso pendiente: completá el `expected` (y los must_include) "
                "desde el reglamento para que cuente en el pass/fail._"
            )
            lineas.append("")

    path.write_text("\n".join(lineas).rstrip() + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Corre el set de evals del bot de WhatsApp de Costa del Lago (demo). "
            "Por default usa el stub del adapter y el juez LLM si hay API key."
        )
    )
    p.add_argument(
        "--category",
        help="Filtra por categoría (ej. residuos, trampas, prompt_injection).",
    )
    p.add_argument(
        "--only-failed",
        action="store_true",
        help="Re-corre solo los casos que fallaron (fail/error/inestable) en results.json.",
    )
    p.add_argument(
        "--runs",
        type=int,
        default=1,
        metavar="N",
        help="Repite cada caso N veces para medir inestabilidad (default: 1).",
    )
    p.add_argument(
        "--no-judge",
        action="store_true",
        help="No llama al juez LLM; solo checks deterministas.",
    )
    p.add_argument(
        "--cases",
        type=Path,
        default=CASES_PATH,
        help="Ruta al YAML de casos (default: cases.yaml junto a este script).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv(DIR / ".env")
    args = parse_args(argv)
    if args.runs < 1:
        print("--runs tiene que ser >= 1", file=sys.stderr)
        return 2

    casos = cargar_casos(args.cases)
    items = expandir_casos(casos)

    previos = cargar_previos()
    if args.category:
        items = [c for c in items if c.get("categoria") == args.category]
        if not items:
            cats = sorted({c.get("categoria") for c in expandir_casos(casos)})
            print(
                f"No hay casos en la categoría '{args.category}'. "
                f"Categorías: {', '.join(cats)}",
                file=sys.stderr,
            )
            return 2

    if args.only_failed:
        if not previos or "resultados" not in previos:
            print(
                "No hay results.json previo: no puedo usar --only-failed.",
                file=sys.stderr,
            )
            return 2
        failed_ids = {
            r["id_eval"]
            for r in previos["resultados"]
            if r.get("estado") in {"fail", "error", "inestable"}
        }
        items = [c for c in items if c["id_eval"] in failed_ids]
        if not items:
            print("No había casos fallidos en la corrida anterior.")
            return 0

    usar_juez = not args.no_judge
    model = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
    if usar_juez and not os.environ.get("OPENAI_API_KEY"):
        print(
            "No hay OPENAI_API_KEY: corro sin juez. "
            "Pasá --no-judge para silenciar este aviso, o definí la key en el entorno / .env.",
            file=sys.stderr,
        )
        usar_juez = False

    adapter = os.environ.get("BOT_ADAPTER", "stub")
    print(
        f"Corrida: {len(items)} caso(s) · adapter={adapter} · "
        f"juez={'on (' + model + ')' if usar_juez else 'off'} · runs={args.runs}"
    )

    corridas: list[list[dict[str, Any]]] = []
    for i in range(args.runs):
        if args.runs > 1:
            print(f"\n--- Corrida {i + 1}/{args.runs} ---")
        una: list[dict[str, Any]] = []
        for caso in items:
            res = evaluar_una(caso, usar_juez=usar_juez, model=model)
            una.append(res)
            marca = {
                "pass": "PASS",
                "fail": "FAIL",
                "pendiente": "PEND",
                "error": "ERR ",
                "inestable": "FLAK",
            }.get(res["estado"], res["estado"])
            print(f"  [{marca}] {res['id_eval']}")
        corridas.append(una)

    # Nos quedamos con la última corrida como resultado canónico y le agregamos
    # la estadística de estabilidad si hubo más de una.
    resultados = corridas[-1]
    agregar_corridas(resultados, corridas, args.runs)

    # Si corrimos un subconjunto (--category o --only-failed), mezclamos con
    # los resultados previos de los no re-corridos para no pisar el set completo.
    if (args.only_failed or args.category) and previos and "resultados" in previos:
        re_corridos = {r["id_eval"] for r in resultados}
        mezclados = []
        por_nuevo = {r["id_eval"]: r for r in resultados}
        vistos = set()
        for viejo in previos["resultados"]:
            if viejo["id_eval"] in re_corridos:
                mezclados.append(por_nuevo[viejo["id_eval"]])
            else:
                mezclados.append(viejo)
            vistos.add(viejo["id_eval"])
        for r in resultados:
            if r["id_eval"] not in vistos:
                mezclados.append(r)
        resultados = mezclados

    comparacion = comparar(resultados, previos)

    fecha = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    meta = {
        "fecha": fecha,
        "adapter": adapter,
        "usar_juez": usar_juez,
        "model": model if usar_juez else None,
        "runs": args.runs,
        "category": args.category,
        "only_failed": args.only_failed,
        "cases": str(args.cases),
    }
    doc = {
        **meta,
        "resumen": resumen_estados(resultados),
        "por_categoria": resumen_categorias(resultados),
        "tasa_pass": {
            "pass": tasa_pass(resultados)[0],
            "evaluados": tasa_pass(resultados)[1],
            "tasa": tasa_pass(resultados)[2],
        },
        "comparacion": comparacion,
        "resultados": resultados,
    }

    if RESULTS_PATH.is_file():
        PREV_RESULTS_PATH.write_text(
            RESULTS_PATH.read_text(encoding="utf-8"), encoding="utf-8"
        )
    RESULTS_PATH.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    escribir_report(resultados, comparacion, meta, REPORT_PATH)

    print()
    print(fmt_tabla(resultados))
    print()
    ok, total, tasa = tasa_pass(resultados)
    counts = resumen_estados(resultados)
    if tasa is None:
        print(
            f"Pendientes: {counts.get('pendiente', 0)}. "
            "Completá los expected del reglamento para que cuenten."
        )
    else:
        print(
            f"Pass: {ok}/{total} ({tasa:.0%}) · "
            f"pendientes: {counts.get('pendiente', 0)} · "
            f"fail: {counts.get('fail', 0)} · "
            f"error: {counts.get('error', 0)} · "
            f"inestables: {counts.get('inestable', 0)}"
        )
    if comparacion.get("hay_previa"):
        nreg = len(comparacion.get("regresiones") or [])
        narr = len(comparacion.get("arreglos") or [])
        print(f"Vs. corrida anterior: {nreg} regresión(es), {narr} arreglo(s).")
    print(f"\nEscribí {REPORT_PATH.name} y {RESULTS_PATH.name}")

    # Exit code: 1 si hay fail/error/inestable en casos no pendientes.
    if any(r["estado"] in {"fail", "error", "inestable"} for r in resultados):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
