"""DeepEval suite (optional). Skip if deepeval / OPENAI_API_KEY missing."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import yaml

EVAL_DIR = Path(__file__).resolve().parent
REPO = EVAL_DIR.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(EVAL_DIR))

deepeval = pytest.importorskip("deepeval")
from deepeval import assert_test  # noqa: E402
from deepeval.metrics import FaithfulnessMetric, GEval  # noqa: E402
from deepeval.test_case import LLMTestCase, LLMTestCaseParams  # noqa: E402

from bot_adapter import ask_bot_hoa  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (os.environ.get("OPENAI_API_KEY") or "").strip(),
    reason="OPENAI_API_KEY required for DeepEval judge",
)


def _casos() -> list[dict]:
    data = yaml.safe_load((EVAL_DIR / "cases.yaml").read_text(encoding="utf-8"))
    return list(data.get("casos") or [])


@pytest.fixture(scope="module")
def geval_metric() -> GEval:
    return GEval(
        name="BarrioFidelity",
        criteria=(
            "La respuesta debe ser fiel a expected. No inventar horarios, montos, "
            "teléfonos ni normas. Si debe_derivar es true, debe admitir que no sabe "
            "o derivar a la administración. Tono breve de WhatsApp en español."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=0.6,
    )


@pytest.mark.parametrize("caso", _casos(), ids=lambda c: c["id"])
def test_deepeval_case(caso: dict, geval_metric: GEval) -> None:
    out = ask_bot_hoa(caso["pregunta"])
    ctx = out.get("retrieval_context") or []
    test_case = LLMTestCase(
        input=caso["pregunta"],
        actual_output=out["respuesta"],
        expected_output=str(caso.get("expected") or ""),
        retrieval_context=ctx if ctx else None,
    )
    metrics = [geval_metric]
    if ctx:
        metrics.append(FaithfulnessMetric(threshold=0.5))
    assert_test(test_case, metrics)
