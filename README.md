# hoa-resident-qa

Portfolio project: **FAQ-first resident Q&A** for a *synthetic* HOA (“Costa del Lago”), with Markdown RAG fallback, deterministic regression evals, and optional [DeepEval](https://deepeval.com/) (GEval + Faithfulness).

> **Privacy:** All barrio content is fictional. No real residents, phones, emails, or developer branding. Demo contacts use `*.example` and `0800-555-0100`.

## Architecture

```text
question → FAQ matcher → (miss) retrieve MD sources → optional LLM
                ↓
     deterministic evals + DeepEval (LLM-as-judge)
```

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Unit tests
pytest tests -q

# Deterministic evals (no API key)
python evals/run_evals.py --no-judge

# DeepEval (needs OPENAI_API_KEY)
export OPENAI_API_KEY=sk-...
pytest evals/test_deepeval.py -q
```

Optional WhatsApp demo (Evolution API):

```bash
cp .env.example .env   # fill EVOLUTION_* 
hoa-whatsapp
```

## Eval philosophy

| Layer | What | When |
|-------|------|------|
| `must_include` / `debe_derivar` | Cheap, deterministic | Always / CI |
| DeepEval **GEval** | Custom Spanish rubric vs `expected` | With API key |
| DeepEval **Faithfulness** | Answer sticks to `retrieval_context` | With API key + context |

Adding a bad production answer: copy a case into `evals/cases.yaml`, watch it fail, fix FAQ/retrieval, re-run.

## Knowledge

- `knowledge/faq.yaml` — curated short answers + aliases  
- `knowledge/sources/*.md` — short synthetic reglamentos  

## License

MIT (code). Knowledge is synthetic demo content only.
