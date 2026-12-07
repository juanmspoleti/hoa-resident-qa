# Evals — Costa del Lago

```bash
# Deterministic
python evals/run_evals.py --no-judge

# DeepEval (OPENAI_API_KEY)
pytest evals/test_deepeval.py -q
```

`cases.yaml` holds golden questions. Outputs `report.md` / `results.json` are gitignored.
