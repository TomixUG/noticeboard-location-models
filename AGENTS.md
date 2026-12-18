# Notes for coding agents

Everything is in `noticeboard_models.py`; read `README.md` for usage.

- `LocationNer.__call__` holds the only custom logic: overlapping windows,
  averaged logits, and BIO decoding over the whole text. Changing it changes the
  model's output. It matches the thesis implementation exactly.
- Do not change the input text before NER (no stripping or normalizing):
  `start`/`end` index the original string.
- The classifier tokenizer takes `(context, candidate)` in that order, with the
  context built by `context()`.
- Test with `uv run pytest` (downloads the models on first run).
