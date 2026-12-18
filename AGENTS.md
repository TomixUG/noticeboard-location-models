# Notes for coding agents

Read `README.md` first.

- `noticeboard_models.py` is a thin wrapper over `ner/model.py`
  (`LocationNerModel`) and `scripts/classifier_predict.py`. It finds weights in
  `models/<name>` or downloads them from Hugging Face.
- The only non-standard logic is NER windowing and decoding: `tokenize_document`
  in `ner/data.py`, and `decode_windows` and `LocationNerModel.predict` in
  `ner/model.py`. Training, validation and prediction share it. Changing it
  changes model output.
- Do not change the input text before NER (no stripping or normalizing). Offsets
  index the original string: UTF-16 in `ner/` and the HTTP API, Python indexes
  in `noticeboard_models.py`.
- The classifier tokenizer takes `(context, candidate)` in that order, with the
  context built by `context()`.
- Run commands from the repository root. Tests:
  `uv run python -m unittest discover -s tests` (add `REAL_MODELS=1` for the real weights).
