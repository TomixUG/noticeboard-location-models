# Noticeboard location models

Two models for Czech official notice boards (*úřední desky*), fine-tuned from
[RobeCzech](https://huggingface.co/ufal/robeczech-base) for a bachelor's thesis at FIT VUT:

- [**robeczech-location-ner**](https://huggingface.co/TomixUG/robeczech-location-ner) finds
  location mentions (addresses, streets, parcels, cadastral areas, towns) in the text.
- [**robeczech-location-classifier**](https://huggingface.co/TomixUG/robeczech-location-classifier)
  gives each mention one of 13 categories, based on the text around it.

This repository has the code to run, serve, train and evaluate both.

```
noticeboard_models.py      simple API + command line (start here)
server.py                  HTTP API
ner/                       NER windowing, decoding, data loading, metrics
scripts/                   training, evaluation and prediction scripts
tests/
models/                    optional local weights (otherwise downloaded from Hugging Face)
```

## Run

Needs [uv](https://docs.astral.sh/uv/). The models download from Hugging Face
on first use (~1 GB). To use your own weights, put them in
`models/robeczech-location-ner/` and `models/robeczech-location-classifier/`.

```sh
git clone https://github.com/TomixUG/noticeboard-location-models
cd noticeboard-location-models
uv run noticeboard_models.py notice.txt
```

Or pipe text in: `pdftotext notice.pdf - | uv run noticeboard_models.py`

Output:

```json
[
  {
    "text": "Radniční 1/2, 434 69 Most",
    "start": 35,
    "end": 60,
    "category": "PUBLIC_AUTHORITY",
    "confidence": 0.998
  }
]
```

From Python:

```python
from noticeboard_models import LocationNer, LocationClassifier, analyze, context

ner = LocationNer()
classifier = LocationClassifier()

locations = ner(text)                         # [{"text", "start", "end"}]
classifier("Radniční 1/2", context(text, 35, 47))   # ("PUBLIC_AUTHORITY", 0.99)
analyze(text, ner, classifier)                # both steps
```

`start`/`end` index the Python string: `text[start:end] == location["text"]`.
`LocationNer("path/to/dir")` and `LocationClassifier("path/to/dir")` load other weights.

## HTTP API

```sh
uv run python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

```sh
curl http://127.0.0.1:8000/ner-locations -H 'Content-Type: application/json' \
  -d '{"text":"Jednání v Mostě."}'
# {"candidates":[{"label":"LOCATION","text":"Mostě","start":10,"end":15}]}

curl http://127.0.0.1:8000/classify -H 'Content-Type: application/json' \
  -d '{"candidate":"Radniční 1/2","context":"Městský úřad Most, Radniční 1/2, oznamuje"}'
# {"predicted_label":"PUBLIC_AUTHORITY","confidence":0.998,"all_scores":{...}}
```

The HTTP API returns offsets in **UTF-16 units** (JavaScript string indexes), for
the thesis web application. They differ from Python offsets only after emoji or
other characters outside the BMP. A model that cannot be loaded returns 503.
Interactive docs are at `/docs`.

## How it works

**NER.** The model tags tokens with `O`, `B-LOCATION` and `I-LOCATION`. It
reads at most 512 tokens, but notices are often much longer. `ner/model.py`
splits the text into 512-token windows that overlap by `stride` tokens (265, from
the model's `ner_config.json`), averages the logits where windows overlap, and
decodes BIO once over the whole text. So an address crossing a window border
stays whole. The standard Hugging Face `pipeline` would cut long texts off instead.

**Classifier.** Its input is the pair (context, mention). The context is the
mention plus about 150 characters on each side, extended to whole words and
otherwise unchanged. `context()` builds it the same way the training data was made.

| Category | Meaning |
|---|---|
| `PUBLIC_AUTHORITY` | Address of an office or institution (úřad, magistrát, soud…) |
| `ORGANIZATION_OR_BUSINESS_ADDRESS` | Seat of a company, association or organization |
| `PRIVATE_RESIDENCE` | A private person's residence |
| `PROPERTY_TRANSACTIONS` | Sale, lease, exchange or auction of property |
| `CONSTRUCTION_AND_PERMITS` | Buildings and building proceedings |
| `SPATIAL_PLANNING` | Land-use plans and their changes |
| `TRANSPORT_AND_PARKING` | Traffic measures, road closures, parking |
| `UTILITIES_AND_OUTAGES` | Power, water, gas or heat outages |
| `ENVIRONMENT_AND_NATURE` | Tree felling, nature protection, waste |
| `EDUCATION_AND_PUBLIC_FACILITIES` | Schools, surgeries, hospitals, shelters |
| `PUBLIC_SPACE_AND_LOCAL_RULES` | Municipal ordinances, markets, public space |
| `OTHER_LOCATION` | Any other real place (meeting venue, addressees, neighbouring parcels) |
| `NOT_A_LOCATION` | Not a usable place (names, dates, a town in an office's name…) |

## Training the NER

Training data is a ZIP exported by the thesis system (the export tool is not in
this repository). It has `manifest.json` and full-document `train.jsonl`,
`val.jsonl` and `test.jsonl`. One document looks like:

```json
{
  "document_id": "...",
  "notice_id": "...",
  "text": "Jednání v Mostě.",
  "mentions": [{ "text": "Mostě", "start": 10, "end": 15 }]
}
```

Offsets count UTF-16 units. The loader (`ner/data.py`) validates quotations,
manifest counts and that no notice is in two splits.

```sh
uv run python -m scripts.ner_train --data ner-v1.zip --output-dir runs/ner-1
# Resume the same experiment:
uv run python -m scripts.ner_train --data ner-v1.zip --output-dir runs/ner-1 \
  --resume-from-checkpoint runs/ner-1/checkpoint-100
```

Defaults are 5 epochs, batch size 4, gradient accumulation 4, learning rate
`2e-5`, weight decay `0.01` and seed 42. Other options: `--model`, `--epochs`,
`--batch-size`, `--gradient-accumulation`, `--lr`, `--max-length`, `--stride`,
`--seed`. The best checkpoint is chosen by **validation document-level
exact-span F1**; the test split is evaluated only at the end. Full training
needs a GPU (e.g. Colab: install `ner/requirements-colab.txt`). CPU is enough
for smoke tests.

Details:
- Long documents use 512-token windows with overlap. Gold entities cut by a
  window are masked from that window's loss.
- When an annotation ends inside a token (e.g. `Most` inside `Mostu`), the
  training target covers the whole token. Evaluation still uses the original spans.
- Mentions that would share a token after alignment are masked and logged.

## Evaluating the NER

```sh
uv run python -m scripts.ner_evaluate --data ner-v1.zip \
  --model models/robeczech-location-ner --out results/ner-v1.json
```

The default split is `test`; `--split val` evaluates validation. Metrics are
document-level TP/FP/FN, precision, recall and F1 for exact and partial spans
(`ner/metrics.py`). The command refuses to overwrite reports.

## Training the classifier

Input is JSONL, one candidate per line:

```json
{"document_id": "...", "candidate": "Radniční 1/2", "context": "...", "label": "PUBLIC_AUTHORITY", "notice_name": "..."}
```

```sh
# Pre-split files:
uv run python -m scripts.classifier_train --train train.jsonl --val val.jsonl --test test.jsonl
# One file, split 80/10/10 per candidate (stratified by label):
uv run python -m scripts.classifier_train --data classifier.jsonl
```

With `--data`, candidates from the same notice can end up in different splits,
so test scores can be optimistic. Prefer pre-split files that are split by notice.

Options include `--epochs` (3), `--batch-size` (4), `--lr` (2e-5),
`--weight-decay` (0.01), `--seed` (42) and `--use-notice-name` (prefix the
context with the notice title; the published model does not use it).
Run with `--help` for all of them.

## Tests

```sh
uv run python -m unittest discover -s tests -v
REAL_MODELS=1 uv run python -m unittest discover -s tests -v   # also test the real weights
```

The NER tests build a tiny tokenizer and model, train on synthetic documents on
CPU, then save, reload and evaluate. They need no downloads.

## License

The model weights are CC BY-NC-SA 4.0, inherited from RobeCzech.
