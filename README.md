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

**NER.** Finds location mentions in the text. Notices of any length work: long
texts are not cut off, as they would be with the standard Hugging Face `pipeline`.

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

## License

The model weights are CC BY-NC-SA 4.0, inherited from RobeCzech.
