# Noticeboard location models

Two models for Czech official notice boards (*úřední desky*), fine-tuned from
[RobeCzech](https://huggingface.co/ufal/robeczech-base) for a bachelor's thesis at FIT VUT:

- [**robeczech-location-ner**](https://huggingface.co/TomixUG/robeczech-location-ner) finds
  location mentions (addresses, streets, parcels, cadastral areas, towns) in the text.
- [**robeczech-location-classifier**](https://huggingface.co/TomixUG/robeczech-location-classifier)
  gives each mention one of 13 categories, based on the text around it.

All the code is in [`noticeboard_models.py`](noticeboard_models.py).

## Run

Needs [uv](https://docs.astral.sh/uv/). The models download on first run (~1 GB).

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

To use local model directories, pass the path: `LocationNer("path/to/model")`.

## How it works

**NER.** The model reads at most 512 tokens, but notices are often much longer.
`LocationNer` splits the text into overlapping 512-token windows (overlap from
`ner_config.json`), averages the predictions where windows overlap, and joins
`B-LOCATION`/`I-LOCATION` tokens over the whole text. The standard Hugging Face
`pipeline` would cut long texts off instead.

**Classifier.** Its input is the pair (context, mention). The context is the
mention plus about 150 characters on each side, extended to whole words. That
is what `context()` builds, and it matches how the training data was made.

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

## Tests

```sh
uv run pytest
```

## License

The model weights are CC BY-NC-SA 4.0, inherited from RobeCzech.
