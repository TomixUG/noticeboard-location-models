"""Simple API for the location NER and the location classifier.

    from noticeboard_models import LocationNer, LocationClassifier, analyze, context

    ner = LocationNer()
    classifier = LocationClassifier()
    locations = ner(text)                               # [{"text", "start", "end"}]
    classifier("Radniční 1/2", context(text, 35, 47))   # ("PUBLIC_AUTHORITY", 0.99)
    analyze(text, ner, classifier)                      # both steps

Or from the command line:

    uv run noticeboard_models.py notice.txt
    pdftotext notice.pdf - | uv run noticeboard_models.py
"""

import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from ner.data import utf16_boundaries
from ner.model import LocationNerModel
from scripts.classifier_predict import LocationClassifier as _ClassifierModel

ROOT = Path(__file__).resolve().parent
NER_MODEL = "TomixUG/robeczech-location-ner"
CLASSIFIER_MODEL = "TomixUG/robeczech-location-classifier"


def model_dir(name):
    """A model directory: `name` itself, models/<model name>, or a Hugging Face download."""
    if Path(name).is_dir():
        return Path(name)
    local = ROOT / "models" / Path(name).name
    if local.is_dir():
        return local
    return Path(snapshot_download(name))


class LocationNer:
    """Finds location mentions in text of any length (see ner/model.py)."""

    def __init__(self, name=NER_MODEL):
        self.model = LocationNerModel(model_dir(name))

    def __call__(self, text):
        """Return [{"text", "start", "end"}], where text[start:end] is the location."""
        # The model returns UTF-16 offsets (for the web app); convert to Python ones.
        index = {offset: i for i, offset in enumerate(utf16_boundaries(text))}
        return [
            {"text": c["text"], "start": index[c["start"]], "end": index[c["end"]]}
            for c in self.model.predict(text)
        ]


class LocationClassifier:
    """Classifies a location mention given the text around it."""

    def __init__(self, name=CLASSIFIER_MODEL):
        self.model = _ClassifierModel(str(model_dir(name)))

    def __call__(self, candidate, context):
        """Return (category, probability)."""
        result = self.model.predict(candidate, context)
        return result["predicted_label"], result["confidence"]


def context(text, start, end, chars=150):
    """The text around text[start:end] as used in training: `chars` characters
    on each side, extended so that no word is cut."""
    left = max(0, start - chars)
    right = min(len(text), end + chars)
    while left > 0 and not text[left - 1].isspace():
        left -= 1
    while right < len(text) and not text[right].isspace():
        right += 1
    return text[left:right]


def analyze(text, ner, classifier):
    """Find all locations, then classify each one."""
    locations = ner(text)
    for location in locations:
        around = context(text, location["start"], location["end"])
        location["category"], location["confidence"] = classifier(location["text"], around)
    return locations


if __name__ == "__main__":
    if len(sys.argv) > 1:
        text = Path(sys.argv[1]).read_text(encoding="utf-8")
    else:
        text = sys.stdin.read()
    results = analyze(text, LocationNer(), LocationClassifier())
    print(json.dumps(results, ensure_ascii=False, indent=2))
