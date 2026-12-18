"""Find locations in Czech notice-board text and classify each one.

    uv run noticeboard_models.py notice.txt
    pdftotext notice.pdf - | uv run noticeboard_models.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

# Hugging Face model IDs, or paths to local model directories.
NER_MODEL = "TomixUG/robeczech-location-ner"
CLASSIFIER_MODEL = "TomixUG/robeczech-location-classifier"

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"


class LocationNer:
    """Finds location spans in text of any length.

    The model sees at most 512 tokens, but notices are often much longer. So the
    text is cut into overlapping windows, logits of tokens that appear in several
    windows are averaged, and BIO tags are decoded once over the whole text. An
    address crossing a window border therefore stays one entity.
    """

    def __init__(self, name=NER_MODEL):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForTokenClassification.from_pretrained(name)
        self.model.to(DEVICE).eval()
        # Window size and overlap the model was validated with.
        if Path(name).is_dir():
            config_file = Path(name) / "ner_config.json"
        else:
            config_file = hf_hub_download(name, "ner_config.json")
        config = json.loads(Path(config_file).read_text())
        self.max_length = config["max_length"]  # 512 tokens per window
        self.stride = config["stride"]  # tokens shared by neighbouring windows

    def __call__(self, text):
        """Return [{"text", "start", "end"}], where text[start:end] is the location."""
        windows = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            stride=self.stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
        )

        # Number every token of the text. Window w starts at token w * step.
        # positions[w][i] is the token number at position i of window w
        # (-1 for special tokens); offsets[n] is token n's span in the text.
        special_tokens = self.tokenizer.num_special_tokens_to_add()
        step = self.max_length - special_tokens - self.stride
        offsets = []
        positions = []
        for w in range(len(windows["input_ids"])):
            token = w * step
            window_positions = []
            for special, offset in zip(
                windows["special_tokens_mask"][w], windows["offset_mapping"][w]
            ):
                if special:
                    window_positions.append(-1)
                    continue
                if token == len(offsets):
                    offsets.append(tuple(offset))
                window_positions.append(token)
                token += 1
            positions.append(window_positions)

        # Run each window and average the logits of every token.
        logits_sum = np.zeros((len(offsets), 3))
        counts = np.zeros(len(offsets))
        with torch.inference_mode():
            for w, input_ids in enumerate(windows["input_ids"]):
                inputs = torch.tensor([input_ids], device=DEVICE)
                logits = self.model(inputs).logits[0].float().cpu().numpy()
                for i, token in enumerate(positions[w]):
                    if token >= 0:
                        logits_sum[token] += logits[i]
                        counts[token] += 1
        average = logits_sum / np.maximum(counts, 1)[:, None]
        labels = average.argmax(axis=1)  # 0 = O, 1 = B-LOCATION, 2 = I-LOCATION

        # Join B/I tokens into character spans.
        spans = []
        start = end = None
        for label, (a, b) in zip(labels, offsets):
            if a == b:
                continue  # token with no characters
            # A span ends at O, or at a B that starts a new character (byte-level
            # pieces of one character can share offsets).
            if start is not None and (label == 0 or (label == 1 and a >= end)):
                spans.append((start, end))
                start = None
            if label != 0:
                if start is None:
                    start, end = a, b
                end = max(end, b)
        if start is not None:
            spans.append((start, end))
        return [{"text": text[s:e], "start": s, "end": e} for s, e in spans]


class LocationClassifier:
    """Classifies one location mention, given the text around it."""

    def __init__(self, name=CLASSIFIER_MODEL):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name)
        self.model.to(DEVICE).eval()

    def __call__(self, candidate, context):
        """Return (category, probability)."""
        inputs = self.tokenizer(
            context, candidate, truncation=True, max_length=512, return_tensors="pt"
        ).to(DEVICE)
        with torch.inference_mode():
            probabilities = self.model(**inputs).logits[0].float().softmax(-1)
        best = int(probabilities.argmax())
        return self.model.config.id2label[best], float(probabilities[best])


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
