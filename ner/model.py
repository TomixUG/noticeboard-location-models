"""Shared window decoding and a small saved-model predictor."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer

from ner.data import LABELS, NerDocument, tokenize_document, utf16_boundaries


def decode_windows(encoded, window_logits):
    """Average repeated token predictions, then decode BIO once per document."""
    scores = np.zeros((len(encoded.offsets), len(LABELS)), dtype=np.float64)
    counts = np.zeros(len(encoded.offsets), dtype=np.int64)
    if len(window_logits) != len(encoded.windows):
        raise ValueError("Missing NER window predictions")
    for window, logits in zip(encoded.windows, window_logits):
        if len(logits) < len(window["input_ids"]):
            raise ValueError("Truncated NER token predictions")
        for position, token in enumerate(window["token_indices"]):
            if token >= 0:
                value = np.asarray(logits[position])
                if value.shape != (len(LABELS),) or not np.isfinite(value).all():
                    raise ValueError("Invalid NER logits")
                scores[token] += value
                counts[token] += 1
    if np.any(counts == 0):
        raise ValueError("NER predictions do not cover every source token")
    labels = (scores / np.maximum(counts[:, None], 1)).argmax(axis=1)
    text = encoded.document.text
    utf16 = utf16_boundaries(text)
    candidates = []
    start = end = None

    def finish():
        if start is not None:
            candidates.append(
                {
                    "label": "LOCATION",
                    "text": text[start:end],
                    "start": utf16[start],
                    "end": utf16[end],
                }
            )

    for label, (a, b) in zip(labels, encoded.offsets):
        if a == b:
            continue
        if label == 0:
            finish()
            start = end = None
        else:
            # Byte-level subtokens can share a character's offsets. A new B
            # inside that character cannot open a separate overlapping entity.
            if start is not None and label == 1 and a >= end:
                finish()
                start = end = None
            if start is None:
                start = a
            end = max(end or b, b)
    finish()
    return candidates


class WindowDataset(Dataset):
    """Trainer rows plus the ownership needed for document-level metrics."""

    def __init__(self, documents, tokenizer, max_length=512, stride=128):
        self.documents = documents
        self.encoded = [
            tokenize_document(tokenizer, d, max_length, stride) for d in documents
        ]
        self.rows = []
        self.owners = []
        for document_index, encoded in enumerate(self.encoded):
            for window_index, window in enumerate(encoded.windows):
                if not any(a < b for a, b in encoded.offsets):
                    continue
                self.rows.append(
                    {
                        key: window[key]
                        for key in ("input_ids", "attention_mask", "labels")
                    }
                )
                self.owners.append((document_index, window_index))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def decode(self, logits):
        if len(logits) != len(self.rows):
            raise ValueError("Prediction rows do not match validation windows")
        grouped = [[None] * len(encoded.windows) for encoded in self.encoded]
        for values, (document_index, window_index) in zip(logits, self.owners):
            grouped[document_index][window_index] = values
        return [
            (
                decode_windows(encoded, values)
                if any(a < b for a, b in encoded.offsets)
                else []
            )
            for encoded, values in zip(self.encoded, grouped)
        ]


class LocationNerModel:
    def __init__(self, model_dir: str | Path, batch_size=4, device=None):
        model_dir = Path(model_dir)
        if not model_dir.is_dir() or not (model_dir / "ner_config.json").is_file():
            raise FileNotFoundError(
                f"Trained location model not installed at {model_dir}"
            )
        self.settings = json.loads(
            (model_dir / "ner_config.json").read_text(encoding="utf-8")
        )
        if (
            self.settings.get("schema_version") != 1
            or self.settings.get("labels") != LABELS
        ):
            raise ValueError("Unsupported location model configuration")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Prediction batch size must be a positive integer")
        self.batch_size = batch_size
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, use_fast=True, local_files_only=True
        )
        self.model = AutoModelForTokenClassification.from_pretrained(
            model_dir, local_files_only=True
        )
        if [self.model.config.id2label.get(i) for i in range(len(LABELS))] != LABELS:
            raise ValueError("Location model label mapping does not match its decoder")
        self.model.to(self.device).eval()

    def predict(self, text: str) -> list[dict]:
        document = NerDocument("prediction", "prediction", text, [])
        encoded = tokenize_document(
            self.tokenizer,
            document,
            self.settings["max_length"],
            self.settings["stride"],
        )
        if not any(a < b for a, b in encoded.offsets):
            return []
        logits: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(encoded.windows), self.batch_size):
                windows = encoded.windows[start : start + self.batch_size]
                batch = self.tokenizer.pad(
                    [
                        {key: window[key] for key in ("input_ids", "attention_mask")}
                        for window in windows
                    ],
                    padding=True,
                    return_tensors="pt",
                )
                output = self.model(
                    **{key: value.to(self.device) for key, value in batch.items()}
                )
                values = output.logits.float().cpu().numpy()
                logits.extend(
                    values[index, : len(window["input_ids"])]
                    for index, window in enumerate(windows)
                )
        return decode_windows(encoded, logits)
