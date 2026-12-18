"""Offline NER regression tests, including a real tiny CPU training round trip."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock
from zipfile import ZipFile

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers, decoders
from transformers import (
    PreTrainedTokenizerFast,
    RobertaConfig,
    RobertaForTokenClassification,
)
from safetensors.torch import load_file
from fastapi.testclient import TestClient

from ner.data import (
    LABELS,
    NerArchive,
    NerDocument,
    read_document,
    tokenize_document,
    utf16_boundaries,
)
from ner.metrics import span_metrics, match_counts
from ner.model import LocationNerModel, WindowDataset, decode_windows
from scripts.ner_train import train, parse_args, LocationTrainer
from scripts.ner_evaluate import evaluate
from server import app


def tokenizer_fixture():
    # A local byte-level tokenizer exercises Unicode/subtokens without fetching
    # any model. Repeated examples make common Czech words complete BPE tokens.
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        [
            "Most Brno U Stadionu 1190, 434 01 Most. Br\u030ceclav Dlouhá 12. 😀\n"
            * 30,
        ],
        trainers.BpeTrainer(
            vocab_size=400,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<s>", "</s>", "<pad>", "<unk>", "<mask>"],
        ),
    )
    backend.post_processor = processors.RobertaProcessing(
        ("</s>", backend.token_to_id("</s>")),
        ("<s>", backend.token_to_id("<s>")),
        trim_offsets=True,
        add_prefix_space=False,
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        mask_token="<mask>",
        model_max_length=64,
    )


def archive_records():
    splits = {}
    text = "😀 Br\u030ceclav\nU Stadionu 1190, 434 01 Most"
    start = text.index("U Stadionu")
    offsets = utf16_boundaries(text)
    for split, size in (("train", 8), ("val", 1), ("test", 1)):
        splits[split] = [
            {
                "document_id": f"{split}-document-{i}",
                "notice_id": f"{split}-notice-{i}",
                "text": text,
                "mentions": [
                    {"text": text[start:], "start": offsets[start], "end": offsets[-1]}
                ],
            }
            for i in range(size)
        ]
    return splits


def write_archive(path, records):
    manifest = {
        "schema_version": 1,
        "task": "location_ner",
        "dataset": {"id": "fixture", "name": "NER fixture"},
        "settings": {"offset_unit": "utf16", "seed": 42, "label_source": "combined"},
        "splits": {
            split: {
                "document_count": len(documents),
                "notice_count": len({d["notice_id"] for d in documents}),
                "mention_count": sum(len(d["mentions"]) for d in documents),
            }
            for split, documents in records.items()
        },
    }
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for split, documents in records.items():
            archive.writestr(
                f"{split}.jsonl", "\n".join(json.dumps(d) for d in documents) + "\n"
            )


def gold_logits(encoded):
    # Use document-level references even in windows that mask partial entities.
    labels = []
    for a, b in encoded.offsets:
        entity = next(
            (
                (start, end)
                for start, end in encoded.document.mentions
                if a < end and b > start
            ),
            None,
        )
        labels.append(0 if entity is None else (1 if a == entity[0] else 2))
    logits = []
    for window in encoded.windows:
        values = np.zeros((len(window["input_ids"]), 3))
        for position, index in enumerate(window["token_indices"]):
            values[position, labels[index] if index >= 0 else 0] = 10
        logits.append(values)
    return logits


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = tokenizer_fixture()

    def test_utf16_round_trip_and_strict_source_boundaries(self):
        text = "😀 Br\u030ceclav\nMost a Most"
        document = read_document(
            {
                "document_id": "d",
                "notice_id": "n",
                "text": text,
                "mentions": [
                    {"text": "Br\u030ceclav\nMost", "start": 3, "end": 16},
                    {"text": "Most", "start": 19, "end": 23},
                ],
            }
        )
        self.assertEqual(document.mentions, [(2, 15), (18, 22)])
        self.assertEqual(document.references()[0]["text"], "Br\u030ceclav\nMost")
        for start, end, quote in [
            (1, 2, "😀"),
            (-1, 2, "😀"),
            (0, 99, text),
            (3, 11, "Břeclav"),
            (True, 2, "😀"),
        ]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                read_document(
                    {
                        "document_id": "d",
                        "notice_id": "n",
                        "text": text,
                        "mentions": [{"text": quote, "start": start, "end": end}],
                    }
                )

    def test_archive_counts_isolation_fingerprint_and_negative_documents(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ner.zip"
            records = archive_records()
            records["train"][0]["mentions"] = []
            write_archive(path, records)
            archive = NerArchive(path)
            self.assertEqual(len(archive.splits["train"]), 8)
            self.assertEqual(archive.splits["train"][0].mentions, [])
            self.assertEqual(len(archive.fingerprint), 64)
            old_hash = archive.fingerprint
            records["val"][0]["mentions"] = []
            write_archive(path, records)
            self.assertNotEqual(NerArchive(path).fingerprint, old_hash)
            records["test"][0]["notice_id"] = records["train"][0]["notice_id"]
            write_archive(path, records)
            with self.assertRaisesRegex(ValueError, "multiple splits"):
                NerArchive(path)
            records = archive_records()
            records["test"][0]["document_id"] = records["val"][0]["document_id"]
            write_archive(path, records)
            with self.assertRaisesRegex(ValueError, "Duplicate document"):
                NerArchive(path)

    def test_tokenization_masks_cut_entities_and_decodes_complete_spans_once(self):
        text = "Most Brno " * 20
        raw = NerDocument("d", "n", text, [])
        base = tokenize_document(self.tokenizer, raw, 8, 3)
        start, end = base.offsets[4][0], base.offsets[7][1]
        document = NerDocument("d", "n", text, [(start, end)])
        encoded = tokenize_document(self.tokenizer, document, 8, 3)
        self.assertGreater(len(encoded.windows), 2)
        self.assertEqual(encoded.windows[0]["labels"][-3:-1], [-100, -100])
        self.assertIn(1, encoded.windows[1]["labels"])
        predictions = decode_windows(encoded, gold_logits(encoded))
        self.assertEqual(
            [{k: c[k] for k in ("text", "start", "end")} for c in predictions],
            document.references(),
        )
        dataset = WindowDataset(
            [document, NerDocument("empty", "n", "", [])], self.tokenizer, 8, 3
        )
        # Trainer pads prediction rows to a common length; ownership is stable.
        values = gold_logits(dataset.encoded[0])
        padded = np.zeros((len(values), 8, 3))
        for i, logits in enumerate(values):
            padded[i, : len(logits)] = logits
        self.assertEqual(dataset.decode(padded)[0], predictions)
        self.assertEqual(dataset.decode(padded)[1], [])

    def test_archive_rejects_wrong_versions_units_counts_and_missing_files(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ner.zip"
            write_archive(path, archive_records())
            with ZipFile(path) as archive:
                entries = {name: archive.read(name) for name in archive.namelist()}
            for change in ("version", "units", "counts", "missing"):
                with self.subTest(change=change):
                    manifest = json.loads(entries["manifest.json"])
                    if change == "version":
                        manifest["schema_version"] = True
                    elif change == "units":
                        manifest["settings"]["offset_unit"] = "codepoints"
                    elif change == "counts":
                        manifest["splits"]["test"]["mention_count"] = 99
                    with ZipFile(path, "w") as archive:
                        for name, data in entries.items():
                            if change == "missing" and name == "test.jsonl":
                                continue
                            archive.writestr(
                                name,
                                (
                                    json.dumps(manifest)
                                    if name == "manifest.json"
                                    else data
                                ),
                            )
                    with self.assertRaises(ValueError):
                        NerArchive(path)

    def test_unicode_repeated_addresses_and_empty_text_keep_original_spans(self):
        text = "😀 Br\u030ceclav\nMost a Most"
        document = NerDocument("d", "n", text, [(2, 10), (11, 15), (18, 22)])
        encoded = tokenize_document(self.tokenizer, document, 32, 8)
        predictions = decode_windows(encoded, gold_logits(encoded))
        self.assertEqual(
            [p["text"] for p in predictions], ["Br\u030ceclav", "Most", "Most"]
        )
        self.assertEqual(predictions[0]["start"], 3)
        empty = WindowDataset([NerDocument("d", "n", "", [])], self.tokenizer, 32, 8)
        self.assertEqual(empty.decode([]), [[]])

    def test_mid_token_mentions_use_whole_tokens_without_changing_references(self):
        # Both boundaries can fall inside a BPE token. Keep gold text/offsets
        # intact, while providing the model with a representable BIO target.
        for span in [(0, 3), (1, 3)]:
            document = NerDocument("mid-token", "n", "Most", [span])
            references = document.references()
            with self.subTest(span=span), self.assertLogs(
                "ner.data", "WARNING"
            ) as logs:
                encoded = tokenize_document(self.tokenizer, document, 32, 8)
            window = encoded.windows[0]
            positive = [
                encoded.offsets[index]
                for index, label in zip(window["token_indices"], window["labels"])
                if label in (1, 2)
            ]
            self.assertEqual((positive[0][0], positive[-1][1]), (0, 4))
            self.assertEqual(window["labels"].count(1), 1)
            self.assertEqual(document.references(), references)
            self.assertIn("mid-token", logs.output[0])
            self.assertIn("Evaluation reference is unchanged", logs.output[0])

    def test_conflicting_token_targets_are_masked_in_every_window(self):
        text = "Most Brno " * 6
        document = NerDocument("conflict", "n", text, [(20, 22), (22, 24), (25, 29)])
        references = document.references()
        with self.assertLogs("ner.data", "WARNING") as logs:
            encoded = tokenize_document(self.tokenizer, document, 8, 3)
        masked_windows = 0
        for window in encoded.windows:
            contains_conflict = False
            for index, label in zip(window["token_indices"], window["labels"]):
                if index < 0:
                    continue
                start, end = encoded.offsets[index]
                if start < 24 and end > 20:
                    self.assertEqual(label, -100)
                    contains_conflict = True
                elif start == 25:
                    self.assertEqual(label, 1)
                elif start < end:
                    self.assertEqual(label, 0)
            masked_windows += contains_conflict
        self.assertGreaterEqual(masked_windows, 2)
        self.assertEqual(document.references(), references)
        self.assertTrue(
            any("conflicts with another mention" in log for log in logs.output)
        )

    def test_whitespace_mentions_do_not_abort_preprocessing(self):
        document = NerDocument("whitespace", "n", "Most Brno", [(4, 5)])
        references = document.references()
        with self.assertLogs("ner.data", "WARNING"):
            encoded = tokenize_document(self.tokenizer, document, 32, 8)
        self.assertTrue(
            all(label in (0, -100) for label in encoded.windows[0]["labels"])
        )
        self.assertEqual(document.references(), references)

    def test_invalid_window_boundaries_and_uncovered_entities_fail_clearly(self):
        text = "Most Brno " * 10
        raw = NerDocument("d", "n", text, [])
        for length, overlap in [(8, 6), (8, -1), (1000, 3)]:
            with self.subTest(length=length), self.assertRaises(ValueError):
                tokenize_document(self.tokenizer, raw, length, overlap)
        with self.assertRaisesRegex(ValueError, "not fully covered"):
            tokenize_document(
                self.tokenizer,
                NerDocument("d", "n", text, [(0, len(text.rstrip()))]),
                8,
                3,
            )
        encoded = tokenize_document(self.tokenizer, raw, 8, 3)
        with self.assertRaisesRegex(ValueError, "Missing NER window"):
            decode_windows(encoded, [])
        logits = gold_logits(encoded)
        logits[0][1] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid NER logits"):
            decode_windows(encoded, logits)

    def test_partial_metrics_are_one_to_one_with_exact_priority(self):
        document = NerDocument("d", "n", "Most a Brno", [(0, 4), (7, 11)])
        scores = span_metrics(
            [document], [[{"start": 0, "end": 3}, {"start": 7, "end": 11}]]
        )
        self.assertEqual(scores["exact"]["true_positive"], 1)
        self.assertEqual(scores["exact"]["false_negative"], 1)
        self.assertEqual(scores["partial"]["f1"], 1)
        self.assertEqual(
            match_counts([{"start": 0, "end": 11}], document.references(), True),
            (1, 0, 1),
        )
        self.assertEqual(
            span_metrics([NerDocument("e", "n", "none", [])], [[]])["exact"]["f1"], 0
        )


class ApiTests(unittest.TestCase):
    def test_location_route_keeps_source_text(self):
        model = Mock()
        text = "😀 Br\u030ceclav\nMost"
        model.predict.return_value = [
            {"label": "LOCATION", "text": "Most", "start": 12, "end": 16}
        ]
        with patch("server.get_location_ner", return_value=model):
            response = TestClient(app).post("/ner-locations", json={"text": text})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["candidates"][0]["start"], 12)
        model.predict.assert_called_once_with(text)

    def test_missing_location_model_returns_503(self):
        with patch(
            "server.get_location_ner", side_effect=FileNotFoundError("not installed")
        ):
            response = TestClient(app).post("/ner-locations", json={"text": "Most"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("models/robeczech-location-ner", response.json()["detail"])


class TrainingSmokeTest(unittest.TestCase):
    def test_tiny_cpu_training_reload_evaluation_and_resume_guards(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = tokenizer_fixture()
            base = root / "base"
            tokenizer.save_pretrained(base)
            model = RobertaForTokenClassification(
                RobertaConfig(
                    vocab_size=len(tokenizer),
                    hidden_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    intermediate_size=32,
                    max_position_embeddings=66,
                    pad_token_id=tokenizer.pad_token_id,
                    bos_token_id=tokenizer.bos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    num_labels=3,
                    id2label=dict(enumerate(LABELS)),
                    label2id={name: i for i, name in enumerate(LABELS)},
                )
            )
            model.save_pretrained(base)
            data = root / "ner.zip"
            records = archive_records()
            write_archive(data, records)
            output = root / "run"
            args = parse_args(
                [
                    "--data",
                    str(data),
                    "--model",
                    str(base),
                    "--output-dir",
                    str(output),
                    "--epochs",
                    "1",
                    "--batch-size",
                    "2",
                    "--gradient-accumulation",
                    "1",
                    "--max-length",
                    "32",
                    "--stride",
                    "8",
                ]
            )
            report = train(args)
            self.assertEqual(report["document_count"], 1)
            self.assertTrue((output / "model/ner_config.json").is_file())
            predictor = LocationNerModel(output / "model", device="cpu")
            checkpoint = load_file(
                str(Path(report["best_checkpoint"]) / "model.safetensors")
            )
            self.assertEqual(set(checkpoint), set(predictor.model.state_dict()))
            for name, value in predictor.model.state_dict().items():
                torch.testing.assert_close(
                    value.cpu(), checkpoint[name], rtol=0, atol=0
                )
            source = records["test"][0]["text"]
            self.assertEqual(
                predictor.predict(source), report["documents"][0]["prediction"]
            )
            self.assertEqual(predictor.predict(""), [])
            self.assertEqual(predictor.predict(" "), [])

            # Entirely ignored batches must be finite even for cut gold spans.
            trainer = LocationTrainer(model=model)
            ignored = {
                "input_ids": torch.tensor(
                    [[tokenizer.bos_token_id, tokenizer.eos_token_id]]
                ),
                "labels": torch.tensor([[-100, -100]]),
            }
            self.assertTrue(torch.isfinite(trainer.compute_loss(model, ignored)))
            with self.assertRaisesRegex(ValueError, "not empty"):
                train(args)
            args.resume_from_checkpoint = report["best_checkpoint"]
            args.epochs = 2
            resumed = train(args)
            self.assertEqual(
                resumed["training_archive_sha256"], report["training_archive_sha256"]
            )
            # The direct identity leakage guard runs before same-dataset checks.
            archive = NerArchive(data)
            archive.splits["test"][0].notice_id = archive.splits["train"][0].notice_id
            with self.assertRaisesRegex(ValueError, "training identities"):
                evaluate(archive, output / "model")
            altered = NerArchive(data)
            altered.splits["val"][0].notice_id = "changed-notice"
            with self.assertRaisesRegex(ValueError, "split identities changed"):
                evaluate(altered, output / "model")
            records = archive_records()
            records["val"][0]["mentions"] = []
            write_archive(data, records)
            with self.assertRaisesRegex(ValueError, "same archive"):
                train(args)


if __name__ == "__main__":
    unittest.main()
