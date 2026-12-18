"""Evaluate a saved location model on exported text; no other services needed.

Run from the repository root: python -m scripts.ner_evaluate --data ner.zip --model models/robeczech-location-ner --out results/ner.json
"""

import argparse
import json
from pathlib import Path

from ner.data import NerArchive
from ner.metrics import span_metrics
from ner.model import LocationNerModel


def evaluate(archive, model_dir, split="test", batch_size=4):
    if split not in ("val", "test"):
        raise ValueError("Evaluation split must be val or test")
    model = LocationNerModel(model_dir, batch_size=batch_size)
    training = model.settings["training"]["identities"]["train"]
    documents = archive.splits[split]
    # A new/reviewed export may contain different annotations, but its held-out
    # identities must never include notices or attachments used for training.
    if set(training["notice_ids"]) & {d.notice_id for d in documents} or set(
        training["document_ids"]
    ) & {d.document_id for d in documents}:
        raise ValueError(
            "Evaluation references overlap the model's training identities"
        )
    original = model.settings["training"]
    if archive.manifest["dataset"]["id"] == original["dataset"]["id"]:
        if archive.identities() != original["identities"]:
            raise ValueError(
                "Dataset split identities changed; use the frozen experiment's splits"
            )
    predictions = [model.predict(document.text) for document in documents]
    return {
        "split": split,
        "document_count": len(documents),
        "reference_type": "dataset_annotations",
        "reference_label_source": archive.manifest["settings"]["label_source"],
        "archive_sha256": archive.fingerprint,
        "training_archive_sha256": original["archive_sha256"],
        "scores": span_metrics(documents, predictions),
        "documents": [
            {
                "document_id": document.document_id,
                "notice_id": document.notice_id,
                "prediction": predicted,
                "reference": document.references(),
            }
            for document, predicted in zip(documents, predictions)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        parser.error("Evaluation output already exists; choose a new file")
    report = evaluate(NerArchive(args.data), args.model, args.split, args.batch_size)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(json.dumps(report["scores"], indent=2))


if __name__ == "__main__":
    main()
