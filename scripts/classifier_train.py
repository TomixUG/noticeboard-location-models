"""
Multi-class Czech location candidate classifier using RobeCzech.

Trains a sequence classifier to categorize location entities extracted from
Czech official notice-board documents into one of several classes
(PUBLIC_AUTHORITY, PRIVATE_RESIDENCE, CADASTRAL_LAND_ESTATE, …).

Input format (JSONL — one JSON object per line):
    {"document_id": "...", "candidate": "...", "context": "...", "label": "PUBLIC_AUTHORITY", "notice_name": "..."}

Usage examples:
    # Single file — auto-split into 80 / 10 / 10:
    python classifier_train.py --data export.jsonl

    # Pre-split files:
    python classifier_train.py --train train.jsonl --val val.jsonl --test test.jsonl

    # With custom hyper-parameters:
    python classifier_train.py --data export.jsonl --epochs 5 --batch-size 8 --lr 3e-5

    # Include notice_name as extra context fed to the model:
    python classifier_train.py --data export.jsonl --use-notice-name
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, DatasetDict
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

# ────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a RobeCzech multi-class location classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- data ---
    data_group = p.add_argument_group("data (mutually exclusive)")
    data_ex = data_group.add_mutually_exclusive_group(required=True)
    data_ex.add_argument(
        "--data",
        type=str,
        help="Single JSONL file — will be auto-split 80/10/10.",
    )
    data_ex.add_argument(
        "--train",
        type=str,
        help="Training JSONL file (requires --val and --test).",
    )
    data_group.add_argument("--val", type=str, help="Validation JSONL file.")
    data_group.add_argument("--test", type=str, help="Test JSONL file.")

    # --- model ---
    p.add_argument(
        "--model",
        type=str,
        default="ufal/robeczech-base",
        help="HuggingFace model name or path.",
    )
    p.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum token sequence length.",
    )

    # --- training ---
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)

    # --- output ---
    p.add_argument(
        "--output-dir",
        type=str,
        default="models/robeczech-location-classifier",
        help="Directory to save checkpoints & final model.",
    )

    # --- features ---
    p.add_argument(
        "--use-notice-name",
        action="store_true",
        help="Prepend the notice_name to the context before tokenisation.",
    )

    return p.parse_args()


# ────────────────────────────────────────────────────────────
# Data helpers
# ────────────────────────────────────────────────────────────


def load_jsonl(path: str) -> list[dict]:
    """Read a JSONL file and return a list of dicts."""
    records: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: list[dict], path: str) -> None:
    """Write a list of dicts to a JSONL file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_label_mapping(
    labels: list[str],
) -> tuple[dict[str, int], dict[int, str]]:
    """Build deterministic label ↔ id mappings from a list of labels."""
    unique = sorted(set(labels))
    label2id = {label: idx for idx, label in enumerate(unique)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label


def records_to_dataset(
    records: list[dict],
    label2id: dict[str, int],
    use_notice_name: bool,
) -> Dataset:
    """Convert raw JSON records into a HuggingFace Dataset."""
    contexts: list[str] = []
    candidates: list[str] = []
    labels: list[int] = []

    for rec in records:
        ctx = rec["context"]
        # Optionally prepend notice_name for extra signal
        if use_notice_name and rec.get("notice_name"):
            ctx = f"[NOTICE: {rec['notice_name']}] {ctx}"
        contexts.append(ctx)
        candidates.append(rec["candidate"])
        labels.append(label2id[rec["label"]])

    return Dataset.from_dict(
        {"context": contexts, "candidate": candidates, "label": labels}
    )


# ────────────────────────────────────────────────────────────
# Metrics
# ────────────────────────────────────────────────────────────


def make_compute_metrics(id2label: dict[int, str]):
    """Return a compute_metrics function closed over the label map."""

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)

        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            labels, preds, average="macro", zero_division=0
        )
        precision_weighted, recall_weighted, f1_weighted, _ = (
            precision_recall_fscore_support(
                labels, preds, average="weighted", zero_division=0
            )
        )
        acc = accuracy_score(labels, preds)

        return {
            "accuracy": float(acc),
            "f1_macro": float(f1_macro),
            "precision_macro": float(precision_macro),
            "recall_macro": float(recall_macro),
            "f1_weighted": float(f1_weighted),
            "precision_weighted": float(precision_weighted),
            "recall_weighted": float(recall_weighted),
        }

    return compute_metrics


def print_classification_report(
    trainer: Trainer,
    dataset: Dataset,
    id2label: dict[int, str],
    split_name: str,
) -> dict:
    """Run prediction on *dataset* and print a sklearn classification report."""
    output = trainer.predict(dataset)
    preds = np.argmax(output.predictions, axis=-1)
    labels = output.label_ids

    # A split may lack some classes (rare labels), so name only the classes
    # present in its references or predictions. Like sklearn's default, the
    # macro average then skips absent classes, matching the backend evaluation.
    label_ids = sorted(set(labels.tolist()) | set(preds.tolist()))
    target_names = [id2label[i] for i in label_ids]

    print(f"\n{'=' * 70}")
    print(f"  {split_name} — per-class report")
    print(f"{'=' * 70}")
    print(
        classification_report(
            labels,
            preds,
            labels=label_ids,
            target_names=target_names,
            digits=4,
            zero_division=0,
        )
    )

    # Return aggregate metrics
    return output.metrics


# ────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()

    # ── reproducibility ──────────────────────────────────────
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── load data ────────────────────────────────────────────
    if args.data:
        all_records = load_jsonl(args.data)
        if len(all_records) < 10:
            sys.exit(
                f"ERROR: Only {len(all_records)} records found — need at least 10 "
                "for a meaningful train/val/test split."
            )
        # stratified split 80 / 10 / 10
        all_labels = [r["label"] for r in all_records]
        train_recs, temp_recs = train_test_split(
            all_records,
            test_size=0.2,
            random_state=args.seed,
            stratify=all_labels,
        )
        temp_labels = [r["label"] for r in temp_recs]
        val_recs, test_recs = train_test_split(
            temp_recs,
            test_size=0.5,
            random_state=args.seed,
            stratify=temp_labels,
        )

        # Save the splits so experiments are reproducible
        split_dir = Path(args.output_dir) / "splits"
        save_jsonl(train_recs, str(split_dir / "train.jsonl"))
        save_jsonl(val_recs, str(split_dir / "val.jsonl"))
        save_jsonl(test_recs, str(split_dir / "test.jsonl"))
        print(f"Saved train/val/test splits to {split_dir}/")
    else:
        if not args.val or not args.test:
            sys.exit("ERROR: --train requires --val and --test.")
        train_recs = load_jsonl(args.train)
        val_recs = load_jsonl(args.val)
        test_recs = load_jsonl(args.test)

    # ── label mapping ────────────────────────────────────────
    all_labels = (
        [r["label"] for r in train_recs]
        + [r["label"] for r in val_recs]
        + [r["label"] for r in test_recs]
    )
    label2id, id2label = build_label_mapping(all_labels)
    num_labels = len(label2id)

    # ── print summary ────────────────────────────────────────
    print("=" * 70)
    print("  RobeCzech multi-class location classifier")
    print("=" * 70)
    print(f"  Model:           {args.model}")
    print(f"  Device:          {device}")
    print(f"  Max length:      {args.max_length}")
    print(f"  Batch size:      {args.batch_size}")
    print(f"  Learning rate:   {args.lr}")
    print(f"  Epochs:          {args.epochs}")
    print(f"  Notice name:     {'YES' if args.use_notice_name else 'no'}")
    print(f"  Num labels:      {num_labels}")
    print(f"  Labels:          {list(label2id.keys())}")
    print(f"  Train samples:   {len(train_recs)}")
    print(f"  Val samples:     {len(val_recs)}")
    print(f"  Test samples:    {len(test_recs)}")
    print("=" * 70)

    # class distribution
    print("\nLabel distribution (train):")
    for label, count in sorted(Counter(r["label"] for r in train_recs).items()):
        print(f"  {label:30s}  {count:5d}")

    # ── convert to HF datasets ───────────────────────────────
    dataset = DatasetDict(
        {
            "train": records_to_dataset(train_recs, label2id, args.use_notice_name),
            "validation": records_to_dataset(val_recs, label2id, args.use_notice_name),
            "test": records_to_dataset(test_recs, label2id, args.use_notice_name),
        }
    )

    # ── tokeniser ────────────────────────────────────────────
    print("\nLoading tokeniser …")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def tokenize(examples):
        """Encode  context [SEP] candidate  as a sequence pair."""
        return tokenizer(
            examples["context"],
            examples["candidate"],
            truncation=True,
            max_length=args.max_length,
        )

    print("Tokenising …")
    tokenized = dataset.map(tokenize, batched=True, desc="Tokenising")
    tokenized = tokenized.remove_columns(["context", "candidate"])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # ── model ────────────────────────────────────────────────
    print("Loading model …")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    # ── training args ────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        # optimisation
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        # batches
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        # duration
        num_train_epochs=args.epochs,
        # evaluation & checkpoints
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        # logging
        logging_strategy="steps",
        logging_steps=25,
        # reproducibility
        seed=args.seed,
        data_seed=args.seed,
        # misc
        report_to="none",
        use_cpu=not torch.cuda.is_available(),
    )

    # ── trainer ──────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=make_compute_metrics(id2label),
    )

    # ── train ────────────────────────────────────────────────
    print("\nStarting training …\n")
    trainer.train()

    # ── save ─────────────────────────────────────────────────
    # Save before the reports, so a reporting error cannot lose the training.
    print("\nSaving model …")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))

    # Save the label mapping alongside the model for easy inference later
    label_map_path = out / "label_mapping.json"
    with open(label_map_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "label2id": label2id,
                "id2label": {str(k): v for k, v in id2label.items()},
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )

    # ── evaluate ─────────────────────────────────────────────
    val_metrics = print_classification_report(
        trainer, tokenized["validation"], id2label, "Validation"
    )
    test_metrics = print_classification_report(
        trainer, tokenized["test"], id2label, "Test"
    )

    print(f"\n  Model saved to:          {out}")
    print(f"  Label mapping saved to:  {label_map_path}")
    print("\nTraining complete ✓")


if __name__ == "__main__":
    main()
