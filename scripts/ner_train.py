"""Fine-tune a location-only Czech detector from a frozen dataset export.

Run from the repository root: python -m scripts.ner_train --data ner.zip --output-dir runs/ner-1
Only train/validation windows reach Trainer. Test references are used afterward.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

from ner.data import LABELS, NerArchive
from ner.metrics import span_metrics
from ner.model import WindowDataset


class LocationTrainer(Trainer):
    def _save(self, output_dir=None, state_dict=None):
        # Transformers 5 can reverse-map LayerNorm names for old-format saves,
        # while Trainer restores checkpoints with raw load_state_dict(). Save
        # native keys so best-checkpoint loading and resume restore every weight.
        output = Path(output_dir or self.args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(
            output, state_dict=state_dict, save_original_format=False
        )
        if self.processing_class is not None:
            self.processing_class.save_pretrained(output)
        torch.save(self.args, output / "training_args.bin")

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        # A window can contain only masked fragments of long reference spans.
        # Cross-entropy on an entirely ignored batch is NaN; it contributes zero
        # loss, while its logits still participate in document-level evaluation.
        if not torch.any(inputs["labels"] != -100):
            outputs = model(
                **{key: value for key, value in inputs.items() if key != "labels"}
            )
            loss = outputs.logits.sum() * 0
            return (loss, outputs) if return_outputs else loss
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="dataset export-ner ZIP")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="ufal/robeczech-base")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint")
    args = parser.parse_args(argv)
    if (
        min(args.epochs, args.batch_size, args.gradient_accumulation) < 1
        or not math.isfinite(args.lr)
        or args.lr <= 0
    ):
        parser.error(
            "Epochs, batch size, accumulation and learning rate must be positive"
        )
    return args


def train(args):
    set_seed(args.seed)
    archive = NerArchive(args.data)
    output = Path(args.output_dir)
    settings = {
        "schema_version": 1,
        "labels": LABELS,
        "max_length": args.max_length,
        "stride": args.stride,
        "training": {
            "archive_sha256": archive.fingerprint,
            "dataset": archive.manifest["dataset"],
            "export_settings": archive.manifest["settings"],
            "identities": archive.identities(),
            "arguments": {
                key: value
                for key, value in vars(args).items()
                if key not in ("data", "output_dir", "resume_from_checkpoint")
            },
        },
    }
    metadata = output / "ner_run.json"
    if args.resume_from_checkpoint:
        if not Path(args.resume_from_checkpoint).is_dir() or not metadata.exists():
            raise ValueError(
                "Resume requires an existing checkpoint and its original run directory"
            )
        previous = json.loads(metadata.read_text(encoding="utf-8"))
        # Epochs may be extended when resuming; other settings and the frozen
        # data stay identical. Keep the requested epoch count in the artifact.
        previous["training"]["arguments"]["epochs"] = args.epochs
        if previous != settings:
            raise ValueError("Resume requires the same archive and training settings")
        if Path(args.resume_from_checkpoint).resolve().parent != output.resolve():
            raise ValueError("Checkpoint must belong to this output directory")
    elif output.exists() and any(output.iterdir()):
        raise ValueError(
            "Output directory is not empty; choose a new run or resume its checkpoint"
        )

    # Resume with the checkpoint's exact tokenizer/config too, rather than
    # fetching a potentially newer revision of the foundation model.
    model_source = args.resume_from_checkpoint or args.model
    tokenizer = AutoTokenizer.from_pretrained(model_source, use_fast=True)
    training = WindowDataset(
        archive.splits["train"], tokenizer, args.max_length, args.stride
    )
    validation = WindowDataset(
        archive.splits["val"], tokenizer, args.max_length, args.stride
    )
    if not len(training) or not len(validation):
        raise ValueError(
            "Training and validation need at least one nonempty token window"
        )
    output.mkdir(parents=True, exist_ok=True)
    metadata.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    model = AutoModelForTokenClassification.from_pretrained(
        model_source,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
    )

    def compute_metrics(result):
        scores = span_metrics(
            validation.documents, validation.decode(result.predictions)
        )
        return {
            f"{kind}_{name}": value
            for kind, metrics in scores.items()
            for name, value in metrics.items()
        }

    trainer = LocationTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output),
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            weight_decay=0.01,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation,
            fp16=torch.cuda.is_available(),
            seed=args.seed,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="exact_f1",
            greater_is_better=True,
            logging_steps=10,
            report_to="none",
        ),
        train_dataset=training,
        eval_dataset=validation,
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
    )
    print(
        f"Training {len(training)} windows; validating {len(validation)} windows. Test data is held out."
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    model_dir = output / "model"
    trainer.save_model(model_dir)
    tokenizer.save_pretrained(model_dir)
    (model_dir / "ner_config.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Select weights on validation first; report the held-out test score once.
    from scripts.ner_evaluate import evaluate

    report = evaluate(archive, model_dir, "test", args.batch_size)
    report["validation"] = trainer.evaluate()
    report["best_checkpoint"] = trainer.state.best_model_checkpoint
    (output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"model_dir": str(model_dir), "test": report["scores"]}, indent=2))
    return report


if __name__ == "__main__":
    train(parse_args())
