"""Read exported source spans and align them with overlapping tokenizer windows.

Public files use JavaScript's UTF-16 offsets. Inside Python, spans use code-point
offsets. Conversion happens explicitly at the boundary; source text stays intact.
This module deliberately does not load torch, model weights or server settings.
"""

from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
from zipfile import ZipFile

LABELS = ["O", "B-LOCATION", "I-LOCATION"]
SPLITS = ("train", "val", "test")
logger = logging.getLogger(__name__)


def utf16_boundaries(text: str) -> list[int]:
    offsets = [0]
    for character in text:
        if 0xD800 <= ord(character) <= 0xDFFF:
            raise ValueError("Source contains an unpaired UTF-16 surrogate")
        offsets.append(offsets[-1] + (2 if ord(character) > 0xFFFF else 1))
    return offsets


@dataclass
class NerDocument:
    document_id: str
    notice_id: str
    text: str
    # Validated, non-overlapping Python code-point spans, in source order.
    mentions: list[tuple[int, int]]

    def references(self) -> list[dict]:
        offsets = utf16_boundaries(self.text)
        return [
            {"text": self.text[start:end], "start": offsets[start], "end": offsets[end]}
            for start, end in self.mentions
        ]


def read_document(record: dict) -> NerDocument:
    if not isinstance(record, dict):
        raise ValueError("NER document must be an object")
    for key in ("document_id", "notice_id", "text"):
        if not isinstance(record.get(key), str) or (key != "text" and not record[key]):
            raise ValueError(f"Invalid NER document field: {key}")
    if not isinstance(record.get("mentions"), list):
        raise ValueError("NER mentions must be an array")
    text = record["text"]
    boundaries = {offset: index for index, offset in enumerate(utf16_boundaries(text))}
    spans = []
    for mention in record["mentions"]:
        if not isinstance(mention, dict):
            raise ValueError("NER mention must be an object")
        start, end = mention.get("start"), mention.get("end")
        if (
            type(start) is not int
            or type(end) is not int
            or start not in boundaries
            or end not in boundaries
            or start >= end
        ):
            raise ValueError(f"Invalid UTF-16 span in document {record['document_id']}")
        span = boundaries[start], boundaries[end]
        if text[span[0] : span[1]] != mention.get("text"):
            raise ValueError(f"Quotation mismatch in document {record['document_id']}")
        spans.append(span)
    spans.sort()
    if any(second[0] < first[1] for first, second in zip(spans, spans[1:])):
        raise ValueError(f"Overlapping spans in document {record['document_id']}")
    return NerDocument(record["document_id"], record["notice_id"], text, spans)


class NerArchive:
    """A frozen export, independent of PostgreSQL, storage and model services."""

    def __init__(self, path: str | Path):
        path = Path(path)
        with path.open("rb") as file:
            self.fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
        self.splits: dict[str, list[NerDocument]] = {}
        with ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate entries in NER archive")
            required = {"manifest.json", *(f"{split}.jsonl" for split in SPLITS)}
            if not required.issubset(names):
                raise ValueError(
                    "Missing NER archive entries; re-export using dataset export-ner"
                )
            self.manifest = json.loads(archive.read("manifest.json"))
            if (
                not isinstance(self.manifest, dict)
                or not isinstance(self.manifest.get("settings"), dict)
                or not isinstance(self.manifest.get("dataset"), dict)
                or not isinstance(self.manifest.get("splits"), dict)
                or not isinstance(self.manifest["dataset"].get("id"), str)
                or type(self.manifest["settings"].get("seed")) is not int
                or type(self.manifest.get("schema_version")) is not int
                or self.manifest["schema_version"] != 1
                or self.manifest.get("task") != "location_ner"
                or self.manifest.get("settings", {}).get("offset_unit") != "utf16"
                or self.manifest["settings"].get("label_source")
                not in ("auto", "combined")
            ):
                raise ValueError(
                    "Unsupported NER archive; re-export using dataset export-ner"
                )
            document_ids: set[str] = set()
            notice_splits: dict[str, str] = {}
            for split in SPLITS:
                records = archive.read(f"{split}.jsonl").decode("utf-8").splitlines()
                documents = [
                    read_document(json.loads(line)) for line in records if line.strip()
                ]
                if not documents:
                    raise ValueError(f"The {split} split has no documents")
                for document in documents:
                    if document.document_id in document_ids:
                        raise ValueError(
                            f"Duplicate document identity: {document.document_id}"
                        )
                    document_ids.add(document.document_id)
                    previous = notice_splits.setdefault(document.notice_id, split)
                    if previous != split:
                        raise ValueError(
                            f"Notice occurs in multiple splits: {document.notice_id}"
                        )
                summary = {
                    "document_count": len(documents),
                    "notice_count": len({d.notice_id for d in documents}),
                    "mention_count": sum(len(d.mentions) for d in documents),
                }
                declared = self.manifest.get("splits", {}).get(split)
                # Summaries may carry extra metadata (e.g. board_counts), so only
                # the count fields are compared.
                if (
                    not isinstance(declared, dict)
                    or any(type(declared.get(key)) is not int for key in summary)
                    or {key: declared[key] for key in summary} != summary
                ):
                    raise ValueError(f"NER manifest counts disagree with {split}.jsonl")
                # Optional per-board notice counts (exports with --board support).
                board_counts = declared.get("board_counts")
                if board_counts is not None and (
                    not isinstance(board_counts, dict)
                    or any(type(count) is not int for count in board_counts.values())
                    or sum(board_counts.values()) != summary["notice_count"]
                ):
                    raise ValueError(
                        f"NER manifest board counts disagree with {split}.jsonl"
                    )
                self.splits[split] = documents
        if not any(document.mentions for document in self.splits["train"]):
            raise ValueError("NER training requires at least one location mention")

    def identities(self) -> dict:
        return {
            split: {
                "document_ids": sorted(d.document_id for d in documents),
                "notice_ids": sorted({d.notice_id for d in documents}),
            }
            for split, documents in self.splits.items()
        }


@dataclass
class TokenizedDocument:
    document: NerDocument
    offsets: list[tuple[int, int]]
    # Each window keeps global token indexes (-1 for special tokens). These
    # indexes, rather than character spans, distinguish byte-level subtokens
    # that can share offsets, such as the pieces of an emoji.
    windows: list[dict]


def tokenize_document(tokenizer, document: NerDocument, max_length=512, stride=128):
    if type(max_length) is not int or type(stride) is not int:
        raise ValueError("NER window length and overlap must be integers")
    special_count = tokenizer.num_special_tokens_to_add(pair=False)
    capacity = max_length - special_count
    if max_length > tokenizer.model_max_length or not 0 <= stride < capacity:
        raise ValueError("Invalid NER window length or overlap for this tokenizer")
    if not tokenizer.is_fast or tokenizer.truncation_side != "right":
        raise ValueError("NER requires a fast tokenizer with right-side truncation")
    encoded = tokenizer(
        document.text,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
    )
    offsets: list[tuple[int, int]] = []
    windows = []
    for index, ids in enumerate(encoded["input_ids"]):
        token_index = index * (capacity - stride)
        indexes = []
        for special, offset in zip(
            encoded["special_tokens_mask"][index], encoded["offset_mapping"][index]
        ):
            if special:
                indexes.append(-1)
                continue
            offset = tuple(offset)
            if token_index == len(offsets):
                offsets.append(offset)
            elif token_index > len(offsets) or offsets[token_index] != offset:
                raise ValueError(
                    f"Inconsistent overlapping token offsets: {document.document_id}"
                )
            indexes.append(token_index)
            token_index += 1
        windows.append(
            {
                "input_ids": ids,
                "attention_mask": encoded["attention_mask"][index],
                "token_indices": indexes,
            }
        )

    # BIO labels describe whole tokens. A valid source annotation can end inside
    # one (for example, "Most" inside the Czech word "Mostu"). Include every
    # overlapping token in the loss target, without changing the source spans
    # used for exact/partial evaluation. Log adjustments so they stay visible.
    ranges = []
    for start, end in document.mentions:
        tokens = [
            i for i, (a, b) in enumerate(offsets) if a < end and b > start and a < b
        ]
        if not tokens:
            logger.warning(
                "NER span %s:%s in document %s has no tokenizer tokens; "
                "it has no training target. Evaluation reference is unchanged.",
                start,
                end,
                document.document_id,
            )
            continue
        token_start, token_end = offsets[tokens[0]][0], offsets[tokens[-1]][1]
        if token_start != start or token_end != end:
            logger.warning(
                "NER span %s:%s in document %s uses token boundaries %s:%s "
                "for training. Evaluation reference is unchanged.",
                start,
                end,
                document.document_id,
                token_start,
                token_end,
            )
        ranges.append((tokens[0], tokens[-1]))

    # Two separate source mentions can touch the same token after alignment.
    # Neither BIO target can represent that distinction. Mask the entire affected
    # mentions instead of merging them or allowing one to overwrite the other.
    owners: dict[int, int] = {}
    conflicts: set[int] = set()
    for entity, (first, last) in enumerate(ranges):
        for token in range(first, last + 1):
            owner = owners.setdefault(token, entity)
            if owner != entity:
                conflicts.update((owner, entity))
    masked_tokens: set[int] = set()
    for entity in sorted(conflicts):
        first, last = ranges[entity]
        masked_tokens.update(range(first, last + 1))
        logger.warning(
            "NER token span %s:%s in document %s conflicts with another mention; "
            "masked from training loss. Evaluation reference is unchanged.",
            offsets[first][0],
            offsets[last][1],
            document.document_id,
        )

    covered = set()
    for window in windows:
        indexes = window["token_indices"]
        visible = [i for i in indexes if i >= 0]
        labels = [
            0 if i >= 0 and offsets[i][0] < offsets[i][1] else -100 for i in indexes
        ]
        for entity, (first, last) in enumerate(ranges):
            if entity in conflicts:
                continue
            complete = bool(visible) and visible[0] <= first and visible[-1] >= last
            if complete:
                covered.add(entity)
            for position, token in enumerate(indexes):
                if first <= token <= last and offsets[token][0] < offsets[token][1]:
                    labels[position] = (
                        (1 if token == first else 2) if complete else -100
                    )
        for position, token in enumerate(indexes):
            if token in masked_tokens:
                labels[position] = -100
        window["labels"] = labels
    if len(covered) != len(ranges) - len(conflicts):
        raise ValueError(
            f"A location is not fully covered in {document.document_id}; increase window overlap/length"
        )
    return TokenizedDocument(document, offsets, windows)
