"""Read VNER and transcription examples without decoding images ahead of time."""

import json
import random
from pathlib import Path

from dataset.records import Split, record_of
from utils.vision import NO_THINKING, size_image, user_message


def verified_fields(row: dict) -> dict | None:
    """Read both historical encodings before Arrow can fill missing keys with nulls."""
    fields = row.get("verified_fields")
    if row.get("verified_json") is not None:
        legacy = json.loads(row["verified_json"])
        if fields is not None and legacy != fields:
            raise ValueError("Conflicting verification metadata")
        fields = legacy
    if fields is not None:
        record = record_of(row["target"])
        if not isinstance(fields, dict) or not fields or not fields.items() <= record.items():
            raise ValueError("Verified fields must match a nonempty subset of the target")
    return fields


def training_rows(path: Path, *, verified_only=False, images=None, limit=0, grpo=False):
    """Use one representation for both trainers, including explicit reviewed nulls."""
    split = Split(path, limit)
    rows = []
    for row in split.rows:
        paths = row.get("images")
        if not isinstance(paths, list) or not paths or any(not isinstance(p, str) or not p for p in paths):
            raise ValueError(f"{path} requires a list of image paths on each row")
        if not isinstance(row.get("target"), str) or not row["target"].strip():
            raise ValueError(f"{path} requires nonempty target strings")
        if images:
            paths = [str(images / Path(p).name) for p in paths]
        if any(not Path(p).is_file() for p in paths):
            raise ValueError(f"Missing scan for {row['filename']} in {path}")
        verified = verified_fields(row)
        if verified_only and verified is None:
            raise ValueError(f"Missing verified fields for {row['filename']} in {path}")
        target = row["target"]
        if verified is not None:
            target = json.dumps(json.loads(target), ensure_ascii=False)
        if grpo:
            record_of(target)
        rows.append(
            dict(
                image_paths=paths,
                text=split.prompt_of(row),
                target=target,
                verified=json.dumps(verified, ensure_ascii=False) if verified else None,
                neighbors=json.dumps(row.get("neighbor_values") or {}, ensure_ascii=False),
            )
        )
    return rows


def training_dataset(rows, max_pixels, *, grpo=False, seed=0):
    from datasets import Dataset

    if grpo:
        rows = rows.copy()
        random.Random(seed).shuffle(rows)

    def inputs(batch):
        images = [[size_image(path, max_pixels) for path in pages] for pages in batch["image_paths"]]
        prompts = [
            user_message(text, len(pages)) for text, pages in zip(batch["text"], images, strict=True)
        ]
        result = dict(images=images, prompt=prompts, verified=batch["verified"], target=batch["target"])
        if grpo:
            result["neighbors"] = batch["neighbors"]
        else:
            result["chat_template_kwargs"] = [NO_THINKING] * len(images)
            result["completion"] = [
                [{"role": "assistant", "content": [{"type": "text", "text": text}]}]
                for text in batch["target"]
            ]
        return result

    return Dataset.from_list(rows).with_transform(inputs)
