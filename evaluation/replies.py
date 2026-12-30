"""Parse one card or anchored list record per model reply."""

import json
from pathlib import Path

from dataset.records import read_jsonl


def read_predictions(path: Path):
    if path.suffix == ".jsonl":
        return read_jsonl(path)
    return json.loads(path.read_text(encoding="utf-8"))["annotations"]


def parse_reply(text: str) -> dict | None:
    body = text.rsplit("</think>", 1)[-1].strip()
    if body.startswith("```"):
        body = body.split("```")[1].removeprefix("json").strip()
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or "entities" not in obj:
        return obj if isinstance(obj, dict) else None
    items = obj["entities"]
    if items == []:
        return {}
    return items[0] if isinstance(items, list) and isinstance(items[0], dict) else None


def to_annotation(row: dict, reply: str) -> dict:
    obj = parse_reply(reply)
    return dict(
        filename=row["filename"],
        image_paths=row["images"],
        raw_output=reply,
        entities=[{k: v} for k, v in (obj or {}).items() if v not in (None, "")],
        parsed=obj is not None,
    )
