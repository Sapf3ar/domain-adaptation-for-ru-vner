"""Common format for training splits, prompts and field lists."""

import json
from collections.abc import Iterable
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory


def sidecar(path: Path, suffix: str) -> Path:
    return path.with_name(path.name + suffix)


def read_jsonl(path: Path, limit: int = 0) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return list(map(json.loads, islice(file, limit or None)))


def write_split(path: Path, rows: Iterable[dict], keys: list[str], prompt: str) -> int:
    count = 0
    with path.open("x", encoding="utf-8") as file:
        for count, row in enumerate(rows, 1):
            print(json.dumps(row, ensure_ascii=False), file=file)
    sidecar(path, ".keys.json").write_text(json.dumps(keys, ensure_ascii=False, indent=2), encoding="utf-8")
    sidecar(path, ".prompt.txt").write_text(prompt, encoding="utf-8")
    return count


class Split:
    """A JSONL file of examples, with optional shared prompt and key list."""

    def __init__(self, path: Path, limit: int = 0):
        self.path = path
        self.rows = read_jsonl(path, limit)
        if not self.rows:
            raise ValueError(f"{path} contains no examples")
        prompt = sidecar(path, ".prompt.txt")
        keys = sidecar(path, ".keys.json")
        self.prompt = prompt.read_text(encoding="utf-8") if prompt.exists() else ""
        self.keys = json.loads(keys.read_text(encoding="utf-8")) if keys.exists() else []

    def prompt_of(self, row: dict) -> str:
        text = row.get("prompt") or self.prompt
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Missing prompt for {row['filename']} in {self.path}")
        return text


def record_of(target: str) -> dict:
    """Read the single record from a card response or a flat list response."""
    obj = json.loads(target)
    if isinstance(obj, dict) and "entities" in obj:
        items = obj["entities"]
        if not isinstance(items, list) or len(items) != 1:
            raise ValueError("Expected a single record in entities")
        obj = items[0]
    if (
        not isinstance(obj, dict)
        or not obj
        or any(value is not None and not isinstance(value, str) for value in obj.values())
    ):
        raise ValueError("Expected a nonempty record with string or null values")
    return obj


@contextmanager
def output_directory(output: Path):
    """Publish a new output directory only after all checks pass."""
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        yield stage
        stage.rename(output)
