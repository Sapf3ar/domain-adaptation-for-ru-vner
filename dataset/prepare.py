"""Prepare OBD records from a Hugging Face snapshot or local scans."""

import gzip
import hashlib
import json
from pathlib import Path

from .records import output_directory, record_of, write_split
from .visibility.build import DATA, REVIEWED_COUNTS, load_labels

SPLITS = {"train": (37239, 327665), "val": (2000, 17511), "test": (3000, 26431)}


def scan_name(name):
    if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Expected a scan basename, got {name!r}")
    return name


def extract_scans(shards: Path, images: Path):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("Snapshot preparation requires PyArrow from the training environment") from exc

    images.mkdir()
    files = sorted(shards.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No VNER Parquet files in {shards}")
    for file in files:
        with pq.ParquetFile(file) as parquet:
            for batch in parquet.iter_batches(batch_size=32, columns=["scan", "image", "sha256"]):
                for row in batch.to_pylist():
                    name = scan_name(row["scan"])
                    content = row["image"]["bytes"]
                    if not content or hashlib.sha256(content).hexdigest() != row["sha256"]:
                        raise ValueError(f"Scan checksum mismatch: {name}")
                    with (images / name).open("xb") as dest:
                        dest.write(content)


def linked_rows(bundle, images, fields, pairs, hashes, expected, *, full, final_images):
    populated = 0
    with gzip.open(bundle, "rt", encoding="utf-8") as file:
        for index, row in enumerate(map(json.loads, file), 1):
            (name,) = row["images"]
            path = images / scan_name(name)
            if not path.is_file():
                raise FileNotFoundError(path)
            pair = row["filename"], name
            if full and (digest := hashes.pop(pair, None)) is not None:
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Reviewed scan checksum mismatch: {path}")
            record = record_of(row["target"])
            if list(record) != [k for k in fields if full or k in record]:
                raise ValueError(f"{bundle.name}:{index} unexpected field names or order")
            if not full and not row.get("prompt"):
                raise ValueError(f"{bundle.name}:{index} missing selective prompt")
            pairs.append(pair)
            row["images"] = [str(final_images / name)]
            populated += sum(value is not None for value in record.values())
            yield row
    if (len(pairs), populated) != expected:
        raise ValueError(f"{bundle.name} expected {expected}, found {(len(pairs), populated)}")


def unpack(images: Path | None, output: Path, data: Path = DATA, *, snapshot: Path | None = None):
    if snapshot is not None:
        data = snapshot / "labels"
    elif images is None:
        raise ValueError("Provide a dataset snapshot or local scans")
    else:
        images = images.resolve(strict=True)
    fields = json.loads((data / "fields.json").read_text(encoding="utf-8"))
    prompt = (data / "prompt.txt").read_text(encoding="utf-8")
    if len(set(fields)) != 23:
        raise ValueError("Expected 23 distinct OBD fields")
    hashes = {}
    for pair, labels in load_labels(data).items():
        (hashes[pair],) = {label["source_hash"] for label in labels.values()}
    seen = set()
    with output_directory(output) as stage:
        final_images = images
        if snapshot is not None:
            images = stage / "images"
            extract_scans(snapshot / "vner", images)
            final_images = output.resolve() / "images"
        for split, expected in SPLITS.items():
            variants = ("", "_askref", "_reviewed") if split == "train" else ("", "_askref")
            for variant in variants:
                name = split + variant + ".jsonl"
                pairs = []
                bundle = data / (name + ".gz")
                counts = REVIEWED_COUNTS if variant == "_reviewed" else expected
                rows = linked_rows(
                    bundle,
                    images,
                    fields,
                    pairs,
                    hashes if split == "train" else {},
                    counts,
                    full=not variant,
                    final_images=final_images,
                )
                size = write_split(stage / name, rows, fields, prompt)
                if not variant:
                    order = pairs
                    names = {path for _, path in pairs}
                    if len(names) != size or names & seen:
                        raise ValueError(f"{name} contains repeated scans")
                    seen.update(names)
                elif pairs != order:
                    raise ValueError(f"{name} order differs from {split}.jsonl")
                print(name, *counts)
        if hashes:
            raise ValueError(f"{len(hashes)} reviewed scans missing from training split")
