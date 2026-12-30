"""Sample and repeat training splits without sharing scans across sources."""

import random
from pathlib import Path

from .records import Split, output_directory, write_split


def add_arguments(parser):
    parser.add_argument(
        "--part",
        nargs=3,
        action="append",
        required=True,
        metavar=("JSONL", "COUNT", "COPIES"),
        help="Repeat this option for each split. A count of zero uses all rows.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260929)


def prepare(part, output, seed):
    rng = random.Random(seed)
    rows, keys, owners = [], {}, {}
    for path, count, copies in part:
        split = Split(Path(path))
        count, copies = int(count), int(copies)
        if not 0 <= count <= len(split.rows) or copies < 1:
            raise ValueError(f"Invalid count or copies for {path} ({len(split.rows)} available)")
        selected = rng.sample(split.rows, count) if 0 < count < len(split.rows) else split.rows
        for row in selected:
            row["prompt"] = split.prompt_of(row)
            for image in row["images"]:
                owner = owners.setdefault(Path(image).resolve(), path)
                if owner != path:
                    raise ValueError(f"Shared image in {owner} and {path}: {image}")
        rows.extend(selected * copies)
        keys.update(dict.fromkeys(split.keys))
    rng.shuffle(rows)
    with output_directory(output) as stage:
        write_split(stage / "train.jsonl", rows, list(keys), "")
    print(f"{len(rows)} training rows across {len(owners)} images")
