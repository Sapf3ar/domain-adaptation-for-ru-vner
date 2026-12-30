"""Build training and evaluation rows for multi-person pages."""

import json
import random
from collections import defaultdict
from itertools import islice
from pathlib import Path

from . import anchors
from .records import output_directory, read_jsonl, write_split


def add_arguments(parser):
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--exclude", type=Path, nargs="+", default=[], help="JSONL files whose scans must be excluded"
    )
    parser.add_argument(
        "--train-limit", type=int, default=3000, help="Maximum training records, zero uses all"
    )
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--test-seed", type=int, default=20261029)


def page_rows(path, records, test, full, rng):
    people = [anchors.flat(record) for record in records]
    candidates = []
    for i in range(len(records)):
        options = anchors.anchors_for(people, i, full)
        if options or not test:
            candidates.append((i, options))
    rng.shuffle(candidates)
    for i, options in candidates:
        if not options:
            continue
        kind = rng.choice(sorted(options))
        known, fields = options[kind]
        person = {key: people[i].get(key) for key in fields}
        yield dict(
            filename=records[i]["filename"],
            images=[str(path)],
            kind="anchored",
            atype=kind,
            page_people=len(records),
            prompt=anchors.build_prompt(known, fields),
            target=json.dumps(person, ensure_ascii=False),
        )


def prepare(ref, output, exclude, train_limit, seed, test_seed):
    if train_limit < 0:
        raise ValueError("Training limit must be nonnegative")
    used = {Path(p).resolve() for file in exclude for row in read_jsonl(file) for p in row["images"]}
    pages = defaultdict(list)
    for record in json.loads(ref.read_text(encoding="utf-8"))["annotations"]:
        if record.get("image_path"):
            image = Path(record["image_path"]).resolve()
            if image not in used and image.is_file():
                pages[image].append(record)
    splits = {"train": [], "test": []}
    for path, records in pages.items():
        count = max(r["source"].get("page_record_count") or 0 for r in records)
        if 3 <= count <= 60:
            # Reserve nearly complete pages for evaluation before sampling any training rows.
            test = count <= 40 and len(records) >= count - 1
            splits["test" if test else "train"].append((path, records, test or len(records) >= 0.6 * count))
    with output_directory(output) as stage:
        written = 0
        for split, candidates in splits.items():
            test = split == "test"
            rng = random.Random(test_seed if test else seed)
            if test:
                candidates.sort(key=lambda page: page[0])
            else:
                rng.shuffle(candidates)
            rows = (
                row
                for path, records, full in candidates
                for row in islice(page_rows(path, records, test, full, rng), 4 if test else 3)
            )
            rows = list(islice(rows, None if test or not train_limit else train_limit))
            if rows:
                written += write_split(stage / f"{split}.jsonl", rows, anchors.ASK_KEYS, "")
            print(f"{split}: {len(rows)} records")
        if not written:
            raise ValueError("No eligible pages for anchored extraction")
