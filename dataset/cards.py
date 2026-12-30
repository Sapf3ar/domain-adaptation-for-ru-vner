"""Clean single-person references and build stratified VNER splits."""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from .records import output_directory, write_split

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
PROVENANCE = {"source_name", "source_fund", "source_inventory", "source_file"}
JUNK_VALUES = {
    "null",
    "none",
    "nan",
    "n/a",
    "-",
    "--",
    "---",
    "?",
    "??",
    "",
    "нет данных",
    "не установлено",
    "неизвестно",
}


def clean_values(entities):
    """Keep the last usable value for each field, including partial dates."""
    values = {}
    for item in entities:
        for key, raw in item.items():
            value = str(raw).strip()
            if key in PROVENANCE or value.lower() in JUNK_VALUES or re.fullmatch(r"[_.\s-]+", value):
                continue
            values[key] = value
    return values


def read_cards(refs, images=None):
    """Deduplicate by ID and image content before assigning any split."""
    cards, ids, skipped = {}, set(), Counter()
    for path in refs:
        annotations = json.loads(path.read_text(encoding="utf-8"))["annotations"]
        for row in annotations:
            name = row["filename"]
            if name in ids:
                skipped["duplicate ID"] += 1
                continue
            if (row["source"].get("page_record_count") or 1) > 1:
                raise ValueError(f"{name} has multiple people. Use the lists command.")
            stored = row.get("image_path")
            image = images / Path(stored).name if images and stored else Path(stored or "")
            if not image.is_file():
                skipped["missing image"] += 1
                continue
            values = clean_values(row["entities"])
            if not values:
                skipped["empty record"] += 1
                continue
            ids.add(name)
            with image.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").digest()
            if digest in cards:
                skipped["duplicate scan"] += 1
                if len(cards[digest]["values"]) >= len(values):
                    continue
            cards[digest] = dict(
                filename=name,
                image=str(image.resolve()),
                values=values,
                doc_type=row["source"]["doc_type"],
                surname=values.get("last_name", "?"),
            )
    print(f"{len(cards)} unique cards. Skipped {dict(skipped)}")
    return list(cards.values())


def take(cards, count, rng):
    """Largest-remainder allocation across joint document-type and surname strata."""
    if not count:
        return [], cards
    groups = defaultdict(list)
    for row in cards:
        groups[row["doc_type"], row["surname"]].append(row)
    for group in groups.values():
        rng.shuffle(group)
    quotas = {key: count * len(group) / len(cards) for key, group in groups.items()}
    sizes = {key: int(q) for key, q in quotas.items()}
    order = sorted(groups, key=lambda k: sizes[k] - quotas[k])
    for key in order[: count - sum(sizes.values())]:
        sizes[key] += 1
    selected, remaining = [], []
    for key, group in groups.items():
        selected.extend(group[: sizes[key]])
        remaining.extend(group[sizes[key] :])
    return selected, remaining


def split_cards(cards, val, test, cap_surname, seed):
    if min(test, val, cap_surname) < 0 or val + test >= len(cards):
        raise ValueError("Check split sizes and surname cap. Training needs at least one card.")
    rng = random.Random(seed)
    held, remaining = take(cards, test, rng)
    validation, train = take(remaining, val, rng)
    if cap_surname:
        groups = defaultdict(list)
        for row in train:
            groups[row["surname"]].append(row)
        train = []
        for group in groups.values():
            rng.shuffle(group)
            train.extend(group[:cap_surname])
    rng.shuffle(train)
    return {"train": train, "val": validation, "test": held}


@lru_cache(maxsize=1)
def prompt_parts():
    template = (PROMPTS / "card.txt").read_text(encoding="utf-8")
    hints = json.loads((PROMPTS / "obd_entity_hints_v2.json").read_text(encoding="utf-8"))
    suffix = (PROMPTS / "obd_sota_suffix.txt").read_text(encoding="utf-8").strip()
    return template.replace("{suffix}", suffix), hints


def build_prompt(keys):
    template, hints = prompt_parts()
    fields = []
    for key in keys:
        hint = f" — {hints[key]}" if key in hints else ""
        fields.append(f'    "{key}": строка или null{hint}')
    return template.replace("{fields}", "\n".join(fields))


def examples(rows, keys, selective, extra_probability, rng):
    for row in rows:
        values = row["values"]
        requested = set(keys)
        if selective:
            requested.intersection_update(values)
            absent = [key for key in keys if key not in requested]
            if absent and rng.random() < extra_probability:
                requested.update(rng.sample(absent, rng.randint(1, min(2, len(absent)))))
        if not requested:
            raise ValueError(f"No supported fields for {row['filename']}. Lower --min-support.")
        record = {key: values.get(key) for key in keys if key in requested}
        example = dict(
            filename=row["filename"],
            images=[row["image"]],
            target=json.dumps({"entities": [record]}, ensure_ascii=False),
        )
        if selective:
            example["prompt"] = build_prompt(record)
        yield example


def add_arguments(parser):
    parser.add_argument("--refs", nargs="+", required=True, type=Path)
    parser.add_argument("--images", type=Path, help="Look up relocated scans by basename")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test", type=int, default=3000)
    parser.add_argument("--val", type=int, default=2000)
    parser.add_argument(
        "--cap-surname", type=int, default=1000, help="Training cap per surname, zero disables"
    )
    parser.add_argument("--min-support", type=int, default=100)
    parser.add_argument(
        "--extra-probability",
        type=float,
        default=0.25,
        help="Sample one or two unindexed fields on selective training rows",
    )
    parser.add_argument("--seed", type=int, default=20260921)


def prepare(refs, images, output, test, val, cap_surname, min_support, extra_probability, seed):
    if min_support < 1 or not 0 <= extra_probability <= 1:
        raise ValueError("Expected positive field support and a probability in [0, 1]")
    splits = split_cards(read_cards(refs, images), val, test, cap_surname, seed)
    support = Counter(k for row in splits["train"] for k in row["values"])
    keys = [k for k, count in support.items() if count >= min_support]
    if not keys:
        raise ValueError("No fields meet --min-support")
    prompt = build_prompt(keys)
    with output_directory(output) as stage:
        for name, rows in splits.items():
            if not rows:
                continue
            for suffix in ("", "_askref"):
                data = examples(
                    rows,
                    keys,
                    bool(suffix),
                    extra_probability if name == "train" else 0,
                    random.Random(seed),
                )
                write_split(stage / f"{name}{suffix}.jsonl", data, keys, prompt)
            print(f"{name}: {len(rows)} cards, {len(keys)} fields")
