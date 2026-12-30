"""Reconstruct OBD handwritten text crops from the original scans."""

import gzip
import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from ..records import output_directory


def render(image, row, mode, path):
    x, y, right, bottom = row["box"]
    height = bottom - y
    if mode == "tight":
        crop = image.crop((x, y, right, bottom))
        scale = min(144 / height, 1440 / crop.width)
        size = (max(1, round(scale * crop.width)), max(1, round(scale * height)))
        crop = ImageOps.expand(crop.resize(size, Image.Resampling.LANCZOS), 12, "white")
    else:
        dx, dy = (3 * height, round(0.55 * height)) if mode == "line" else (5 * height, 2 * height)
        left, top = max(0, x - dx), max(0, y - dy)
        crop = image.crop((left, top, min(image.width, right + dx), min(image.height, bottom + dy)))
        scale = min(130 / height, 1536 / crop.width, 680 / crop.height)
        size = (round(scale * crop.width), round(scale * crop.height))
        crop = ImageOps.expand(crop.resize(size, Image.Resampling.LANCZOS), 9, "white")
        frame = (
            round((x - left) * scale) + 4,
            round((y - top) * scale) + 4,
            round((right - left) * scale) + 13,
            round((bottom - top) * scale) + 13,
        )
        ImageDraw.Draw(crop).rectangle(frame, outline="#db2424", width=3)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jpg":
        crop.save(path, quality=93)
    elif row["source"] == "pilot":
        crop.save(path)
    else:
        crop.save(path, compress_level=2)


def prepare(images: Path, output: Path):
    folder = Path(__file__).resolve().parent
    prompt = (folder / "prompt.txt").read_text(encoding="utf-8")
    scans = defaultdict(list)
    with gzip.open(folder / "labels.jsonl.gz", "rt", encoding="utf-8") as file:
        for row in map(json.loads, file):
            scans[row["scan"]].append(row)

    seen = {}
    with output_directory(output) as stage, ExitStack() as stack:
        files = {}
        for split in ("train", "held", "extra"):
            dest = stage / (split + ".jsonl")
            files[split] = stack.enter_context(dest.open("w", encoding="utf-8"))
            (stage / (split + ".jsonl.prompt.txt")).write_text(prompt, encoding="utf-8")
        for scan, rows in scans.items():
            path = images / Path(scan).name
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as src:
                image = src.convert("RGB")
            for row in rows:
                split = row["split"]
                if digest != row["source_hash"] or seen.setdefault(digest, split) != split:
                    raise ValueError(f"Checksum or split mismatch for {scan}")
                for mode, name in row["views"].items():
                    target = stage / "clips" / Path(name).name
                    render(image, row, mode, target)
                    instruction = prompt
                    if mode != "tight":
                        instruction = prompt.replace("на этом фрагменте", "внутри красной рамки")
                    example = dict(
                        filename=target.stem,
                        images=[str((output / target.relative_to(stage)).resolve())],
                        prompt=instruction,
                        target=row["text"],
                    )
                    print(json.dumps(example, ensure_ascii=False), file=files[split])
