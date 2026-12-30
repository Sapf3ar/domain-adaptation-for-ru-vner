"""Rebuild the reviewed VNER training view from the packaged index and field labels."""

import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

DATA = Path(__file__).resolve().parents[1]
PRESENT = {"absent": False, "visible": True, "illegible": True, "ambiguous": None}
REVIEWED_COUNTS = (37239, 327731)
FIELD = re.compile(r'^\s*"([^"]+)":')


def load_labels(data=DATA):
    labels = defaultdict(dict)
    counts = Counter()
    with gzip.open(data / "visibility/labels.jsonl.gz", "rt", encoding="utf-8") as file:
        for label in map(json.loads, file):
            status = label["status"]
            key = label["record"], label["scan"]
            field = label["field"]
            if label["split"] != "train" or field in labels[key]:
                raise ValueError(f"Unexpected split or duplicate for {key} {field}")
            if label["present"] is not PRESENT[status]:
                raise ValueError(f"Invalid presence label for {key} {field}")
            if (label["text"] is not None) != (status == "visible"):
                raise ValueError(f"Invalid reading for {key} {field}")
            if ("target" in label) == ("omit_reason" in label):
                raise ValueError(f"Expected a target or exclusion reason for {key} {field}")
            if status == "absent":
                if label["target"] is not None:
                    raise ValueError(f"Nonempty target for an absent field at {key} {field}")
            elif "target" in label and (status != "visible" or not label["target"]):
                raise ValueError(f"Unsupported supervision for {key} {field}")
            counts[status] += 1
            labels[key][field] = label
    if len(labels) != 434 or counts != dict(visible=135, absent=358, illegible=32, ambiguous=60):
        raise ValueError(f"Unexpected review coverage: {len(labels)} scans, {counts}")
    return labels


def reviewed_rows(data=DATA):
    labels = load_labels(data)
    lines = (data / "prompt.txt").read_text(encoding="utf-8").splitlines()
    template = [(m[1] if (m := FIELD.match(line)) else None, line) for line in lines]
    keys = json.loads((data / "fields.json").read_text(encoding="utf-8"))
    if [k for k, _ in template if k] != keys:
        raise ValueError("Field descriptions and schema disagree")
    pages = added = blanks = populated = 0
    with gzip.open(data / "train.jsonl.gz", "rt", encoding="utf-8") as file:
        for row in map(json.loads, file):
            (scan,) = row["images"]
            (record,) = json.loads(row["target"])["entities"]
            page = row["filename"], scan
            reviewed = labels.pop(page, {})
            for field, label in reviewed.items():
                if record[field] is not None:
                    raise ValueError(f"Review would overwrite an indexed value at {page} {field}")
                if "target" in label:
                    if (
                        field == "departure_date"
                        and label["target"]
                        and (record["death_date"] or record["departure_reason"] == "жив")
                    ):
                        raise ValueError(f"Conflicting departure date at {page}")
                    record[field] = label["target"]
                    added += label["target"] is not None
            target = {
                k: record[k]
                for k in keys
                if record[k] is not None or (k in reviewed and reviewed[k]["status"] == "absent")
            }
            if not target:
                raise ValueError(f"Empty training target for {page}")
            row["target"] = json.dumps({"entities": [target]}, ensure_ascii=False)
            row["prompt"] = "\n".join(line for k, line in template if k is None or k in target)
            pages += 1
            blanks += sum(v is None for v in target.values())
            populated += sum(v is not None for v in target.values())
            yield row
    if labels or (pages, populated) != REVIEWED_COUNTS or (added, blanks) != (66, 358):
        raise ValueError(
            f"Review mismatch: {len(labels)} unmatched, {pages=}, {populated=}, {added=}, {blanks=}"
        )


def build(output: Path, data: Path = DATA):
    """Rebuild the reviewed split without modifying packaged files."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / "train_reviewed.jsonl.gz"
        with gzip.GzipFile(pending, "wb", mtime=0) as bundle:
            for row in reviewed_rows(data):
                bundle.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        pending.rename(output)
