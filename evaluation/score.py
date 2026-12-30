"""Score one prediction per record and compare models by resampling whole scans."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from dataset.records import Split, read_jsonl, record_of
from utils.normalization import _norm_entity
from utils.similarity import distance

from .replies import read_predictions

METRICS = ("f1", "cer_all")


def summarize(keys, totals):
    fields = {
        key: dict(support=gold, f1=2 * tp / (gold + pred), cer_all=edits / chars)
        for key, (tp, gold, pred, edits, chars) in zip(keys, totals, strict=True)
        if gold
    }
    point = {m: fmean(f[m] for f in fields.values()) for m in METRICS} if fields else {}
    return point, fields


def scores(rows, predictions, keys, exclude, review):
    """Count matches, reference and predicted values, edits and reference characters."""
    pages = defaultdict(lambda: [[0] * 5 for _ in keys])
    filled = Counter()
    records = reviewed = bad = 0
    for row, pred in zip(rows, predictions, strict=True):
        name, page = row["filename"], tuple(row["images"])
        if name != pred["filename"] or [Path(p).name for p in page] != [
            Path(p).name for p in pred["image_paths"]
        ]:
            raise ValueError(f"Prediction and reference differ at {name}")
        if exclude.intersection(page):
            continue
        records += 1
        bad += pred.get("parsed") is False
        ref = record_of(row["target"])
        hyp = {k: v for item in pred["entities"] for k, v in item.items()}
        mask = review.get(name, {})
        reviewed += bool(mask)
        for key, counts in zip(keys, pages[page], strict=True):
            x = _norm_entity(key, ref.get(key))
            y = _norm_entity(key, str(hyp[key])) if hyp.get(key) is not None else None
            counts[0] += x is not None and x == y
            counts[1] += x is not None
            counts[2] += y is not None
            if x:
                counts[3] += distance(x, y or "")
                counts[4] += len(x)
            if key in mask:
                filled[mask[key]] += y is not None
    totals = [list(map(sum, zip(*field))) for field in zip(*pages.values())]
    point, fields = summarize(keys, totals) if pages else ({}, {})
    if not fields:
        raise ValueError("No reference values remain to score")
    result = dict(records=records, bad=bad, point=point, fields=fields)
    frequent = [f["f1"] for f in fields.values() if f["support"] >= 30]
    result.update(frequent_types=len(frequent), frequent_macro_f1=fmean(frequent) if frequent else None)
    if review:
        result.update(reviewed=reviewed, false_fills=filled[False], retained=filled[True])
    return result, list(pages.values())


def intervals(results, pages, keys, baseline, draws, seed):
    import numpy as np

    # Each draw uses the same page multiplicities for all models and fields.
    counts = np.stack(pages, axis=1)
    n = len(counts)
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, draws, 100):
        weights = [
            np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(min(100, draws - start))
        ]
        totals = np.asarray(weights, dtype=float) @ counts.reshape(n, -1)
        for draw in totals.reshape(-1, *counts.shape[1:]).tolist():
            points = [summarize(keys, model)[0] for model in draw]
            if all(points):
                samples.append([[point[m] for m in METRICS] for point in points])
    if not samples:
        raise ValueError("No supported fields in any bootstrap draw")
    boot = np.asarray(samples)
    base = list(results).index(baseline)
    for i, (name, result) in enumerate(results.items()):
        if i == base:
            continue
        diff = boot[:, i] - boot[:, base]
        lo, hi = np.percentile(diff, [2.5, 97.5], axis=0)
        result[f"delta_vs_{baseline}"] = {
            m: dict(point=result["point"][m] - results[baseline]["point"][m], lo=lo[j], hi=hi[j])
            for j, m in enumerate(METRICS)
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pred", required=True, nargs="+", metavar="NAME=FILE")
    parser.add_argument("--baseline")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude", type=Path, help="Omit scans in this training JSONL")
    parser.add_argument(
        "--review", type=Path, help="JSONL mapping each filename to reviewed field presence"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    split = Split(args.data)
    ids = {row["filename"] for row in split.rows}
    if not split.keys or len(ids) != len(split.rows):
        parser.error("Expected field keys and unique record IDs")
    exclude = {p for row in read_jsonl(args.exclude) for p in row["images"]} if args.exclude else set()
    review = {}
    for row in read_jsonl(args.review) if args.review else []:
        name, mask = row["filename"], row["fill"]
        if (
            name not in ids
            or name in review
            or not mask
            or mask.keys() - set(split.keys)
            or any(type(v) is not bool for v in mask.values())
        ):
            parser.error(f"Invalid review for {name}")
        review[name] = mask
    results, pages = {}, []
    for spec in args.pred:
        name, _, path = spec.partition("=")
        if not name or not path or name in results:
            parser.error("Use a unique NAME=FILE for each prediction set")
        results[name], counts = scores(
            split.rows, read_predictions(Path(path)), split.keys, exclude, review
        )
        pages.append(counts)
    if args.baseline:
        if args.baseline not in results or args.n_boot < 1:
            parser.error("Expected a named baseline and a positive number of bootstrap draws")
        intervals(results, pages, split.keys, args.baseline, args.n_boot, args.seed)
    output = json.dumps(results, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
