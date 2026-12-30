"""GRPO reward for values and abstentions on single records and lists."""

import json

from dataset.records import record_of
from utils.normalization import _norm_entity
from utils.similarity import anls


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def prediction(text: str, nested: bool, allowed: set[str]) -> dict | None:
    try:
        obj = json.loads(text, object_pairs_hook=unique_object)
    except ValueError:
        return None
    if nested:
        if not isinstance(obj, dict) or set(obj) != {"entities"}:
            return None
        items = obj["entities"]
        if not isinstance(items, list) or len(items) != 1:
            return None
        obj = items[0]
    if not isinstance(obj, dict) or obj.keys() - allowed:
        return None
    if any(v is not None and not isinstance(v, str) for v in obj.values()):
        return None
    return obj


def field_reward(text, target, verified=None, neighbors=None, *, supervise_blanks=False):
    """Average visible and blank scores separately so many filled fields cannot hide false fills."""
    record = record_of(target)
    pred = prediction(text, "entities" in json.loads(target), set(record))
    if pred is None:
        return 0.0
    visible, blanks = [], []
    for key, value in (verified if verified is not None else record).items():
        if value is None and verified is None and not supervise_blanks:
            continue
        gold = _norm_entity(key, value)
        answer = _norm_entity(key, pred.get(key))
        if gold is None:
            blanks.append(1.0 if answer is None else -1.0)
        elif answer is None:
            visible.append(0.0)
        elif answer != gold and any(answer == _norm_entity(key, v) for v in (neighbors or {}).get(key, [])):
            visible.append(-1.0)
        else:
            visible.append(anls(gold, answer))
    groups = [sum(values) / len(values) for values in (visible, blanks) if values]
    return sum(groups) / len(groups) if groups else 0.0


def extraction_reward(completions, target, verified, neighbors, *, supervise_blanks=False, **kwargs):
    scores = []
    for reply, gold, labels, nearby in zip(completions, target, verified, neighbors, strict=True):
        text = reply[0]["content"] if isinstance(reply, list) else reply
        scores.append(
            field_reward(
                text,
                gold,
                json.loads(labels) if labels else None,
                json.loads(nearby),
                supervise_blanks=supervise_blanks,
            )
        )
    return scores
