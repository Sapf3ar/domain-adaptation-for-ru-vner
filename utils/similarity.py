"""Levenshtein distance for CER and normalized edit similarity for GRPO."""


def distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return len(a) + len(b)
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = row
    return previous[-1]


def anls(a: str, b: str) -> float:
    error = distance(a, b) / max(len(a), len(b), 1)
    return 1.0 - error if error < 0.5 else 0.0
