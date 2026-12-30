"""Canonical values shared by field scoring and GRPO."""

import re

_DASHES = {ord(c): "-" for c in "–—‒−"}  # en/em/figure/minus → hyphen
_QUOTES = {ord(c): '"' for c in "«»“”‟„‹›"}  # guillemets/curly → straight


def _normalize(value: str | None) -> str | None:
    """Normalize spaces, case, punctuation and trailing uncertainty markers."""
    if value is None or value == "null":
        return None
    value = value.translate(_DASHES).translate(_QUOTES)
    value = re.sub(r"\s*\[\?\]\s*$", "", value)  # drop trailing "[?]" uncertainty marker
    value = re.sub(r"\s*-\s*", "-", value)  # collapse spaces around a hyphen
    value = re.sub(r"\s+", " ", value).strip()  # collapse internal whitespace
    if not value:
        return None
    return value.lower()


def _date_key(value: str) -> str:
    """Drop masked components so «__.__.1908» matches «1908»."""
    parts = [p for p in re.split(r"[.\s]+", value) if p and not set(p) <= {"_"}]
    return ".".join(parts) if parts else value


_UNIT_ABBR = {
    "сп": "стрелковый полк",
    "сд": "стрелковая дивизия",
    "сбр": "стрелковая бригада",
    "мсп": "мотострелковый полк",
    "мсд": "мотострелковая дивизия",
    "ап": "артиллерийский полк",
    "тп": "танковый полк",
    "тбр": "танковая бригада",
    "кп": "кавалерийский полк",
    "кд": "кавалерийская дивизия",
    "гв": "гвардейский",
    "осб": "отдельный стрелковый батальон",
    "обс": "отдельный батальон связи",
    "орб": "отдельный разведывательный батальон",
    "зсп": "запасной стрелковый полк",
    "вдд": "воздушно-десантная дивизия",
    "сапб": "саперный батальон",
    "мбр": "механизированная бригада",
    "ср": "стрелковая рота",
    "сб": "стрелковый батальон",
    "бао": "батальон аэродромного обслуживания",
    "стр": "стрелковый",
    "арт": "артиллерийский",
    "кав": "кавалерийский",
    "мех": "механизированный",
    "див": "дивизия",
    "бр": "бригада",
    "бат": "батальон",
    "отд": "отдельный",
    "зен": "зенитный",
    "инж": "инженерный",
}
_RANK_ABBR = {
    "ст": "старший",
    "мл": "младший",
    "серж": "сержант",
    "л-т": "лейтенант",
    "лейт": "лейтенант",
    "кр-ц": "красноармеец",
    "красн": "красноармеец",
    "ефр": "ефрейтор",
    "м-р": "майор",
    "к-н": "капитан",
    "подполк": "подполковник",
    "полк": "полковник",
    "ген": "генерал",
    "рядов": "рядовой",
}


def _abbr_expander(table: dict[str, str]):
    pattern = re.compile(
        r"(?<![а-яё])(" + "|".join(sorted(map(re.escape, table), key=len, reverse=True)) + r")\.?(?![а-яё])"
    )

    def expand(value: str) -> str:
        out = pattern.sub(lambda m: table[m.group(1)], value)
        return re.sub(r"\s+", " ", out).strip()

    return expand


_ENTITY_CANON = {
    "birth_date": _date_key,
    "departure_date": _date_key,
    "death_date": _date_key,
    "capture_date": _date_key,
    "conscription_date": _date_key,
    "document_date": _date_key,
    "unit": _abbr_expander(_UNIT_ABBR),
    "rank": _abbr_expander(_RANK_ABBR),
}


def _norm_entity(entity_name: str, value: str | None) -> str | None:
    n = _normalize(value)
    if n is None:
        return None
    fn = _ENTITY_CANON.get(entity_name)
    return fn(n) if fn else n
