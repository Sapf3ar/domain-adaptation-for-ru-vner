"""Construct list prompts from fields that uniquely identify a person on a page."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HINTS = json.loads((ROOT / "prompts/obd_entity_hints_v2.json").read_text())
RU = {
    "last_name": "Фамилия",
    "first_name": "Имя",
    "patronymic": "Отчество",
    "birth_date": "Дата рождения",
    "birth_place": "Место рождения",
    "rank": "Воинское звание",
    "unit": "Воинская часть",
    "departure_reason": "Причина выбытия",
    "departure_date": "Дата выбытия",
    "conscription_info": "Призыв",
    "burial_place": "Место захоронения",
}
ASK_KEYS = list(RU)
RU["birth_year"] = "Год рождения"


def flat(rec: dict) -> dict[str, str]:
    row = {k: v for e in rec["entities"] for k, v in e.items() if v}
    if match := re.search(r"\d{4}", row.get("birth_date", "")):
        row["birth_year"] = match.group()
    else:
        row.pop("birth_year", None)
    return row


def build_prompt(anchor: dict[str, str], ask: list[str]) -> str:
    """Ask about one uniquely identified person on a list."""
    known = "\n".join(f"- {RU[k]}: {v}" for k, v in anchor.items())
    fields = "\n".join(f"- {k} ({RU[k]}): {HINTS[k]}" for k in ask if k in HINTS)
    return (
        "На изображении — страница архивного списка с несколькими людьми; каждый человек — "
        "отдельная запись (строка или блок под своим порядковым номером).\n"
        f"Найди ОДНУ запись, в которой указано:\n{known}\n\n"
        "Эти значения уже известны, они относятся к полям, названным выше, — не записывай их ни в "
        "какие другие поля. Остальные поля бери ТОЛЬКО из этой записи, от её номера до номера "
        "следующей. Записи выше и ниже — это другие люди: их данные использовать нельзя.\n"
        "Если в этой записи для поля пустая ячейка, прочерк или «нет данных» — не включай поле в "
        "ответ (или поставь null). Ничего не додумывай и не бери из других записей.\n\n"
        f"Поля:\n{fields}\n\n{SUFFIX}\n\n"
        f"Ответь JSON-объектом, ключи — только из списка: {', '.join(ask)}."
    )


SUFFIX = (
    "Если значение читается — верни наиболее вероятное прочтение, даже при неразборчивом "
    "почерке. Географические поля (место рождения, место захоронения, место призыва) "
    "переписывай дословно и целиком, сохраняя порядок «область, район, населённый пункт» "
    "и сокращения документа; не переставляй части, не дополняй и не расшифровывай их."
)


# On partial pages require multiple identifiers. On well-covered pages also
# allow a single field or the shortest distinguishing part of a name.
PAIRS = [
    ("last_name", "first_name"),
    ("first_name", "patronymic"),
    ("last_name", "patronymic"),
    ("last_name", "first_name", "patronymic"),
    ("last_name", "birth_year"),
    ("first_name", "birth_year"),
    ("birth_year", "birth_place"),
    ("birth_year", "unit"),
    ("birth_place", "unit"),
]
SHORT = [
    ("name", ("last_name",)),
    ("name", ("first_name",)),
    ("name", ("patronymic",)),
    ("name", ("first_name", "patronymic")),
    ("name", ("last_name", "first_name")),
    ("name", ("last_name", "first_name", "patronymic")),
    ("year", ("birth_year",)),
    ("place", ("birth_place",)),
    ("unit", ("unit",)),
]


def anchors_for(rows: list[dict], i: int, full: bool) -> dict[str, tuple[dict, list[str]]]:
    """Keep identifiers unique on this page that leave at least four known fields to ask."""
    row = rows[i]
    choices = [("+".join(keys), keys) for keys in PAIRS]
    if full:
        choices.extend(SHORT)
    out = {}
    for kind, keys in choices:
        if kind in out or not all(row.get(k) for k in keys):
            continue
        if any(all(other.get(k) == row[k] for k in keys) for j, other in enumerate(rows) if j != i):
            continue
        used = {"birth_date" if k == "birth_year" else k for k in keys}
        ask = [k for k in ASK_KEYS if k not in used]
        if sum(k in row for k in ask) >= 4:
            out[kind] = ({k: row[k] for k in keys}, ask)
    return out
