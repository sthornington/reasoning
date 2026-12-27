"""Separate local catalog for the second year of the evidence experiment."""

import json
import random

from local_archive import Search

TOPICS = ["Amber", "Coral", "Denim", "Gold", "Jade", "Lime", "Mint", "Navy", "Pearl", "Rose", "Silver", "Violet"]


def make(seed):
    rng = random.Random(seed)
    months = rng.sample(range(1, 13), len(TOPICS))
    cards = rng.sample(range(250, 790), len(TOPICS))
    return {
        name: f"2023-{m:02d}" for name, m in zip(TOPICS, months, strict=True)
    }, dict(zip(TOPICS, map(str, cards), strict=True))


MONTHS, NUMBERS = make(723909)
CARDS = [
    f"{name} exhibit. Sample month {month}. Catalog card {NUMBERS[name]}."
    for name, month in MONTHS.items()
]


def lookup_card(exhibit: str) -> str:
    """Retrieve a single card by exhibit name from the independent catalog."""
    name = exhibit
    if name not in MONTHS:
        raise ValueError("Unknown exhibit")
    index = Search(CARDS)
    try:
        row = index.query(name, 1)[0]
        if TOPICS[row] != name:
            raise ValueError("Incorrect database result")
        return json.dumps({"record": row, "text": CARDS[row]})
    finally:
        index.db.close()


async def evidence(call, kind, key):
    if kind == "facts" and key in MONTHS:
        row = await call("lookup_card", exhibit=key)
        if row["record"] != TOPICS.index(key):
            raise ValueError("Unexpected card key")
        return row["text"]
    if kind == "web" and key in MONTHS.values():
        row = await call("peak_event", month=key)
        if row["month"] != key:
            raise ValueError("Unexpected source month")
        return f"USGS {key}. Maximum magnitude {row['magnitude']}. Event {row['id']}."
    raise ValueError("Unrecognized evidence key")
