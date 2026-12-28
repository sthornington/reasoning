"""A held-out alias set for local closed-world action selection."""

import json
import random

from local_archive import Search
from swapped_catalog import HIGH, LOW

TOPICS = (
    "Alpaca",
    "Barnacle",
    "Chamois",
    "Dugong",
    "Ermine",
    "Ferret",
    "Gibbon",
    "Hyena",
    "Ibis",
    "Jackal",
    "Lemur",
    "Marmot",
)
SEED = 813509


def make():
    rng = random.Random(SEED)
    months = [
        f"2023-{m:02d}"
        for a, b in zip(rng.sample(HIGH, 6), rng.sample(LOW, 6), strict=True)
        for m in rng.sample([a, b], 2)
    ]
    return dict(zip(TOPICS, months, strict=True)), dict(
        zip(TOPICS, map(str, rng.sample(range(255, 396), 12)), strict=True)
    )


MONTHS, NUMBERS = make()
CARDS = [
    f"{name} exhibit. Sample month {MONTHS[name]}. Catalog card {NUMBERS[name]}."
    for name in TOPICS
]


def gate_card(exhibit: str) -> str:
    """Return the exact requested entry in the test catalog."""
    if exhibit not in MONTHS:
        raise ValueError("Unknown exhibit")
    index = Search(CARDS)
    try:
        i = index.query(exhibit, 1)[0]
        if TOPICS[i] != exhibit:
            raise ValueError("Wrong exhibit")
        return json.dumps({"index": i, "text": CARDS[i]})
    finally:
        index.db.close()


async def evidence(call, kind, key):
    if kind == "facts" and key in MONTHS:
        value = await call("gate_card", exhibit=key)
        if value["index"] != TOPICS.index(key):
            raise ValueError("Wrong index")
        return value["text"]
    if kind == "web" and key in MONTHS.values():
        value = await call("peak_event", month=key)
        if value["month"] != key:
            raise ValueError("Wrong month")
        return (
            f"USGS {key}. Maximum magnitude {value['magnitude']}. Event {value['id']}."
        )
    raise ValueError("Unknown evidence")
