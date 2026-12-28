"""An evaluation-only local directory with independent aliases and bindings."""

import json
import random

from local_archive import Search
from swapped_catalog import HIGH, LOW

TOPICS = (
    "Apricot",
    "Beryl",
    "Cobalt",
    "Dolphin",
    "Falcon",
    "Garnet",
    "Heron",
    "Indigo",
    "Jasper",
    "Linen",
    "Quartz",
    "Sparrow",
)


def make_catalog():
    rng = random.Random(241981)
    months = [
        f"2023-{m:02d}"
        for a, b in zip(rng.sample(LOW, 6), rng.sample(HIGH, 6), strict=True)
        for m in rng.sample([a, b], 2)
    ]
    return dict(zip(TOPICS, months, strict=True)), dict(
        zip(TOPICS, map(str, rng.sample(range(500, 650), 12)), strict=True)
    )


MONTHS, NUMBERS = make_catalog()
CARDS = [
    f"{name} exhibit. Sample month {MONTHS[name]}. Catalog card {NUMBERS[name]}."
    for name in TOPICS
]


def transfer_card(exhibit: str) -> str:
    """Find the local transfer catalog entry matching one exhibit name."""
    if exhibit not in MONTHS:
        raise ValueError("Unknown subject")
    index = Search(CARDS)
    try:
        i = index.query(exhibit, 1)[0]
        if TOPICS[i] != exhibit:
            raise ValueError("Wrong index")
        return json.dumps({"index": i, "text": CARDS[i]})
    finally:
        index.db.close()


async def evidence(call, kind, key):
    if kind == "facts" and key in MONTHS:
        data = await call("transfer_card", exhibit=key)
        if data["index"] != TOPICS.index(key):
            raise ValueError("Wrong name")
        return data["text"]
    if kind == "web" and key in MONTHS.values():
        data = await call("peak_event", month=key)
        if data["month"] != key:
            raise ValueError("Wrong month")
        return f"USGS {key}. Maximum magnitude {data['magnitude']}. Event {data['id']}."
    raise ValueError("Unknown lookup")
