"""A third catalog kept entirely inside the local tool server."""

import json
import random

from local_archive import Search
from swapped_catalog import HIGH, LOW

TOPICS = (
    "Birchwood",
    "Canyon",
    "Dune",
    "Ember",
    "Forest",
    "Glen",
    "Horizon",
    "Island",
    "Lagoon",
    "Mesa",
    "Orchard",
    "Valley",
)


def catalog():
    rng = random.Random(527381)
    months = []
    for a, b in zip(rng.sample(LOW, 6), rng.sample(HIGH, 6), strict=True):
        months.extend(rng.sample([a, b], 2))
    return dict(zip(TOPICS, [f"2023-{m:02d}" for m in months], strict=True)), dict(
        zip(TOPICS, map(str, rng.sample(range(100, 245), 12)), strict=True)
    )


MONTHS, NUMBERS = catalog()
CARDS = [
    f"{key} exhibit. Sample month {MONTHS[key]}. Catalog card {NUMBERS[key]}."
    for key in TOPICS
]


def paired_exhibit(exhibit: str) -> str:
    """Retrieve one matching catalog entry from the paired exhibits."""
    if exhibit not in MONTHS:
        raise ValueError("Unknown exhibit")
    index = Search(CARDS)
    try:
        i = index.query(exhibit, 1)[0]
        if TOPICS[i] != exhibit:
            raise ValueError("Unknown exhibit")
        return json.dumps({"index": i, "text": CARDS[i]})
    finally:
        index.db.close()


async def evidence(call, kind, key):
    if kind == "facts" and key in MONTHS:
        r = await call("paired_exhibit", exhibit=key)
        if r["index"] != TOPICS.index(key):
            raise ValueError("Mismatched record")
        return r["text"]
    if kind == "web" and key in MONTHS.values():
        r = await call("peak_event", month=key)
        if r["month"] != key:
            raise ValueError("Mismatched observation")
        return f"USGS {key}. Maximum magnitude {r['magnitude']}. Event {r['id']}."
    raise ValueError("Unexpected tool request")
