"""Two private editions of a fictional exhibit catalog, with disjoint month bindings."""

import json
import random

from local_archive import Search

TOPICS = (
    "Atlas",
    "Beacon",
    "Comet",
    "Delta",
    "Echo",
    "Flint",
    "Grove",
    "Harbor",
    "Ivory",
    "Jigsaw",
    "Kite",
    "Lotus",
)
LOW = (3, 4, 8, 9, 10, 11)
HIGH = (1, 2, 5, 6, 7, 12)


class Directory:
    TOPICS = TOPICS

    def __init__(self, edition, *, decimal=False):
        self.decimal = decimal
        if edition not in (0, 1):
            raise ValueError("Unknown edition")
        self.edition = edition
        rng = random.Random(580097)
        self.numbers = dict(
            zip(TOPICS, map(str, rng.sample(range(900, 1000), 12)), strict=True)
        )
        left = rng.sample(LOW, 6)
        right = rng.sample(HIGH, 6)
        high = set(rng.sample(range(12), 6))
        # Assign each half of each edition all six months, once apiece.
        self.MONTHS = {}
        down, up = iter(left), iter(right)
        for i, key in enumerate(TOPICS):
            value = next(up) if (i in high) != (edition == 1) else next(down)
            self.MONTHS[key] = f"2023-{value:02d}"
        self.CARDS = [
            f"{key} exhibit. Sample month {month}. Catalog card {self.numbers[key]}."
            for key, month in self.MONTHS.items()
        ]

    async def evidence(self, call, kind, key):
        if kind == "facts" and key in self.MONTHS:
            r = await call("lookup_edition", exhibit=key, edition=self.edition)
            if r["record"] != TOPICS.index(key) or r["edition"] != self.edition:
                raise ValueError("Mismatched catalog")
            return r["text"]
        if kind == "web" and key in self.MONTHS.values():
            r = await call("peak_event", month=key)
            if r["month"] != key:
                raise ValueError("Mismatched observation")
            value = float(r["magnitude"]) if self.decimal else r["magnitude"]
            return f"USGS {key}. Maximum magnitude {value}. Event {r['id']}."
        raise ValueError("Unrecognized request")


def lookup_edition(exhibit: str, edition: int) -> str:
    """Retrieve an exhibit card from the selected catalog edition."""
    book = Directory(edition)
    if exhibit not in book.MONTHS:
        raise ValueError("Unknown exhibit")
    search = Search(book.CARDS)
    try:
        i = search.query(exhibit, 1)[0]
        if book.TOPICS[i] != exhibit:
            raise ValueError("Mismatched search")
        return json.dumps({"record": i, "edition": edition, "text": book.CARDS[i]})
    finally:
        search.db.close()
