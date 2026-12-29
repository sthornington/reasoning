"""Make and serve the private exhibit assignments for a held-out year."""

import json
import math
import random
from pathlib import Path

from local_archive import Search

ROOT = Path(".local/results/inquiry/season")
SOURCE = ROOT / "source.json"
DATES = tuple(f"2022-{i:02d}" for i in range(1, 13))
NAMES = [
    "Banjo",
    "Bassoon",
    "Cello",
    "Clarinet",
    "Fiddle",
    "Flute",
    "Guitar",
    "Oboe",
    "Piano",
    "Trumpet",
    "Viola",
    "Violin",
]


class Book:
    def __init__(self, source):
        self.SEED = source["seed"]
        rng = random.Random(self.SEED)
        self.catalog = cat = source["observations"]
        if (
            set(cat) != set(DATES)
            or len({v["id"] for v in cat.values()}) != 12
            or any(
                k != v["month"]
                or not v["as_of"]
                or not v["id"]
                or not v["url"].startswith("https://earthquake.usgs.gov/")
                or not math.isfinite(v["magnitude"])
                for k, v in cat.items()
            )
        ):
            raise ValueError("Invalid year or observation")
        self.TOPICS = rng.sample(NAMES, 12)
        self.NUMBERS = dict(
            zip(self.TOPICS, map(str, rng.sample(range(650, 740), 12)), strict=True)
        )

        def magnitude(k):
            return cat[k]["magnitude"]

        dates = sorted(DATES, key=magnitude)
        pairs = list(zip(dates[:6], dates[6:], strict=True))
        rng.shuffle(pairs)
        self.MONTHS, self.thresholds = {}, {}
        for j, (lo, hi) in enumerate(pairs):
            threshold = math.ceil(5 * (magnitude(lo) + magnitude(hi))) / 10
            if not magnitude(lo) < threshold <= magnitude(hi):
                raise ValueError("Distractor must reverse the answer")
            for i, month in enumerate(rng.sample([lo, hi], 2)):
                topic = self.TOPICS[2 * j + i]
                self.MONTHS[topic] = month
                self.thresholds[topic] = threshold
        self.CARDS = [
            f"{name} exhibit. Sample month {self.MONTHS[name]}. Catalog card {self.NUMBERS[name]}."
            for name in self.TOPICS
        ]

    async def evidence(self, call, kind, key):
        if kind == "facts" and key in self.MONTHS:
            return (await call("season_card", exhibit=key))["text"]
        if kind == "web" and key in self.catalog:
            value = await call("peak_event", month=key)
            if value != self.catalog[key]:
                raise ValueError("Changed source")
            return f"USGS {key}. Maximum magnitude {value['magnitude']}. Event {value['id']}."
        raise ValueError("Unexpected source")


def load():
    data = json.loads(SOURCE.read_text())
    book = Book(data["source"])
    if data["cards"] != book.CARDS:
        raise ValueError("Changed assignment")
    return book


def season_card(exhibit: str) -> str:
    """Look up one exact exhibit in the reserved year."""
    book = load()
    if exhibit not in book.TOPICS:
        raise ValueError("Unknown exhibit")
    index = Search(book.CARDS)
    try:
        i = index.query(exhibit, 1)[0]
        if book.TOPICS[i] != exhibit:
            raise ValueError("Card mismatch")
        return json.dumps({"text": book.CARDS[i]})
    finally:
        index.db.close()
