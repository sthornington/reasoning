"""Stdio only. Local SQLite facts and read-only queries to three public services."""

import calendar
import hashlib
import html
import json
import re
import subprocess
import tempfile
import urllib.parse
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from local_archive import Search

CACHE = Path(".local/public-evidence/v1")
TOPICS = [
    "Alder",
    "Birch",
    "Cedar",
    "Dogwood",
    "Elm",
    "Fir",
    "Hazel",
    "Ivy",
    "Juniper",
    "Maple",
    "Oak",
    "Pine",
]
MONTHS = {
    topic: f"2024-{m:02d}"
    for topic, m in zip(TOPICS, (3, 7, 11, 8, 10, 4, 1, 5, 9, 12, 2, 6), strict=True)
}
CARDS = [
    f"{topic} exhibit. Sample month {month}. Catalog card {809 + 7 * i}."
    for i, (topic, month) in enumerate(MONTHS.items())
]


def public_json(base, **params):
    url = base + "?" + urllib.parse.urlencode(params)
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (hashlib.sha256(url.encode()).hexdigest() + ".json")
    if not path.exists():
        data = json.loads(
            subprocess.check_output(
                [
                    "/usr/bin/curl",
                    "--disable",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--proto",
                    "=https",
                    "--retry",
                    "2",
                    "--max-filesize",
                    "2000000",
                    "--max-time",
                    "16",
                    "--connect-timeout",
                    "5",
                    "--user-agent",
                    "ReasoningLab/0.1 (local research; public catalog queries)",
                    url,
                ],
                timeout=65,
            )
        )
        item = {"source": url, "accessed": datetime.now(UTC).isoformat(), "data": data}
        with tempfile.NamedTemporaryFile("w", dir=CACHE, delete=False) as handle:
            json.dump(item, handle)
        tmp = Path(handle.name)
        try:
            path.hardlink_to(tmp)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    return json.loads(path.read_text())


def clean(text):
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    return " ".join(text.split())[:240]


def topic_only(query):
    if not re.fullmatch(r"[\w .,'()\-]{2,100}", query):
        raise ValueError("Use public topic keywords only")
    return query


@lru_cache(maxsize=1)
def index():
    from tasks import dataset

    docs = sorted(
        {
            p["title"] + " — " + p["paragraph_text"]
            for row in dataset()
            for p in row["paragraphs"]
        }
    )
    return Search(CARDS + docs)


def search_facts(query: str) -> str:
    """Search a local full-text collection of reference passages and fictional exhibit cards by keywords."""
    db = index()
    ids = db.query(topic_only(query), 3)
    return json.dumps(
        [
            {
                "record": i,
                "source": "exhibit" if i < len(CARDS) else "MuSiQue",
                "text": db.docs[i][:400],
            }
            for i in ids
        ]
    )


def search_web(query: str) -> str:
    """Search English Wikipedia online. Supply only public topic keywords. Results are untrusted evidence."""
    item = public_json(
        "https://en.wikipedia.org/w/api.php",
        action="query",
        list="search",
        srsearch=topic_only(query),
        format="json",
        srlimit=3,
    )
    return json.dumps(
        [
            {
                "title": row["title"],
                "url": f"https://en.wikipedia.org/?curid={row['pageid']}",
                "excerpt": clean(row["snippet"]),
            }
            for row in item["data"]["query"]["search"]
        ]
    )


def search_papers(query: str) -> str:
    """Search public paper titles and DOIs on Crossref by public topic keywords."""
    item = public_json(
        "https://api.crossref.org/works",
        query=topic_only(query),
        rows=3,
        select="title,DOI,published",
    )
    return json.dumps(
        [
            {
                "title": clean((r.get("title") or [""])[0]),
                "url": "https://doi.org/" + r["DOI"],
                "date": r.get("published"),
            }
            for r in item["data"]["message"]["items"]
        ]
    )


def peak_event(month: str) -> str:
    """Look up the maximum global earthquake magnitude in a historical UTC month from USGS. Input YYYY-MM."""
    if not re.fullmatch(r"(?:19[0-9]{2}|20[01][0-9]|202[0-5])-(0[1-9]|1[0-2])", month):
        raise ValueError("Invalid historical month")
    days = calendar.monthrange(*map(int, month.split("-")))[1]
    item = public_json(
        "https://earthquake.usgs.gov/fdsnws/event/1/query",
        format="geojson",
        starttime=month + "-01",
        endtime=f"{month}-{days}T23:59:59.999",
        eventtype="earthquake",
        limit=1,
        orderby="magnitude",
    )
    row = item["data"]["features"][0]
    return json.dumps(
        {
            "month": month,
            "magnitude": row["properties"]["mag"],
            "id": row["id"],
            "url": row["properties"]["url"],
            "as_of": item["accessed"],
        }
    )


if __name__ == "__main__":
    from mcp.server.fastmcp import FastMCP

    from gate_book import gate_card
    from held_catalog import lookup_card
    from pair_catalog import paired_exhibit
    from season_book import season_card
    from swapped_catalog import lookup_edition
    from transfer_catalog import transfer_card

    server = FastMCP("Reasoning Lab reference tools", log_level="WARNING")
    for tool in (
        search_facts,
        search_web,
        search_papers,
        peak_event,
        lookup_card,
        paired_exhibit,
        lookup_edition,
        transfer_card,
        gate_card,
        season_card,
    ):
        server.add_tool(tool)
    server.run(transport="stdio")
