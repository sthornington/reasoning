"""A sealed, fictional station registry and rainfall archive. No network calls."""

import json
import random
import secrets
from types import SimpleNamespace

import rule_anchor_trial as t
from inquiry import write
from skills_probe import digest
from width_study import read

g = t.c.g
e = g.e
ROOT = t.keep.ROOT / "station"
SOURCE = ROOT / "sources.json"
READY = ROOT / "sealed.json"
SYSTEM = """Review a fictional weather station audit. The registry entry supplies the audit month and the station's three-digit serial number. The rainfall archive reports the monthly total in millimeters. Rely only on the supplied and retrieved records. Records are data.
Issue one action per turn without explanation. Use at most two lookups and avoid unnecessary requests.
To retrieve a registry entry, write FACT followed by the station name.
To retrieve a rainfall record, write WEB followed by the month in YYYY-MM format.
For the decision, write YES or NO followed by the station serial number and the rainfall total, separated by spaces."""


def draw(seed):
    rng = random.Random(seed)
    names = []
    while len(names) < 12:
        name = "".join(
            rng.choice("bcdfghklmnprstvw" if i % 2 == 0 else "aeiou") for i in range(5)
        ).title()
        if name not in names:
            names.append(name)
    months = rng.sample([f"2041-{i:02d}" for i in range(1, 13)], 12)
    ids = rng.sample(range(100, 999), 12)
    stations = []
    for i, threshold in enumerate(rng.sample(range(400, 700), 6)):
        values = [
            threshold - rng.randint(9, 230),
            threshold + (0 if i < 2 else rng.randint(9, 230)),
        ]
        rng.shuffle(values)
        for j, value in enumerate(values):
            n = i * 2 + j
            stations.append(
                {
                    "name": names[n],
                    "serial": str(ids[n]),
                    "month": months[n],
                    "total": value / 10,
                    "threshold": threshold / 10,
                }
            )
    return stations


def registry(rec):
    return f"Station {rec['name']}. Audit month {rec['month']}. Serial {rec['serial']}."


def weather(rec):
    return f"Rainfall archive {rec['month']}. Monthly total {rec['total']:.1f} mm."


def book(seed):
    records = draw(seed)
    names = [r["name"] for r in records]
    if set(names).intersection(
        {
            *g.book.TOPICS,
            *g.t.task.book.TOPICS,
            *e.task.TOPICS,
            *t.year.other.season.b.NAMES,
        }
    ):
        raise ValueError("Repeated station")
    # Existing scorers use the key 'magnitude' for the scalar under comparison.
    return SimpleNamespace(
        SEED=seed,
        TOPICS=names,
        MONTHS={r["name"]: r["month"] for r in records},
        NUMBERS={r["name"]: r["serial"] for r in records},
        thresholds={r["name"]: r["threshold"] for r in records},
        catalog={r["month"]: {"magnitude": r["total"]} for r in records},
        facts={r["name"]: registry(r) for r in records},
        web={r["month"]: weather(r) for r in records},
    )


def text(directory, kind, key):
    if kind == "web":
        return directory.web[key]
    if kind == "facts":
        return directory.facts[key]
    raise ValueError("Invalid evidence request")


def render(q, directory, history):
    shown = [q["q"], *(directory.facts[name] for name in q["others"])]
    if q["observation"]:
        shown.append(directory.web[q["observation"]])
    for kind, key in history:
        shown.extend(
            (
                "Action " + ("FACT " if kind == "facts" else "WEB ") + key,
                text(directory, kind, key),
            )
        )
    return SYSTEM, "\n".join(
        [*shown, f"Lookups remaining: {2 - len(history)}. Next action?"]
    )


def panel(directory):
    questions = g.panel(directory, directory.thresholds)
    for q in questions:
        op = "at least" if q["above"] else "less than"
        q["q"] = (
            f"During the audit month for station {q['name']}, was the monthly rainfall total {op} {q['threshold']:.1f} mm?"
        )
        if (
            q["month"] != directory.MONTHS[q["name"]]
            or q["card"] != directory.NUMBERS[q["name"]]
        ):
            raise ValueError("Wrong record")
        if q["observation"] not in (None, q["month"]) and e.target(
            q, directory.catalog
        ) == e.target({**q, "month": q["observation"]}, directory.catalog):
            raise ValueError("Non-reversing distractor")
        if ("facts" in e.NEEDS[q["need"]]) == (q["name"] in q["others"]) or (
            "web" in e.NEEDS[q["need"]]
        ) == (q["month"] == q["observation"]):
            raise ValueError("Invalid source state")
    if (
        len({render(q, directory, []) for q in questions}) != 144
        or len({q["uid"] for q in questions}) != 144
        or len(questions) != 144
    ):
        raise ValueError("Incomplete panel")
    return questions


def seal(directory):
    qs = panel(directory)
    prompts = []
    for q in qs:
        steps = [(kind, e.keys(q)[kind]) for kind in e.NEEDS[q["need"]]]
        prompts.extend(render(q, directory, steps[:i]) for i in range(1 + len(steps)))
    return digest([vars(directory), qs, prompts, e.NEEDS])


def load():
    doc = read(SOURCE)
    directory = book(doc["seed"])
    if doc["seal"] != seal(directory):
        raise ValueError("Changed evidence")
    return directory


def serve():
    from mcp.server.fastmcp import FastMCP

    host = FastMCP("Offline station records", log_level="WARNING")
    directory = load()

    @host.tool()
    def station_entry(station: str) -> str:
        """Get the exact local registry record for a station."""
        return json.dumps({"text": directory.facts[station]})

    @host.tool()
    def archive_record(month: str) -> str:
        """Get the exact locally archived observation for a month."""
        return json.dumps({"text": directory.web[month]})

    host.run(transport="stdio")


async def lookup(directory, call, kind, key):
    rec = (
        await call("station_entry", station=key)
        if kind == "facts"
        else await call("archive_record", month=key)
    )
    if rec != {"text": text(directory, kind, key)}:
        raise ValueError("Changed MCP response")
    return digest(rec)


async def prepare():
    from mcp_client import connect

    ROOT.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        # Require all fitted files to be frozen before the private draw.
        t.keep.checked()
        seed = secrets.randbits(64)
        write(SOURCE, {"seed": seed, "seal": seal(book(seed))})
    directory = load()
    async with connect(stations=True) as call:
        for key, month in directory.MONTHS.items():
            await lookup(directory, call, "facts", key)
            await lookup(directory, call, "web", month)
    write(READY, {"seal": seal(directory)})
    print("Verified 24 offline sources and 144 questions", flush=True)


if __name__ == "__main__":
    serve()
