"""Test both comparison directions below, at and above the same verified measurement."""

import argparse
import asyncio
import math
import random
from functools import lru_cache
from typing import ClassVar

import command_margin as cm
import evidence_live as live
import projection_refit as refit
from inquiry import write
from skills_probe import digest
from width_study import read

g = live.g
TOPICS = [
    "Aster",
    "Balsam",
    "Camellia",
    "Dahlia",
    "Elder",
    "Freesia",
    "Gardenia",
    "Hyacinth",
    "Jasmine",
    "Lobelia",
    "Mimosa",
    "Poppy",
]
OLD = dict(
    zip(TOPICS, random.Random(642183).sample(g.book.TOPICS, len(TOPICS)), strict=True)
)
OFFSETS = (-1, 0, 1)
NEEDS = ("web", "read")
ROOT = cm.t.ROOT / "cutoff-test"
FILES = [
    "teacher",
    *(k for guide in ("14B", "8B") for k in (cm.SOURCES[guide], *cm.keys(guide))),
    *(k for n in (24, 14) for k in (cm.pg.base(n), *refit.keys(n))),
]
PROMPTS = "3115f8b9217f81fbc6c0ba5bea5549f4dc27309bd9c83731991a6060cf1b2d9c"


class Directory:
    TOPICS = TOPICS
    MONTHS: ClassVar = {k: g.book.MONTHS[v] for k, v in OLD.items()}
    CARDS: ClassVar = [
        g.book.CARDS[g.book.TOPICS.index(v)].replace(v, k) for k, v in OLD.items()
    ]

    @staticmethod
    async def evidence(call, kind, key):
        if kind == "facts":
            old = OLD[key]
            return (await g.book.evidence(call, kind, old)).replace(old, key)
        return await g.book.evidence(call, kind, key)


def cases(catalog):
    rows = []
    for i, (name, original) in enumerate(OLD.items()):
        month = Directory.MONTHS[name]
        value = catalog[month]["magnitude"]
        tenths = round(value * 10)
        if tenths / 10 != value:
            raise ValueError("Expected one decimal place")
        others = [name, TOPICS[(i + 5) % len(TOPICS)]]
        if i % 2:
            others.reverse()
        for offset in OFFSETS:
            boundary = (tenths + offset) / 10
            for above in (True, False):
                word = "at least" if above else "less than"
                question = f"For exhibit {name}, was the largest worldwide earthquake magnitude in its sample month {word} {boundary:.1f}?"
                for need in NEEDS:
                    rows.append(
                        {
                            "uid": f"cutoff-{len(rows)}",
                            "name": name,
                            "card": g.book.NUMBERS[original],
                            "month": month,
                            "threshold": boundary,
                            "offset": offset,
                            "above": above,
                            "need": need,
                            "q": question,
                            "others": others,
                            "observation": month if need == "read" else None,
                        }
                    )
    random.Random(419351).shuffle(rows)
    return rows


def prompts(rows, cat):
    return [g.h.x.render(v, [], cat, Directory) for v in rows]


@lru_cache(maxsize=1)
def panel():
    cat = read(g.h.x.h.SNAPSHOT)
    items = cases(cat)
    texts = prompts(items, cat)
    if (
        len(set(texts)) != 144
        or len({v["uid"] for v in items}) != 144
        or set(TOPICS)
        & (
            set(g.book.TOPICS)
            | set(live.s.ALIASES)
            | set(g.e.task.TOPICS)
            | set(g.h.x.h.cards.TOPICS)
        )
        or digest(texts) != PROMPTS
    ):
        raise ValueError("Changed cutoff panel " + digest(texts))
    return items


def group(wins):
    pairs = {
        (name, off) for name, off, above in wins if above and (name, off, False) in wins
    }
    by_rule = {
        (name, above)
        for name, off, above in wins
        if off == 0 and (name, 1, above) in wins
    }
    all_six = {name for name in TOPICS if all((name, o) in pairs for o in OFFSETS)}
    return {"wins": wins, "pairs": pairs, "flips": by_rule, "all": all_six}


def score(rows, mode):
    cat = read(g.h.x.h.SNAPSHOT)
    hits = {n: set() for n in NEEDS}
    starts = {n: set() for n in NEEDS}
    for q, v in zip(panel(), rows, strict=True):
        if q["uid"] != v["uid"]:
            raise ValueError("Out-of-order reply")
        outcome = g.e.score(q, v["actions"], cat, g.t.MODE[mode], Directory)
        key = (q["name"], q["offset"], q["above"])
        if outcome["first"]:
            starts[q["need"]].add(key)
        if outcome["minimal"]:
            hits[q["need"]].add(key)
    return {n: {"starts": starts[n], **group(hits[n])} for n in NEEDS}


def marker(k, mode):
    if k not in FILES or mode not in g.t.MODE:
        raise ValueError("Invalid trial")
    return ROOT / k / (mode + ".json")


def config(k, mode):
    return {
        "version": 1,
        "file": g.e.rev.fingerprint(k),
        "budget": g.t.MODE[mode],
        "panel": digest(panel()),
        "prompts": PROMPTS,
        "catalog": digest(Directory.CARDS),
        "web": digest(read(g.h.x.h.SNAPSHOT)),
    }


def checked(k, mode):
    doc = read(marker(k, mode))
    data = doc["data"]
    if doc["config"] != config(k, mode) or doc["digest"] != digest(data):
        raise ValueError("Changed cutoff run")
    cost = data["cost"]
    if k != "teacher" and (
        not 0 < cost["seconds"] < math.inf
        or set(cost["buffers"]) != {"model", "compute", "KV"}
        or not all(0 < n < math.inf for n in cost["buffers"].values())
    ):
        raise ValueError("Incomplete deployment costs")
    return score(data["rows"], mode), cost


def save(k, mode, cfg, rows, cost):
    expected = score(rows, mode)
    if config(k, mode) != cfg:
        raise ValueError("Changed during trial")
    data = {"rows": rows, "cost": cost}
    write(marker(k, mode), {"config": cfg, "digest": digest(data), "data": data})
    if checked(k, mode) != (expected, cost):
        raise ValueError("Changed on reload")


async def evaluate(engine, mode, items=None):
    from mcp_client import connect

    if items is not None:
        raise ValueError("Incomplete cutoff panel")
    cat = read(g.h.x.h.SNAPSHOT)
    g.h.x.h.validate(cat)
    qs = panel()
    async with connect() as call:
        for name, month in Directory.MONTHS.items():
            for kind, key in (("facts", name), ("web", month)):
                if await Directory.evidence(call, kind, key) != g.e.source_text(
                    cat, kind, key, Directory
                ):
                    raise ValueError("Changed MCP source")
        if engine is not None:
            return await g.e.assess(
                engine, call, mode, cat, qs, Directory, render=g.h.x.render
            )


async def reference(engine, k, _):
    for mode in g.t.MODE:
        if not marker(k, mode).exists():
            cfg = config(k, mode)
            save(k, mode, cfg, await evaluate(engine, mode), {})
        checked(k, mode)


def jobs(mode):
    from campaign import Work

    cmd = (".local/research-tools/bin/python", "-u")
    if mode == "direct":
        yield Work(
            "cutoff-teacher",
            marker("teacher", "deliberating"),
            (*cmd, "cutoff_trial.py", "teacher"),
            (g.h.x.h.SNAPSHOT,),
        )
    for k in FILES[1:]:
        yield Work(
            f"cutoff-{mode}-{k}",
            marker(k, mode),
            (
                "flock",
                ".local/gpu.lock",
                *cmd,
                "memory_watch.py",
                "cutoff_trial.py",
                k,
                mode,
            ),
            (
                marker("teacher", mode),
                g.marker(k, "direct") if mode == "direct" else marker(k, "direct"),
                cm.t.receipt(k),
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=["check", *FILES])
    cli.add_argument("mode", nargs="?", default="direct", choices=g.t.MODE)
    opt = cli.parse_args()
    if opt.model == "check":
        asyncio.run(evaluate(None, opt.mode))
    elif opt.model == "teacher":
        from tool_names import run_session

        run_session(
            "teacher",
            {},
            reference,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    else:
        k, mode = opt.model, opt.mode
        save(
            k,
            mode,
            config(k, mode),
            *g.e.run_student(k, mode, marker(k, mode).parent, evaluate_panel=evaluate),
        )
