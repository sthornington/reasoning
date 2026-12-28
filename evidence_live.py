"""Autonomous MCP replay of the exact held-out activation pairs."""

import argparse
import asyncio
import math
from functools import lru_cache
from typing import ClassVar

import command_margin as cm
import evidence_scales as s
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

g = s.w.g
NAMES = dict(zip(g.book.TOPICS, s.ALIASES, strict=True))
ORIGINAL = {v: k for k, v in NAMES.items()}
OPENINGS = "0e7f3d4bab02deaa0c7840b57acbd48b22644771316f55384c6d66ffc44efbe3"
FILES = [
    "teacher",
    *(
        k
        for guide in s.ARMS
        for k in (s.r.source(guide), *s.keys(guide), *s.keys(guide + "-up"))
    ),
    *(k for guide in s.BORROW for k in s.keys(guide)),
    cm.SOURCES["wide"],
    cm.SOURCES["small"],
    *(k for guide in cm.SOURCES for k in cm.keys(guide)),
]


class Directory:
    TOPICS = s.ALIASES
    MONTHS: ClassVar = {v: g.book.MONTHS[k] for k, v in NAMES.items()}
    CARDS: ClassVar = [
        card.replace(k, v)
        for card, (k, v) in zip(g.book.CARDS, NAMES.items(), strict=True)
    ]

    @staticmethod
    async def evidence(call, kind, key):
        if kind == "facts":
            old = ORIGINAL[key]
            return (await g.book.evidence(call, kind, old)).replace(old, key)
        return await g.book.evidence(call, kind, key)


@lru_cache(maxsize=1)
def panel():
    cat = read(g.h.x.h.SNAPSHOT)
    cases = []
    for i, source in enumerate(s.queries()):
        name = source["name"]
        observed = source["observation"]
        need = "read" if observed == source["month"] else "web"
        row = {
            **source,
            "condition": "reading" if need == "read" else "mismatch",
            "need": need,
            "uid": f"new-{i}",
            "name": NAMES[name],
            "q": source["q"].replace(name, NAMES[name]),
            "others": [NAMES[v] for v in source["others"]],
        }
        if (
            row["name"] not in row["others"]
            or Directory.MONTHS[row["name"]] != row["month"]
            or (need == "web") != (i % 2 == 0)
            or (
                need == "web"
                and (cat[observed]["magnitude"] >= 7.2)
                == (cat[row["month"]]["magnitude"] >= 7.2)
            )
        ):
            raise ValueError("Wrong observation or catalog card")
        cases.append(row)
    prompts = [g.h.x.render(v, [], cat, Directory) for v in cases]
    if digest(prompts) != OPENINGS or prompts != s.fresh():
        raise ValueError("Probe and autonomous prompts disagree")
    return cases


def score(rows, mode):
    cat = read(g.h.x.h.SNAPSHOT)
    sets = {key: set() for key in ("lookup", "read", "right", "answer")}
    for q, v in zip(panel(), rows, strict=True):
        if q["uid"] != v["uid"]:
            raise ValueError("Changed case")
        result = g.e.score(q, v["actions"], cat, g.t.MODE[mode], Directory)
        key = (q["name"], q["above"])
        reading = q["need"] == "read"
        if result["first"]:
            sets["answer" if reading else "right"].add(key)
        if result["minimal"]:
            sets["read" if reading else "lookup"].add(key)
    sets["both"] = sets["lookup"] & sets["read"]
    sets["whole"] = {k for k, d in sets["both"] if d and (k, False) in sets["both"]}
    return sets


def marker(k, mode):
    if k not in FILES or mode not in g.t.MODE:
        raise ValueError("Unknown condition")
    return s.t.ROOT / "evidence-live" / k / (mode + ".json")


def config(k, mode):
    marker(k, mode)
    return {
        "version": 1,
        "file": g.e.rev.fingerprint(k),
        "budget": g.t.MODE[mode],
        "panel": digest(panel()),
        "prompts": OPENINGS,
        "catalog": digest(Directory.CARDS),
        "web": digest(read(g.h.x.h.SNAPSHOT)),
    }


def checked(k, mode):
    doc = read(marker(k, mode))
    data = doc["data"]
    if doc["config"] != config(k, mode) or doc["digest"] != digest(data):
        raise ValueError("Stale catalog replay")
    if k != "teacher" and (
        not 0 < data["cost"]["seconds"] < math.inf
        or set(data["cost"]["buffers"]) != {"model", "compute", "KV"}
        or not all(0 < v < math.inf for v in data["cost"]["buffers"].values())
    ):
        raise ValueError("Missing deployment cost")
    return score(data["rows"], mode), data["cost"]


def save(k, mode, rows, cost):
    score(rows, mode)
    data = {"rows": rows, "cost": cost}
    write(
        marker(k, mode),
        {"config": config(k, mode), "data": data, "digest": digest(data)},
    )
    checked(k, mode)


async def evaluate(engine, mode, items=None):
    from mcp_client import connect

    if items is not None:
        raise ValueError("Only complete panels supported")
    cat = read(g.h.x.h.SNAPSHOT)
    g.h.x.h.validate(cat)
    cases = panel()
    async with connect() as call:
        for name, month in Directory.MONTHS.items():
            for kind, key in (("facts", name), ("web", month)):
                if await Directory.evidence(call, kind, key) != g.e.source_text(
                    cat, kind, key, Directory
                ):
                    raise ValueError("Catalog changed")
        if engine is not None:
            return await g.e.assess(
                engine, call, mode, cat, cases, Directory, render=g.h.x.render
            )


async def reference(engine, k, _):
    for mode in g.t.MODE:
        if not marker(k, mode).exists():
            save(k, mode, await evaluate(engine, mode), {})
        checked(k, mode)


def jobs(mode):
    from campaign import Work

    cmd = (".local/research-tools/bin/python", "-u")
    if mode == "direct":
        yield Work(
            "evidence-live-teacher",
            marker("teacher", "deliberating"),
            (*cmd, "evidence_live.py", "teacher"),
            (g.h.x.h.SNAPSHOT,),
        )
    for k in FILES[1:]:
        yield Work(
            f"evidence-live-{mode}-{k}",
            marker(k, mode),
            (
                "flock",
                ".local/gpu.lock",
                *cmd,
                "memory_watch.py",
                "evidence_live.py",
                k,
                mode,
            ),
            (
                marker("teacher", mode),
                g.marker(k, "direct") if mode == "direct" else marker(k, "direct"),
                s.t.receipt(k),
            ),
        )


def report():
    records = []
    for mode, limit in g.t.MODE.items():
        if not marker("teacher", mode).exists():
            continue
        ref = checked("teacher", mode)[0]
        for k in FILES:
            if not marker(k, mode).exists():
                continue
            sets, cost = checked(k, mode)
            records.append(
                row(
                    limit,
                    g.FILES[k],
                    *(
                        len(sets[u])
                        for u in ("right", "answer", "lookup", "read", "both", "whole")
                    ),
                    *(len(ref[u] - sets[u]) for u in ("lookup", "read", "both")),
                    f"{sum(cost['buffers'].values()):,.1f}" if cost else "–",
                    f"{cost['seconds']:.1f}" if cost else "–",
                )
            )
    if not records:
        return []
    return [
        "### Can the model complete both sides of the same evidence decision?",
        "",
        "The [paired MCP replay](ACTIVATIONS.md#can-the-model-complete-both-sides-of-the-same-evidence-decision) uses the same new prompts as the activation experiment. Each question has a conflicting and a sufficient record. First web requires the exact month. First answer requires an answer attempt. Lookup and reading require the correct verdict, card, magnitude and minimal actions. Both requires success on both versions. Whole also requires passing the opposite comparison. Missed counts individual 120B successes the file lost. Each budget allows two calls. Time covers the entire panel.",
        "",
        "| Tokens | File | First web /24 | First answer /24 | Lookup /24 | Reading /24 | Both /24 | Whole /12 | Lookup missed | Read missed | Both missed | Buffers MiB | Seconds |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *records,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=["check", *FILES])
    cli.add_argument("mode", choices=g.t.MODE, nargs="?", default="direct")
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
            *g.e.run_student(k, mode, marker(k, mode).parent, evaluate_panel=evaluate),
        )
