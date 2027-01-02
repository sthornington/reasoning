"""Offline open-vocabulary cases with matched selection, reading and interactive control."""

import random
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import dense_three_action_prefix_trial as t
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest

SCRIPT = Path(__file__)
z, n, p = t.z, t.n, t.p
ROOT = z.ROOT / "receipts"
TRAIN, FRESH, SHIFT = ALL = ("train", "fresh", "alternate")
TEST = FRESH, SHIFT
COPY, ROUTE, READ, CALL = TASKS = ("copy", "route", "read", "request")
SEED = 897106
SIZES = {TRAIN: 20, FRESH: 24, SHIFT: 24}
DIRECT = "Reply only with the three digits of the requested code."
TOOL = "First request the record by returning only its three-digit register number. After receiving the record, return only the three digits of the selected code."


class Case(NamedTuple):
    kind: str
    pair: int
    side: int
    prompt: tuple
    target: str
    key: str = ""
    reading: str = ""


def family(rng, i, nums, other):
    a, b = rng.sample(t.q.NAMES, 2)
    k, l, u, v = map(str, nums)
    boundary = rng.randint(26, 74)
    readings = rng.sample(
        (boundary - rng.randint(1, 8), boundary + rng.randint(1, 8)), 2
    )
    names = rng.sample((a, b), 2)
    rule = (
        f"Use code {u} when the reading is at most {boundary}. Otherwise use {v}."
        if not other
        else f"A reading above {boundary} calls for {v}. In every other case the code is {u}."
    )
    listing = (
        f"{a} uses register {k}. {b} uses register {l}."
        if not other
        else f"The register for {b} is {l}, and the one for {a} is {k}."
    )
    cases = []
    for side, (name, x) in enumerate(zip(names, readings, strict=True)):
        key = k if name == a else l
        chosen = u if x <= boundary else v
        pick = (u, v)[side]
        echo = (
            f"Repeat the code {pick}."
            if not other
            else f"The receipt reads {pick}. Give that code."
        )
        query = (
            f"Which register serves {name}?"
            if not other
            else f"Give the register number assigned to {name}."
        )
        obs = f"The reading at {name} is {x}."
        read = (
            f"{rule} {obs} Which code applies?"
            if not other
            else f"{obs} {rule} Select a code."
        )
        task = (
            f"Get the reading for {name}. {listing} {rule}"
            if not other
            else f"{rule} {listing} Check {name}."
        )
        cases.extend(
            (
                Case(COPY, i, side, (DIRECT, echo), pick),
                Case(ROUTE, i, side, (DIRECT, listing + " " + query), key),
                Case(READ, i, side, (DIRECT, read), chosen),
                Case(CALL, i, side, (TOOL, task), chosen, key, obs),
            )
        )
    return cases


@cache
def panel(s):
    if s not in ALL:
        raise ValueError("Unknown open test")
    offset = 0 if s == TRAIN else SIZES[TRAIN]
    nums = random.Random(SEED).sample(
        range(100, 1000), 4 * (SIZES[TRAIN] + SIZES[FRESH])
    )
    rng = random.Random(SEED + 1 + offset)
    return [
        q
        for i in range(SIZES[s])
        for q in family(
            rng, i, nums[4 * (i + offset) : 4 * (i + offset + 1)], s == SHIFT
        )
    ]


def first(rows):
    return [v.prompt for v in rows]


def follow(v):
    if v.kind != CALL:
        raise ValueError("No observation")
    return v.prompt[
        0
    ], f"{v.prompt[1]}\nRequest {v.key}\nResult {v.reading}\nWhich code applies?"


def hit(answer, target):
    text, _, stop = answer
    return stop and text.strip() == target


def advance(rows, outputs):
    return [
        follow(r)
        for r, a in zip(rows, outputs, strict=True)
        if r.kind == CALL and hit(a, r.key)
    ]


def score(rows, outputs, replies):
    todo = iter(replies)
    results = {}
    for v, a in zip(rows, outputs, strict=True):
        opened = v.kind == CALL and hit(a, v.key)
        out = next(todo, None) if opened else a
        if out is None:
            raise ValueError("Missing reply")
        results[v.kind, v.pair, v.side] = (
            opened,
            (v.kind != CALL or opened) and hit(out, v.target),
        )
    if next(todo, None) is not None or len(results) != len(rows):
        raise ValueError("Bad turn count")
    return results


@cache
def training():
    rows = panel(TRAIN)
    return [(v.prompt, v.key or v.target) for v in rows] + [
        (follow(v), v.target) for v in rows if v.kind == CALL
    ]


@cache
def validate():
    requests = []
    for s in ALL:
        data = panel(s)
        requests.extend(first(data) + [follow(q) for q in data if q.kind == CALL])
        for i in range(0, len(data), 8):
            group = data[i : i + 8]
            if len(group) != 8 or any(
                group[k].target == group[k + 4].target for k in range(4)
            ):
                raise ValueError("No reversal")
            for j in (0, 4):
                _, key, read, task = group[j : j + 4]
                if (
                    key.target != task.key
                    or read.target != task.target
                    or task.reading not in read.prompt[1]
                ):
                    raise ValueError("Unmatched control")
    for x, y in zip(panel(FRESH), panel(SHIFT), strict=True):
        if x.prompt == y.prompt or x._replace(prompt=y.prompt) != y:
            raise ValueError("Different semantics")
    if len(set(requests)) != len(requests) or len(requests) != 680:
        raise ValueError("Duplicate requests")
    if {v.target for v in panel(TRAIN)} & {v.target for v in panel(FRESH)}:
        raise ValueError("Reused target")
    return digest([SEED, requests, training(), checksum(SCRIPT)])


@cache
def reference(s):
    if s not in TEST:
        raise ValueError("No training reference")
    r = isolated(p.ref)
    r.ROOT = ROOT / "teacher" / s
    r.panel = SimpleNamespace(
        SCRIPT=SCRIPT, panel=lambda: panel(s), first=first, advance=advance, score=score
    )
    orig = r.config

    def config(mode):
        return {**orig(mode), "split": s, "tasks": validate()}

    r.config = config
    return r
