"""Capture training exits with two scanner phrasings, plus scanner and stop controls."""

import sys
from functools import cache
from pathlib import Path

import dense_reasoning_rule_fresh as fresh
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

base = fresh.r
t, b, c, g = base.t, base.b, base.c, base.g
SCRIPT = Path(__file__)
ROOT = base.ROOT / "protection"
INPUT = ROOT / "ids.json"
DONE = ROOT / "record.json"
DATA = ROOT / "values.bin"
EXIT = 2 * t.N
N = EXIT * 2 + EXIT // 2


def phrasing(key, changed):
    system, user = key
    first, action, obs, finish = user.splitlines()
    if (
        action not in ("Action X", "Action Y")
        or not obs.startswith("Result ")
        or finish != "Choose an exit."
    ):
        raise ValueError("Unexpected simulator history")
    if changed:
        v = b.q.Case(
            b.q.PLAY, 0, 0, system, first, "", action[-1], obs.removeprefix("Result ")
        )
        row = b.test.p.reword(v)
        key = b.q.follow(row)
        first = row.user
        if key[0] != system or key[1].splitlines()[1:] != [action, obs, finish]:
            raise ValueError("Rewording changed the observation")
    return key, (system, first), action[-1]


@cache
def examples():
    exits, starts = [], {}
    for changed in (False, True):
        for key, label in t.examples():
            prompt, start, move = phrasing(key, changed)
            if starts.setdefault(start, move) != move:
                raise ValueError("Inconsistent scanner")
            exits.append((prompt, label))
    training = {k for k, _ in exits} | set(starts)
    held = set(g.prompts()) | set(fresh.game().prompts())
    held.update(
        v
        for panel in base.e.test.PANELS
        for form in b.FORMS
        for v in base.e.test.cohort(panel).requests(form)
    )
    held.update(
        v
        for s in (base.r.VERIFY, base.r.REPEAT)
        for v in base.r.p.all_requests(base.r.reference(s)[0])
    )
    if (
        len(exits) != EXIT
        or len(starts) != EXIT // 2
        or len(training) != EXIT * 3 // 2
        or training & held
    ):
        raise ValueError("Reused or missing history")
    return exits, list(starts.items())


@cache
def settings():
    t.checked()
    return {
        "code": checksum(SCRIPT),
        "trace": read(t.DONE)["digest"],
        "prior": checksum(t.SCRIPT),
        "cases": b.digest(examples()),
        "count": N,
    }


def requests(file=None):
    rows = b.ref.STORE.load(file or INPUT, settings())
    if (
        len(rows) != N
        or rows[: t.N] != t.requests()
        or len({tuple(row) for row, _ in rows}) != N
        or any(
            not 4 < len(row) <= 512
            or row[:2] != [1, 17]
            or a not in c.config()["vocab"]
            or any(type(k) != int or not 0 <= k < 131072 for k in row)
            for row, a in rows
        )
    ):
        raise ValueError("Invalid prompt batch")
    for (prefix, action), (full, stop) in zip(
        rows[:EXIT], rows[EXIT : 2 * EXIT], strict=True
    ):
        if prefix + [action] != full or action == c.EOS or stop != c.EOS:
            raise ValueError("Incorrect continuation")
    if [v for _, v in rows[: t.N]] != [v for _, v in rows[t.N : EXIT]]:
        raise ValueError("Changed assigned action")
    return rows


def encode():
    from transformers import AutoTokenizer

    if INPUT.exists():
        return requests()
    tok = AutoTokenizer.from_pretrained(
        b.infer.path_for(b.SMALL),
        padding_side="left",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    prefix, stops, scan = [], [], []
    exits, openings = examples()
    for part, items in (("follow", exits), ("open", openings)):
        for k, action in items:
            _, tokens, labels = base.p.fit.tokens.encode(
                tok, ((b.q.PLAY, part), k, action)
            )
            if len(labels) != 2 or labels[-1] != c.EOS:
                raise ValueError("Expected single action")
            (prefix if part == "follow" else scan).append([tokens[:-1], labels[0]])
            if part == "follow":
                stops.append([tokens, c.EOS])
    ROOT.mkdir(exist_ok=True, parents=True)
    b.ref.STORE.save(INPUT, settings(), prefix + stops + scan, requests)
    return requests()


@cache
def unit():
    u = isolated(t)
    u.N, u.ROOT, u.INPUT, u.DONE, u.DATA = N, ROOT, INPUT, DONE, DATA
    u.SRC, u.EXE = ROOT / "response.cpp", ROOT / "trace"
    u.settings, u.requests = settings, requests
    return u


def checked():
    doc = unit().checked()
    with DATA.open("rb") as data:
        if data.read(t.N * c.width() * 4) != t.DATA.read_bytes():
            raise ValueError("Different activation replay")
    return doc


def jobs():
    from campaign import Work

    yield Work(
        "reasoning-protect-inputs",
        INPUT,
        ("bash", "run-reasoning-protect-inputs"),
        (t.DONE,),
    )
    yield Work(
        "reasoning-protect-capture",
        DONE,
        ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name, "trace"),
        (INPUT,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["trace"]:
            unit().collect()
            checked()
        else:
            encode()
        print("Verified decision and protection inputs", N)
