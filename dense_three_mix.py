"""Counterbalance the form of the facts and the question in calibration only."""

import sys
from functools import cache
from pathlib import Path

import dense_three_rephrase as earlier
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
prior, recorder, known = earlier.prior, earlier.recorder, earlier.known
selected = earlier.selected
ROOT = earlier.ROOT / "factorial"
READY = ROOT / "training.json"
NEW_ASK, NEW_FACTS = PANELS = ("new-ask", "new-facts")
N = 2 * prior.N


def mix(p, kind, names, *args):
    facts, ask, answer = prior.scenario(kind, names, *args)
    alt_facts, alt_ask, check = earlier.describe(kind, names, *args)
    if p not in PANELS or answer != check:
        raise ValueError("Unmatched training contrast")
    if p == NEW_ASK:
        ask = alt_ask
        changes = (
            ("crate", "parcel"),
            ("in bin", "on shelf"),
            ("bolts", "parts"),
            ("finish", "arrive"),
            ("roads", "flights"),
        )
    else:
        facts = alt_facts
        changes = (
            ("parcel", "crate"),
            ("on shelf", "in bin"),
            ("parts", "bolts"),
            ("arrive", "finish"),
            ("flights", "roads"),
        )
    for old, new in changes:
        ask = ask.replace(old, new)
    return facts, ask, answer


def section(p):
    start = prior.N * PANELS.index(p)
    return slice(start, start + prior.N)


@cache
def questions():
    first, second = prior.questions(), earlier.questions()
    result = []
    for p in PANELS:
        z = isolated(prior)
        z.scenario = lambda *a, p=p: mix(p, *a)
        inputs = z.questions()
        if prior.pairs(inputs) != prior.pairs(first):
            raise ValueError("Wrong training order")
        for a, b, q in zip(first, second, inputs, strict=True):
            if q[:-2] != a[:-2] or q.answer != a.answer or a.answer != b.answer:
                raise ValueError("Changed training decision")
            left, right = (x.prompt.split(". ", 1)[0] for x in (a, b))
            if not q.prompt.startswith((left if p == NEW_ASK else right) + ". "):
                raise ValueError("Evidence changed")
            result.append(q._replace(uid=p + "-" + q.uid))
    if len({q.prompt for q in first + second + result}) != 4 * prior.N:
        raise ValueError("Missing wording condition")
    return result


def config():
    return {
        "program": checksum(SCRIPT),
        "sources": [checksum(m.SCRIPT) for m in (prior, earlier, recorder, known)],
        "originals": [read(m.READY)["digest"] for m in (prior, earlier)],
        "exclude": [
            read(m.READY)["digest"] for m in (known, recorder.data, earlier.graphs)
        ],
        "questions": digest([q.prompt for q in questions()]),
        "tokenizer": prior.previous.stock.base.config()["tokenizer"],
    }


def pipeline():
    z = isolated(known)
    z.SCRIPT, z.ROOT, z.READY, z.N = SCRIPT, ROOT, READY, N
    z.config, z.questions = config, questions
    check = z.checked
    z.checked = lambda file=READY: check(file)
    return z


@cache
def checked(file=READY):
    ids = pipeline().checked(file)
    seen = set(map(tuple, ids))
    for other in (earlier, known, recorder.data, earlier.graphs):
        excluded = prior.cut.parent.STORE.load(other.READY, other.config())["inputs"]
        if seen.intersection(map(tuple, excluded)):
            raise ValueError("Mixed inputs overlap other panels")
    return ids


@cache
def instrument():
    z = isolated(recorder)
    z.data, z.SCRIPT = sys.modules[__name__], SCRIPT
    config0 = z.config
    z.config = lambda p, c: {**config0(p, c), "instrument": checksum(recorder.SCRIPT)}
    return z


def jobs():
    from campaign import Work

    yield Work(
        "mix-seal",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--mix", "seal"),
        (earlier.READY,),
    )
    for cut in recorder.CUTS:
        for p in PANELS:
            yield Work(
                "mix-capture-" + p + "-" + cut,
                instrument().marker(p, cut),
                (
                    *recorder.source.parent.ref.t.j.c.d.job().command[:-2],
                    SCRIPT.name,
                    p,
                    cut,
                ),
                (READY, recorder.source.BUILD, recorder.source.parent.marker(cut)),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["seal"]:
            pipeline().prepare()
            print("Verified mixed calibration inputs", len(checked()))
        else:
            instrument().run(*sys.argv[1:])
