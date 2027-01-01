"""A second training description for the old teacher panel with disjoint test histories."""

import sys
from functools import cache
from pathlib import Path

import dense_three_detour as graphs
import dense_three_syntax_capture as recorder
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
known = recorder.data.known
selected = recorder.data.selected
prior = known.prior
s = prior.s
ROOT = selected.study.ROOT / "two-views"
READY = ROOT / "aligned.json"
N = prior.N
SHIFT = "alternative"
PANELS = (SHIFT,)


def describe(kind, names, *args):
    facts, ask, truth = known.describe(known.SHIFT, kind, names, *args)
    for name in names:
        alt = name.translate(str.maketrans("AMUWYZ", "BCDGPR"))
        facts = facts.replace(alt, name)
        ask = ask.replace(alt, name)
    return facts, ask, truth


@cache
def questions():
    z = isolated(prior)
    z.scenario = describe
    result = z.questions()
    orig = prior.questions()
    if prior.pairs(result) != prior.pairs(orig) or any(
        a[:-2] != b[:-2] or a.answer != b.answer or a.prompt == b.prompt
        for a, b in zip(orig, result, strict=True)
    ):
        raise ValueError("Rewording changed the underlying task or its order")
    return [q._replace(uid=SHIFT + "-" + q.uid) for q in result]


def section(p):
    if p != SHIFT:
        raise ValueError("Unknown training split")
    return slice(N)


def config():
    return {
        "program": checksum(SCRIPT),
        "drivers": [
            checksum(m.SCRIPT) for m in (known, prior, recorder, recorder.data, graphs)
        ],
        "original": read(prior.READY)["digest"],
        "teacher": read(recorder.source.long.DEST)["digest"],
        "frozen": [read(selected.study.marker(c))["digest"] for c in recorder.CUTS],
        "questions": digest([q.prompt for q in questions()]),
        "exclude": [read(z.READY)["digest"] for z in (known, recorder.data, graphs)],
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
    for other in (known, recorder.data, graphs):
        excluded = prior.cut.parent.STORE.load(other.READY, other.config())["inputs"]
        if seen.intersection(map(tuple, excluded)):
            raise ValueError("Evaluation input in training")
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
        "rephrase-seal",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--rephrase", "seal"),
        (
            prior.READY,
            known.READY,
            graphs.READY,
            recorder.data.READY,
            recorder.source.long.DEST,
            *(selected.study.marker(c) for c in recorder.CUTS),
        ),
    )
    for cut in recorder.CUTS:
        yield Work(
            "rephrase-capture-" + cut,
            instrument().marker(SHIFT, cut),
            (*recorder.source.parent.ref.t.j.c.d.job().command[:-2], SCRIPT.name, cut),
            (READY, recorder.source.BUILD, recorder.source.parent.marker(cut)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arg,) = sys.argv[1:]
        if arg == "seal":
            pipeline().prepare()
            print("Verified matching calibration histories", len(checked()))
        else:
            instrument().run(SHIFT, arg)
