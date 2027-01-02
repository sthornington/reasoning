"""Cross the two arithmetic frames with identical numbers and frozen weights."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_operand_eval as e
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest

SCRIPT = Path(__file__)
ROOT = e.f.ROOT / "wording"
panel = e.panel
TEST = e.NUMERIC


@cache
def requests(s):
    (other,) = [k for k in TEST if k != s]
    return [panel.wording(other, row) for row in panel.data()[s]]


@cache
def validate():
    v = [r for s in panel.ALL for r in panel.requests(s)]
    more = [r for s in TEST for r in requests(s)]
    if len(more) != 768 or len(set(v + more)) != 2560:
        raise ValueError("Reused prompt")
    return digest(
        [
            panel.validate(),
            checksum(panel.SCRIPT),
            checksum(e.cap.SCRIPT),
            checksum(e.SCRIPT),
            more,
        ]
    )


@cache
def capture():
    m = isolated(e.cap)
    m.SCRIPT = SCRIPT
    m.ROOT = ROOT / "cpu"
    m.panel = SimpleNamespace(
        SCRIPT=SCRIPT, ALL=TEST, requests=requests, validate=validate, p=panel.p
    )
    return m


@cache
def replay():
    m = isolated(e)
    m.SCRIPT = SCRIPT
    m.ROOT = ROOT / "scores"
    m.TEST = TEST
    m.cap = capture()
    m.panel = panel
    # Use the new traces only for loading states. The inherited fit and
    # training data must still be validated in their original namespace.
    reader = isolated(e.f)
    reader.cap = m.cap
    reader.panel = m.panel
    m.f = SimpleNamespace(
        **{
            k: getattr(e.f, k)
            for k in (
                "ARMS",
                "RESTORE",
                "BASE",
                "MODEL",
                "DONE",
                "checked",
                "head",
                "weights",
            )
        },
        load_states=reader.load_states,
    )
    return m


def jobs():
    base = list(e.cap.jobs())[-1]
    marker = capture().marker(TEST[-1])
    yield replace(
        base,
        key="operand-change-crossover",
        marker=marker,
        command=(*base.command[:-2], SCRIPT.name, "run"),
        requires=(e.cap.marker(panel.OTHER), e.marker(TEST[-1])),
    )
    prev = e.job()
    yield replace(
        prev,
        key="operand-change-wording",
        marker=replay().marker(TEST[-1]),
        command=(*prev.command[:-1], "--operand-wording"),
        requires=(marker, prev.marker),
    )


def run():
    validate()
    for s in TEST:
        e.checked(s)
    e.cap.checked(panel.OTHER)
    capture().ROOT.mkdir(parents=True, exist_ok=True)
    capture().run()


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["run"]:
            run()
        elif sys.argv[1:] == ["score"]:
            for s in TEST:
                replay().run(s)
        else:
            raise ValueError("Unexpected wording stage")
