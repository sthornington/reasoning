"""Use the frozen full-response capture, changing only the 96 guard histories."""

import sys
from functools import lru_cache
from pathlib import Path

import dense_turn_cases as cases
from binding_portable import checksum
from width_study import read

req = cases.req
ac, parent = req.ac, req.parent
KEYS = (parent.KEY, *req.FILES)


def examples():
    originals = list(ac.requests())
    if len(originals) != 416 or not all(s == "-" for _, s in originals[320:]):
        raise ValueError("Unrecognized trace layout")
    yield from originals[:320]
    for seq, _ in cases.checked():
        yield seq, "-"


@lru_cache(maxsize=1)
def stage():
    capture = parent.isolated(ac)
    capture.ROOT = cases.ROOT
    capture.FILES = KEYS
    capture.requests = examples
    verify = capture.prior.pack.verify
    old = capture.config

    def config(k):
        if k == parent.KEY:
            widths, _ = parent.weights(k)
            if widths["widths"] != [8448] * 26:
                raise ValueError("Invalid Wide")
        cfg, files = old(k)
        return {
            **cfg,
            "turns": checksum(Path(__file__)),
            "examples": read(cases.READY)["digest"],
        }, files

    def weights(k):
        return parent.weights(k) if k == parent.KEY else verify(k)

    from types import SimpleNamespace

    capture.prior = SimpleNamespace(
        pack=SimpleNamespace(p=ac.prior.pack.p, verify=weights)
    )
    capture.config = config
    return capture


def check(k):
    cap = stage()
    new = cap.checked(k)
    src = parent.stages()[0] if k == parent.KEY else ac
    prior = src.checked(k)
    if (
        new["tokens"] != prior["tokens"]
        or new["records"][:3200] != prior["records"][:3200]
    ):
        raise ValueError("Changed answer trajectory")
    return new


def jobs():
    from campaign import Work

    yield Work(
        "turn-inputs",
        cases.READY,
        ("./torch-run", "dense_turn_cases.py"),
        (cases.source.INPUTS,),
    )
    for k in KEYS:
        src = parent.stages()[0] if k == parent.KEY else ac
        yield Work(
            f"turn-capture-{k}",
            stage().marker(k),
            (*req.d.CMD[:-1], "dense_turn_capture.py", k),
            (src.marker(k), cases.READY),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().capture(sys.argv[1])
        check(sys.argv[1])
