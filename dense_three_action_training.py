"""Observe the original 384 training prompts on CPU for paired backend controls."""

from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_action_prefix_trial as t
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest

SCRIPT = Path(__file__)
n, p, f, h = t.n, t.p, t.f, t.e.cap
ROOT = t.ROOT / "portability"
TRAIN = p.TRAIN


@cache
def inputs(s):
    if s != TRAIN:
        raise ValueError("Training only")
    return p.all_requests(p.panel(TRAIN))


def validate():
    if len(inputs(TRAIN)) != 384 or len(set(inputs(TRAIN))) != 384:
        raise ValueError("Unpaired training inputs")
    return digest([inputs(TRAIN), checksum(h.SCRIPT), p.validate()])


@cache
def source():
    m = isolated(h)
    m.SCRIPT = SCRIPT
    m.ROOT = ROOT / "cpu"
    m.panel = SimpleNamespace(
        SCRIPT=SCRIPT, ALL=(TRAIN,), requests=inputs, validate=validate, p=p
    )
    return m


def marker():
    return source().marker(TRAIN)


@cache
def checked():
    first = source().checked(TRAIN)[0]
    other = n.checked(f.MODEL)
    left = n.check_rows(marker(), h.STORAGE, 384)[0]
    right = n.check_rows(n.marker(f.MODEL), n.SITES * n.D * 4, 384)[0]
    if left != right:
        raise ValueError("Different tokenization across training backends")
    return first, other


def job():
    base = list(h.jobs())[-1]
    return replace(
        base,
        key="action-prefix-training",
        marker=marker(),
        command=("flock", ".local/action-prefix.lock", "python3", "-Bu", SCRIPT.name),
        requires=(h.native.BUILD, n.marker(f.MODEL), f.DONE),
    )


def run():
    f.checked()
    n.checked(f.MODEL)
    source().ROOT.mkdir(parents=True, exist_ok=True)
    source().run()
    checked()
    print("Matched CPU and GPU training tokens", len(inputs(TRAIN)), flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
