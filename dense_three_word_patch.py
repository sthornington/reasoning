"""Separate a wording effect on the pair mean from its effect on the changed premise."""

import math
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_donor_trial as donor
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
engine = donor.stage()
control = donor.control
ROOT = donor.fit.ROOT / "paired-wording"
PANEL, MODEL = donor.FRESH, donor.fit.transfer.SWAP
NATIVE, RESTORE = "native", "restore"
COPY, OPPOSITE, MEAN, CHANGE, CENTER = PATCH = (
    "exchange",
    "opposite",
    "mean",
    "change",
    "center",
)
ORDER = NATIVE, *PATCH, RESTORE
VIEWS = {"familiar": "words", "words": "familiar"}
logic = control.logic


def paired(qs, values, treatment):
    """Indices depend only on matched designs. Do not inspect the answer key."""
    if (
        treatment not in PATCH
        or len(qs) != len(values)
        or not all(map(math.isfinite, values))
    ):
        raise ValueError("Invalid signal exchange")

    def key(q):
        tag, view, kind, problem = q.group.split("-")
        if (
            tag != "repeat"
            or view not in (*VIEWS, "structure")
            or kind != q.kind
            or q.side not in (0, 1)
            or q.direction not in (0, 1)
        ):
            raise ValueError("Unexpected panel")
        return (kind, problem, q.direction, q.code), view, q.side

    index = {key(q): v for q, v in zip(qs, values, strict=True)}
    groups = {k for k, _, _ in index}
    if not groups or len(index) != len(qs) or len(index) != 6 * len(groups):
        raise ValueError("Missing or repeated matched question")
    out = []
    for q in qs:
        k, view, i = key(q)
        if view == "structure":
            out.append(None)
            continue
        own, other = index[k, view, i], index[k, view, 1 - i]
        alt, reverse = index[k, VIEWS[view], i], index[k, VIEWS[view], 1 - i]
        diff = (own - other) / 2
        out.append(
            {
                COPY: alt,
                OPPOSITE: reverse,
                MEAN: diff + (alt + reverse) / 2,
                CHANGE: (own + other) / 2 + (alt - reverse) / 2,
                CENTER: diff,
            }[treatment]
        )
    return out


@cache
def original():
    engine.checked(PANEL, donor.fit.RESET)
    return engine.checked(PANEL, MODEL)[:2]


@cache
def requests(arm):
    source = donor.requests(PANEL)
    if arm in (NATIVE, RESTORE):
        return source
    projected = paired(donor.fresh.questions(), original()[1], arm)
    return [
        req
        if val is None
        else [1, logic.WORD.unpack(logic.FLOAT.pack(val))[0], *req[2:]]
        for req, val in zip(source, projected, strict=True)
    ]


def validate(result, baseline, seq):
    replies, signal = result[:2]
    old, prior = baseline
    if prior != signal:
        raise ValueError("Changed the upstream calculation")
    for reply, orig, request in zip(replies, old, seq, strict=True):
        if reply != orig and (not request[0] or reply[0][0] == orig[0][0]):
            raise ValueError("Drift in an inactive or identical continuation")


@cache
def stage(arm):
    if arm not in ORDER:
        raise ValueError("Unknown wording treatment")
    z = isolated(control)
    z.ROOT, z.ARMS = ROOT, {PANEL: ORDER}
    z.gain = SimpleNamespace(**vars(control.gain))
    z.gain.BASE, z.gain.RESET = NATIVE, RESTORE
    z.gain.adapter = lambda _: MODEL
    z.gain.head = lambda _: donor.head(MODEL)
    z.fit = donor.fit
    z.requests = lambda panel: requests(arm)
    z.config = lambda panel, name: {
        **donor.config(panel, MODEL),
        "intervention": name,
        "script": checksum(SCRIPT),
        "source": read(engine.marker(PANEL, MODEL))["digest"],
        "requests": digest(requests(arm)),
    }
    check = z.checked

    @cache
    def checked(panel, name, file=None):
        if panel != PANEL or (name != arm and (arm, name) != (RESTORE, NATIVE)):
            raise ValueError("Mixed delivery conditions")
        result = check(panel, name, file)
        validate(result, original(), requests(arm))
        return result

    z.checked = checked
    return z


def jobs():
    from campaign import Work

    deps = [
        engine.marker(PANEL, donor.fit.RESET),
        donor.fresh.REF,
        control.runner.BUILD,
    ]
    for arm in ORDER:
        p = stage(arm).marker(PANEL, arm)
        yield Work(
            "premise-word-" + arm,
            p,
            (*control.t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(p)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (name,) = sys.argv[1:]
        stage(name).run(PANEL, name)
