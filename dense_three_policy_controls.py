"""Matched free-generation controls on exactly the action training study's two held panels."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_blind_source as source
import dense_three_policy_trial as t
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = t.ROOT / "reference"
n, p, q = t.n, t.p, t.q
z = n.z
FULL = "3B"
BASE, SMALL = n.MODELS
CONDITIONS = {BASE: z.fit.BASE, SMALL: z.fit.BOTH}


@cache
def stage(split, full):
    if split not in p.TEST:
        raise ValueError("Unknown comparison")
    m = isolated(p.ref if full else z)
    m.ROOT = ROOT / split / ("original" if full else "compact")
    m.panel = p.reference(split).panel
    settings = {
        "control": checksum(SCRIPT),
        "frames": p.validate(),
        "panel_code": checksum(q.SCRIPT),
        "held": split,
    }
    if full:
        m.config = lambda mode: {
            **source.config(mode),
            "cases": p.ref.digest(p.panel(split)),
            **settings,
        }
    else:
        m.setup = z.setup
        original = m.config
        m.config = lambda c, a: {**original(c, a), **settings}
    return m


def marker(c, s):
    if c == FULL:
        return stage(s, True).marker(p.ref.DIRECT)
    return stage(s, False).marker(c, CONDITIONS[c])


def checked(c, s):
    if c == FULL:
        return stage(s, True).checked(p.ref.DIRECT)
    r = stage(s, False).checked(c, CONDITIONS[c])
    if r[5][:288] != t.checked(c, t.fit.RESET)[s][3][:288]:
        raise ValueError("Different test prefixes")
    return r


def run(c):
    if c == FULL:
        import torch

        from rule_cross import signature

        torch.set_num_threads(3)
        if signature(source.ROLE) != source.SOURCE:
            raise ValueError("Changed full checkpoint")
        model = source.FullModel(source.infer.Student(role=source.ROLE, direct=True))
    for s in p.TEST:
        m = stage(s, c == FULL)
        m.ROOT.mkdir(exist_ok=True, parents=True)
        if c == FULL:
            m.run(p.ref.DIRECT, model)
        else:
            m.run(c, CONDITIONS[c])
        checked(c, s)
        print("Verified independent control", c, s, flush=True)


def jobs():
    from campaign import Work

    starter = z.trial.prior.job()
    for c in n.MODELS:
        deps = [t.marker(c, t.fit.RESET)]
        if c != BASE:
            deps.append(marker(BASE, p.CHANGED))
        yield replace(
            starter,
            key="free-actions-" + c,
            marker=marker(c, p.CHANGED),
            command=(*starter.command[:-2], SCRIPT.name, c),
            requires=tuple(deps),
        )
    yield Work(
        "free-actions-original",
        marker(FULL, p.CHANGED),
        ("./torch-run", SCRIPT.name, FULL),
        (source.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
