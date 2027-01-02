"""Measure the two decoded factors on all three scanner wordings, after fitting."""

import math
from functools import cache
from pathlib import Path

import dense_reasoning_binding_switch as s
from binding_portable import checksum
from width_study import read

u, f = s.diagnostic, s.f
SCRIPT = Path(__file__)
DONE = s.ROOT / "scores.json"
FACTORS = ("position", "A first", "exit")


@cache
def config():
    s.experiment().checked()
    u.checked()
    return {
        "script": checksum(SCRIPT),
        "inputs": read(u.DONE)["digest"],
        "fit": read(s.DONE)["digest"],
    }


def checked(file=None):
    doc = s.base.b.ref.STORE.load(file or DONE, config())
    if (
        len(doc) != 18
        or [(p, word, factor) for p, word, factor, *_ in doc]
        != [
            (p, word, factor)
            for p in u.e.e.test.PANELS
            for word in u.g.b.FORMS
            for factor in FACTORS
        ]
        or any(not 0 <= v <= 48 or not math.isfinite(avg) for *_, v, avg in doc)
    ):
        raise ValueError("Unexpected gate diagnostic")
    return doc


def run():
    import numpy as np

    if DONE.exists():
        return checked()
    cfg = config()
    x, _, _, gap = f.inputs()
    weights = f.fit(x, gap)
    inputs = np.fromfile(u.DATA, dtype="<f4").reshape(u.N, f.W)
    labels = np.asarray([v for _, v in u.records()])
    out = []
    for i, panel in enumerate(u.e.e.test.PANELS):
        for j, form in enumerate(u.g.b.FORMS):
            start = 48 * (3 * i + j)
            sl = slice(start, start + 48)
            goal = labels[sl]
            if not (goal[::2] == -goal[1::2]).all():
                raise ValueError("Missing signal change")
            scores = inputs[sl] @ weights[[1, 2, 0]].T
            for name, z, target in zip(
                FACTORS, scores.T, (goal, np.ones(48), goal), strict=True
            ):
                margin = z * target
                out.append(
                    [panel, form, name, int((margin > 0).sum()), float(margin.mean())]
                )
    s.base.b.ref.STORE.save(DONE, cfg, out, checked)
    return checked()


def job():
    from campaign import Work

    return Work(
        "reasoning-binding-factors",
        DONE,
        ("bash", "run-reasoning-factors"),
        (u.DONE, s.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        for row in run():
            print(row)
