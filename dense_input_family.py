"""Retest the frozen calibration rule with all eight tool contexts represented."""

from collections import Counter
from functools import cache
from pathlib import Path

import dense_input_balance as b
from binding_portable import checksum
from skills_probe import digest
from width_study import read

d, a, c = b.d, b.a, b.c
WIDTHS = b.WIDTHS
EDITS = b.EDITS
RESTORE = b.RESTORE
SCRIPT = Path(__file__)
ROOT = b.ROOT / "families"
DONE = ROOT / "identities.json"
key = a.key


def family_mask(topics):
    order = list(dict.fromkeys(topics))
    if len(order) != 8 or set(Counter(topics).values()) != {2}:
        raise ValueError("Unbalanced training topics")
    work = [i // 8 % 4 != 3 for i in range(128)]
    tools = [order.index(k) % 4 != 3 for k in topics for _ in range(8)]
    if work.count(False) != 32 or tools.count(False) != 32:
        raise ValueError("Unbalanced calibration")
    return work * 3 + tools


@cache
def mask():
    import work_preserve as w

    lessons = w.f.lessons()
    labels = list(dict.fromkeys(q[0]["name"] for q in lessons))[:8]
    selected = [q for q in lessons if q[0]["name"] in labels]
    catalog = read(w.f.e.SNAPSHOT)
    tools = [w.f.rows(q, catalog) for q in selected]
    examples = a.c.d.examples()[0]
    groups = w.s.lessons.lessons()[:16]
    if (
        len(groups) != 16
        or any(len(t) != 8 for t, _ in groups)
        or any(len(z) != 8 for z in tools)
        or ([x for t, _ in groups for x in t], [x for t in tools for x in t])
        != tuple(examples)
    ):
        raise ValueError("Archive order changed")
    return tuple(family_mask([q[0]["name"] for q in selected]))


def split():
    import numpy as np

    return np.array(mask(), dtype=bool), b.split()[1]


def config():
    return {
        "driver": checksum(SCRIPT),
        "previous": b.config(),
        "reference": read(b.DONE)["digest"],
        "training": digest(mask()),
    }


def files(w, m):
    model, adapter = a.files(w, RESTORE)
    return model, adapter if m == RESTORE else ROOT / (key(w, m) + ".gguf")


@cache
def stage():
    study = d.previous.isolate(b)
    study.ROOT, study.DONE, study.config, study.files, study.split = (
        ROOT,
        DONE,
        config,
        files,
        split,
    )
    return study


def checked(file=DONE, verify=False):
    return stage().checked(file, verify)


def run():
    if DONE.exists():
        return checked(verify=True)
    b.checked()
    return stage().run()


def job():
    from campaign import Work

    return Work(
        "input-sort-families",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--input-families"),
        (a.DONE, b.DONE, a.e.DONE, a.j.DONE, a.cap.wide.SEEN, a.cap.wide.native.SEEN),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
