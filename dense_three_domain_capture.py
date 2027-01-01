"""Single forward passes to separate evidence sensitivity from topic movement."""

import sys
from functools import cache
from pathlib import Path

import dense_three_domain_panel as data
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
s, old = data.s, data.s.orig.old
ROOT = data.ROOT / "capture"
N = data.N
REPEATS = tuple(range(5, N, 41))
stage = isolated(old)
stage.SCRIPT, stage.ROOT, stage.N, stage.REPEATS, stage.native = (
    SCRIPT,
    ROOT,
    N,
    REPEATS,
    old.native,
)


@cache
def inputs():
    rows = data.checked()["prompts"]
    if len(rows) != N or N + len(REPEATS) > 2400:
        raise ValueError("Inconsistent measurements")
    return [[0, 0, *v] for v in rows]


def config(c):
    return {
        "source": checksum(SCRIPT),
        "capture": checksum(old.SCRIPT),
        "runner": old.native.built(),
        "cut": c,
        "requests": digest(inputs()),
        "panel": read(data.READY)["digest"],
        "model": old.fit.cap.export.checked()["files"][c],
        "head": checksum(old.fit.head(c, old.fit.ROUTE)),
    }


stage.config, stage.inputs = config, inputs
marker, checked = stage.marker, stage.checked


def job(c):
    from campaign import Work

    driver = s.f.cap.twin.job(s.f.cap.twin.CUTS[0]).command[:-2]
    return Work(
        "domain-measure-" + c,
        marker(c),
        (*driver, SCRIPT.name, c),
        (data.READY, old.native.BUILD, s.marker(c)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(parents=True, exist_ok=True)
        stage.run(sys.argv[1])
