"""Capture command states with matched changes to which evidence is available."""

from functools import cache
from pathlib import Path

import dense_three_command_capture as old
import dense_three_span as data
import dense_three_span_fit as mapping
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = old.ROOT / "requests"
TRAIN = 2064
HELD = 120
N = TRAIN + 2 * HELD
REPEAT = tuple(range(2, N, 43))
s = isolated(old)
s.SCRIPT, s.ROOT, s.N, s.REPEATS, s.native = SCRIPT, ROOT, N, REPEAT, old.native
fit = old.fit


@cache
def examples():
    doc = data.checked()
    qs = list(data.examples(doc["names"]))
    states = doc["data"]
    seq = [x for x, y in states[: data.N]]
    labels = [mapping.slot(q["gold"].split()[0], 0, "opening") for q in qs[: data.N]]
    for i, k, x in data.train(doc):
        y = states[i][1]
        if i >= data.N or x != states[i][0] + y[:k]:
            raise ValueError("Incorrect prefix")
        seq.append(x)
        labels.append(
            mapping.slot(
                qs[i]["gold"].split()[0], k, "end" if k == len(y) - 1 else "body"
            )
        )
    if len(seq) != TRAIN or set(labels) != set(range(23)):
        raise ValueError("Missing operations")
    for start in (data.N, data.N + data.EXAM):
        for ix in range(data.HELD):
            base = start + data.PER * ix + 10 * (ix % 4)
            for j in range(base, base + 10):
                if qs[j]["index"] < data.TRAIN or qs[j]["state"] != j - base:
                    raise ValueError("Held history crossed subject boundary")
                seq.append(states[j][0])
                labels.append(mapping.slot(qs[j]["gold"].split()[0], 0, "opening"))
    if (
        len(seq) != N
        or len(labels) != N
        or N + len(REPEAT) > 2400
        or any(not 4 < len(v) < 488 for v in seq)
    ):
        raise ValueError("Changed sample size")
    keys = set(map(tuple, seq))
    if len(keys) != N:
        raise ValueError("Repeated history")
    return seq, labels


@cache
def inputs():
    seq = examples()[0]
    keys = set(map(tuple, seq))
    z = old.probe.tools.stage(fit.cap.CUTS[0])
    held = [
        v
        for name, b in z.s.PANELS
        for v in z.collect(z.batches(fit.BASE, name, 0), len(b.panel()))[0]
    ]
    for other in (
        held,
        old.probe.study.fresh.checked(),
        old.probe.study.words.data.checked(),
        [q[2:] for q in old.inputs()],
    ):
        if not keys.isdisjoint(map(tuple, other)):
            raise ValueError("A training or evaluation record was reused")
    return [[0, 0, *v] for v in seq]


def config(c):
    return {
        "source": checksum(SCRIPT),
        "runner": old.native.built(),
        "original": checksum(old.SCRIPT),
        "requests": digest(inputs()),
        "labels": digest(examples()[1]),
        "cut": c,
        "corpus": read(data.READY)["digest"],
        "operations": checksum(mapping.SCRIPT),
        "head": checksum(fit.head(c, fit.ROUTE)),
        "model": fit.cap.export.checked()["files"][c],
    }


s.inputs, s.config = inputs, config
marker, checked = s.marker, s.checked


def job(c):
    from campaign import Work

    return Work(
        "requests-capture-" + c,
        marker(c),
        (*fit.cap.twin.job(fit.cap.twin.CUTS[0]).command[:-2], SCRIPT.name, c),
        (old.native.BUILD, fit.marker(c), old.marker(c), data.READY),
    )


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(exist_ok=True, parents=True)
        s.run(sys.argv[1])
