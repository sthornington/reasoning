"""Measure similarity to another span without examining token identities."""

import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import dense_three_evidence_trial as previous
import dense_three_repeat_runner as runner
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = runner.ROOT / "scores"
d = previous.axes.depth
SAMPLE = struct.Struct("<18f")
stage = isolated(d.old)
stage.ROOT, stage.SCRIPT, stage.native = ROOT, SCRIPT, runner.reader
stage.N, stage.STRIDE, stage.REPEATS = d.N, SAMPLE.size, d.REPEATS
stage.fit = SimpleNamespace(
    cap=previous.time.cap,
    checked=previous.checked,
    head=previous.head,
    ROUTE=previous.BASE,
)
stage.inputs = d.inputs
marker = stage.marker
original = stage.checked


def config(c):
    return {
        **d.config(c),
        "source": checksum(SCRIPT),
        "measure": checksum(runner.SCRIPT),
        "source_file": read(previous.marker(c))["digest"],
        "runner": runner.reader.built(),
        "head": checksum(previous.head(c, previous.BASE)),
    }


def validate(v, n):
    if (
        len(v) != 18
        or not all(math.isfinite(x) and abs(x) <= 1.00001 for x in v[:16])
        or not all(0 <= x < n and x == int(x) for x in v[16:])
    ):
        raise ValueError("Invalid repeated-pattern measurement")
    for i in range(0, 16, 4):
        if v[i + 2] > min(v[i], v[i + 1], v[i + 3]) + 1e-6:
            raise ValueError("Inconsistent span similarity")


def checked(c, file=None):
    output = original(c, file)
    with output.open("rb") as binary:
        for row in d.inputs():
            validate(SAMPLE.unpack(binary.read(SAMPLE.size)), len(row) - 2)
    return output


stage.config, stage.checked = config, checked


def job(c):
    from campaign import Work

    return Work(
        "repeat-vector-capture-" + c,
        marker(c),
        (
            *previous.time.cap.twin.job(previous.time.cap.twin.CUTS[0]).command[:-2],
            SCRIPT.name,
            c,
        ),
        (previous.marker(c), d.marker(c), runner.reader.BUILD),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(exist_ok=True, parents=True)
        stage.run(sys.argv[1])
