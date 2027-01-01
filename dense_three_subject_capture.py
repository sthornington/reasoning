"""Record position-wise activation similarity and repeat the earlier measurements."""

import array
import sys
from pathlib import Path
from types import SimpleNamespace

import dense_three_repeat_fit as prior
import dense_three_subject_runner as runner
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = runner.ROOT / "contacts"
LENGTH, CHANNELS = 512, 4
d = prior.d
old = prior.cap
stage = isolated(d.old)
stage.ROOT, stage.SCRIPT, stage.native = ROOT, SCRIPT, runner.reader
SIZE = old.SAMPLE.size + LENGTH * CHANNELS * 4
stage.N, stage.STRIDE, stage.REPEATS = d.N, SIZE, d.REPEATS
stage.fit = SimpleNamespace(
    cap=prior.old.time.cap,
    checked=prior.checked,
    head=prior.head,
    ROUTE=prior.EXACT,
)
stage.inputs = d.inputs
marker = stage.marker
original = stage.checked


def config(c):
    return {
        "script": checksum(SCRIPT),
        "source": checksum(runner.SCRIPT),
        "probe": runner.reader.built(),
        "baseline": read(prior.marker(c))["digest"],
        "samples": read(old.marker(c))["digest"],
        "head": checksum(prior.head(c, prior.EXACT)),
        "inputs": old.config(c),
    }


def validate(v, n, q):
    if (
        len(v) != LENGTH * CHANNELS
        or n > LENGTH
        or not 0 <= q < n
        or not all(abs(x) <= 1.00001 for x in v)
        or any(v[n * CHANNELS :])
        or any(v[q * CHANNELS : (q + 2) * CHANNELS])
    ):
        raise ValueError("Invalid subject similarities")


def checked(c, file=None):
    path = original(c, file)
    with path.open("rb") as src, old.checked(c).open("rb") as ref:
        for x in d.inputs():
            first = src.read(old.SAMPLE.size)
            if first != ref.read(old.SAMPLE.size):
                raise ValueError("Baseline evidence drift")
            q = int(old.SAMPLE.unpack(first)[16])
            validate(array.array("f", src.read(SIZE - len(first))), len(x) - 2, q)
    return path


stage.config, stage.checked = config, checked


def job(c):
    from campaign import Work

    return Work(
        "subject-map-record-" + c,
        marker(c),
        (*old.job(c).command[:-2], SCRIPT.name, c),
        (prior.marker(c), old.marker(c), runner.reader.BUILD),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(exist_ok=True, parents=True)
        stage.run(sys.argv[1])
