"""Collect the deployed compact student's fit activations with search always enabled."""

import math
from pathlib import Path

import dense_thought_trial as prior
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f, p, m = prior.fit, prior.p, prior.m
g = f.guard
ROOT = f.ROOT / "resident"
SEEN = ROOT / "captured.json"
PAD = g.PAD


def training():
    return f.t.panels()[f.t.FIT]


def pad():
    return f.prior.path(PAD)


def setup():
    return {
        "source": checksum(Path(__file__)),
        "inputs": digest([q.prompt for q in training()]),
        "adapter": checksum(pad()),
        "base": f.net.config(prior.BASE),
        "exe": checksum(f.net.n.EXE),
        "active": read(g.marker(PAD))["digest"],
        "original": read(f.SEEN)["digest"],
    }


def captured(file=SEEN):
    doc = m.load(file, setup())
    raw = SEEN.with_suffix(".bin")
    native = f.captured()["rows"]
    if (
        len(doc["rows"]) != p.N
        or not 0 < doc["seconds"] < 1e6
        or any(
            a[0] != b[0] or len(a[2]) != len(b[2]) or not all(map(math.isfinite, a[2]))
            for a, b in zip(doc["rows"], native, strict=True)
        )
        or raw.stat().st_size != 8 * p.N * p.D
        or checksum(raw) != doc["sha256"]
    ):
        raise ValueError("Unmatched fit inputs")
    return doc


def run():
    if SEEN.exists():
        return captured()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = setup()
    g.observed(PAD)
    if cfg["adapter"] != f.prior.files()[PAD]["sha256"]:
        raise ValueError("Wrong resident adapter")
    data = p.execute(training(), pad(), True, SEEN)
    m.save(SEEN, cfg, data, captured)
    print("Verified resident training inputs", p.N, flush=True)


def job():
    from campaign import Work

    return Work(
        "resident-thought-capture",
        SEEN,
        (*f.net.n.job().command[:-1], "dense_resident_capture.py"),
        (f.SEEN, g.marker(PAD), prior.marker(prior.RESET, True)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
