"""Measure the corrected full-width student with its search adapter resident."""

from pathlib import Path

import dense_holdout as h
import rule_vote_trace as trace
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, d = h.t, h.d
ROOT = d.ROOT / "recoverable"
SEEN = ROOT / "base.json"
BINARY = SEEN.with_suffix(".bin")
PARENT = d.ARMS[0]
BASE = t.model(PARENT)
TOOL = t.trained.path("plain")


def setup():
    trial = t.config(PARENT, "tools")
    return {
        "driver": checksum(Path(__file__)),
        "reference": trial,
        "inputs": d.PIN,
        "exe": checksum(trace.EXE),
        "capture": checksum(Path(d.__file__)),
    }


def verify_source():
    cfg = setup()["reference"]
    if checksum(BASE) != cfg["model"] or checksum(TOOL) != cfg["adapter"]:
        raise ValueError("Deployment changed")
    return cfg


def save(dest, config, data, check):
    pending = dest.with_suffix(".pending")
    write(pending, {"config": config, "data": data, "digest": digest(data)})
    check(pending)
    pending.replace(dest)


def load(file, cfg):
    doc = read(file)
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed study inputs or measurement")
    return doc["data"]


def checked(file=SEEN):
    data = load(file, setup())
    if (
        BINARY.stat().st_size != 768 * trace.STRIDE
        or checksum(BINARY) != data["sha256"]
    ):
        raise ValueError("Damaged measurements")
    return data


def run():
    if SEEN.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = setup()
    ref = verify_source()
    t.checked(PARENT, "tools")
    d.capture_file(BASE, ref["model"], d.inputs(), BINARY, adapter=TOOL)
    if verify_source() != ref:
        raise ValueError("Changed during capture")
    save(SEEN, cfg, {"sha256": checksum(BINARY)}, checked)
    print(
        "Verified 768 histories and 12 exact replays with the tool adapter", flush=True
    )


def job():
    from campaign import Work

    return Work(
        "recoverable-capture",
        SEEN,
        (*d.job().command[:-2], "dense_recover_capture.py"),
        (t.marker(PARENT, "tools"), h.marker(h.RESET), trace.DONE, d.FIT),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
