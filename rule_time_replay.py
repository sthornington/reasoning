"""Measure temporal edits on fifth-panel states from the intact Project file."""

import math

import rule_time_gate as fit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r = fit.r
DONE = fit.ROOT / "replay.json"


def job():
    from campaign import Work

    return Work(
        "rule-time-replay",
        DONE,
        ("./torch-run", "rule_time_replay.py"),
        (fit.DONE, r.marker("Fifth")),
    )


def config(data):
    baseline = r.checked("Fifth")
    spec = read(r.marker("Fifth"))["config"]
    parent = read(fit.DONE)["config"]
    if (
        spec["model"] != parent["parent"]
        or spec["rows"] != parent["rows"]
        or "Fifth" in parent["train"]
    ):
        raise ValueError("Mixed fitted and measured positions")
    return {
        "version": 1,
        "states": baseline["states"],
        "rows": spec["rows"],
        "files": {"project": spec["model"], **data["files"]},
    }


def validate(cfg, scores):
    if (
        set(scores) != set(cfg["files"])
        or scores["project"][-1] != 0
        or any(
            len(v) != 3 or not all(0 <= x < math.inf for x in v)
            for v in scores.values()
        )
    ):
        raise ValueError("Invalid replay scores")


def checked(data):
    doc = read(DONE)
    if doc["config"] != config(data) or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed replay")
    validate(doc["config"], doc["data"])
    return doc["data"]


def run():
    import numpy as np

    import bit_tensors

    gg = bit_tensors.library()
    with r.trial.mix.source_snapshot():
        cfg = config(fit.checked())
        states = fit.report.activations("Fifth")
        samples = tuple(
            np.stack(states[s][i]).astype(np.float64)
            for s in ("empty", "after")
            for i in (0, 1)
        )
        scores = {}
        for k, sha in cfg["files"].items():
            path = fit.PARENT if k == "project" else fit.path(k)
            source = gg.GGUFReader(str(path))
            tensor = r.b.p.values(source)[0]
            gate = gg.dequantize(
                tensor.data.reshape(r.b.WIDTH, 12 * 144)[cfg["rows"]],
                tensor.tensor_type,
            ).astype(np.float64)
            if checksum(path) != sha:
                raise ValueError("Changed fitted file")
            if k == "project":
                base = gate
            scores[k] = fit.errors(samples, fit.signed((gate - base).T))
        validate(cfg, scores)
        if checksum(r.states("Fifth")) != cfg["states"]:
            raise ValueError("Changed activation inputs")
    write(DONE, {"config": cfg, "data": scores, "digest": digest(scores)})
    print("Verified", scores)


if __name__ == "__main__":
    run()
