"""Factor the effects of brief instructions and counterfactual evidence at a fixed depth."""

import math

import rule_depth_fit as base
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

extra = base.coverage
t = base.t
ROOT = extra.ROOT
DONE = ROOT / "files.json"
ARMS = extra.ARMS


def job():
    from campaign import Work

    return Work(
        "rule-depth-mix",
        DONE,
        ("./torch-run", "rule_depth_mix.py"),
        (extra.DONE, base.DONE),
    )


def config():
    old = read(base.DONE)
    new = extra.checked()
    if (
        old["config"] != base.config()
        or old["digest"] != digest(old["data"])
        or old["data"]["start"] != 5
    ):
        raise ValueError("Different original repair")
    return {
        "version": 1,
        "original": old["digest"],
        "new": new["states"],
        "source": old["config"]["source"],
        "methods": {k: list(v) for k, v in ARMS.items()},
    }


def indices(old, new):
    import numpy as np

    _, _, kind, split, outputs = old
    _, _, label, part, decisions = new
    if not (part == "fit").all():
        raise ValueError("Unexpected new split")
    eligible = split == "fit"
    originals = np.flatnonzero(eligible)
    tools = np.flatnonzero(eligible & (kind == "tools"))
    other = len(eligible) + np.flatnonzero(label == "twin")
    short = len(eligible) + np.flatnonzero(label == "mixed")
    full = len(eligible) + np.flatnonzero(label == "long")
    if (
        len(short) != 24 * 22
        or len(full) != len(short)
        or len(tools) != len(other)
        or len(tools) != 319
        or len(originals) != 1023
        or not np.array_equal(outputs[tools], decisions[other - len(eligible)])
        or not np.array_equal(
            decisions[short - len(eligible)], decisions[full - len(eligible)]
        )
    ):
        raise ValueError("Unmatched position counts")
    return {
        arm: np.concatenate(
            (originals, short if brief else full, other if twins else tools)
        )
        for arm, (brief, twins) in ARMS.items()
    }


def validate(data):
    if (
        set(data["files"]) != set(ARMS)
        or set(data["errors"]) != set(ARMS)
        or data["positions"] != 1870
    ):
        raise ValueError("Incomplete calibration experiment")
    if len({v["sha256"] for v in data["files"].values()}) != len(ARMS):
        raise ValueError("Identical model")
    for v in data["errors"].values():
        if set(v) != set(base.KINDS) or not all(0 <= x < math.inf for x in v.values()):
            raise ValueError("Invalid check error")


def checked():
    doc = read(DONE)
    data = doc["data"]
    validate(data)
    if doc["config"] != config() or digest(data) != doc["digest"]:
        raise ValueError("Training changed")
    size = read(base.DONE)["data"]["files"]["cut"]["bytes"]
    for k, rec in data["files"].items():
        if (
            rec["bytes"] != size
            or base.path(k).stat().st_size != size
            or checksum(base.path(k)) != rec["sha256"]
        ):
            raise ValueError("File changed")
    return data


def run():
    import numpy as np

    cfg = config()
    parent = t.r.model.path("project")
    if checksum(parent) != cfg["source"]:
        raise ValueError("Source changed")
    gg = base.bit_tensors.library()
    q = gg.GGUFReader(str(parent))
    plan = base.directory(q, 5)
    name = "blk.5.ffn_down.weight"
    w = plan[1][name]
    if int(w.tensor_type) != base.packer.Q3:
        raise ValueError("Unexpected precision")

    def decode(data):
        return gg.dequantize(data.reshape(t.HIDDEN, -1), w.tensor_type)

    raw = decode(w.data)
    old = base.arrays(read(t.DONE)["config"]["positions"], 0)
    new = base.arrays(read(extra.DONE)["config"]["positions"], 0, extra.STATES)
    x = np.vstack((old[0], new[0]))
    y = np.vstack((old[1], new[1]))
    files = {}
    errors = {}
    choices = indices(old, new)
    for arm, take in choices.items():
        if len(take) != 1870:
            raise ValueError("Unequal calibration")
        delta = base.regress(x[take], y[take])
        packed = base.packer.pack(np.ascontiguousarray(raw + delta))
        files[arm] = base.export(gg, q, plan, name, packed, arm)
        scores = base.errors(old[1], old[0] @ (decode(packed) - raw).T, *old[2:])
        errors[arm] = scores["check"]
        print("Verified", arm, len(take), errors[arm], flush=True)
    if checksum(parent) != cfg["source"] or cfg != config():
        raise ValueError("Changed fit")
    data = {"positions": len(choices["longone"]), "files": files, "errors": errors}
    validate(data)
    write(DONE, {"config": cfg, "digest": digest(data), "data": data})
    checked()


if __name__ == "__main__":
    run()
