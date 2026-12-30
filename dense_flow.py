"""Trace how compression changes the inputs that subsequent layers actually see."""

import sys

import dense_trial as t
import rule_vote_trace as native
from binding_portable import checksum
from inquiry import write
from width_study import read

d = t.d
ROOT = d.ROOT / "flow"
FIT = ROOT / "files.json"
PARENT_REPEAT = "flow-parent-repeat"
ORDER = (d.PACKED, *d.ARMS[:2], *d.FLOW_ORDER, PARENT_REPEAT)


def key(k):
    if k not in ORDER:
        raise ValueError("Unknown path")
    return d.ORIGINAL if k == PARENT_REPEAT else k


def marker(k):
    key(k)
    return ROOT / (k + ".json")


def binary(k):
    return marker(k).with_suffix(".bin")


def config(k):
    return {
        "version": 1,
        "name": k,
        "model": t.info(key(k))["model"],
        "parent": d.capture_config(),
        "runtime": t.search.c.m.runtime.checked(),
        "reference": read(d.TRACED)["sha256"],
    }


def checked(k, file=None):
    doc = read(file or marker(k))
    if (
        doc["config"] != config(k)
        or binary(k).stat().st_size != 768 * native.STRIDE
        or checksum(binary(k)) != doc["sha256"]
    ):
        raise ValueError("Mismatched residual capture")
    if k == PARENT_REPEAT and doc["sha256"] != d.traced()["sha256"]:
        raise ValueError("Changed parent state on replay")
    if k == d.FLOW_RESET and doc["sha256"] != checked(d.PACKED)["sha256"]:
        raise ValueError("Changed compressed reference")
    return doc


def capture(k):
    if marker(k).exists():
        checked(k)
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(k)
    d.traced()
    d.capture_file(t.model(key(k)), cfg["model"], d.inputs(), binary(k))
    tmp = marker(k).with_suffix(".pending")
    write(tmp, {"config": cfg, "sha256": checksum(binary(k))})
    checked(k, tmp)
    tmp.replace(marker(k))
    print("Verified all 768 histories and twelve exact repeats for", k, flush=True)


def capture_job(k):
    from campaign import Work

    index = ORDER.index(k)
    deps = [d.TRACED, t.edits.DONE]
    if index:
        deps.append(marker(ORDER[index - 1]))
    if k in d.FLOW_ORDER:
        deps.append(FIT)
    return Work(
        "flow-path-" + k,
        marker(k),
        (*d.job().command[:-2], "dense_flow.py", k),
        tuple(deps),
    )


def initial():
    from campaign import Work

    yield capture_job(d.PACKED)
    yield Work(
        "flow-paired-fit",
        FIT,
        ("./torch-run", "dense_flow_fit.py"),
        (marker(d.PACKED), t.edits.DONE, d.TRACED),
    )


def follow():
    for k in ORDER[1:]:
        yield capture_job(k)


def trials(modes):
    from campaign import Work

    for mode in modes:
        for i, k in enumerate(d.FLOW_ORDER):
            parents = [FIT, marker(PARENT_REPEAT), t.marker(d.PACKED, mode)]
            if i:
                parents.append(t.marker(d.FLOW_ORDER[i - 1], mode))
            if mode in t.ADAPTED:
                parents.append(t.trained.DONE)
            if mode in ("reserve", "resident"):
                parents.extend([t.TEACHER, t.L.INPUTS])
            if mode == "year":
                parents.append(t.search.season.marker("teacher"))
            yield Work(
                "flow-" + mode + "-" + k,
                t.marker(k, mode),
                (*d.job().command[:-2], "dense_trial.py", k, mode),
                tuple(parents),
            )


if __name__ == "__main__":
    capture(sys.argv[1])
