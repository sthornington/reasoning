"""Compare tool corrections with correct, withheld or swapped continuation labels."""

import math
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import dense_turn_capture as cap
from binding_portable import checksum
from width_study import read

req = cap.req
FILES = req.FILES
SWITCH, INITIAL, SWAP = RULES = ("switch", "initial", "swap")
RESET = "rollback"
ARMS = (*RULES, RESET)
SCRIPT = "dense_turn_fit.py"


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown transfer student")
    return cap.stage().directory(k) / "learned.json"


def path(k, arm):
    if arm not in RULES:
        raise ValueError("Unknown label regime")
    return marker(k).parent / (arm + ".gguf")


def config(k):
    return {
        "driver": checksum(Path(__file__)),
        "implementation": checksum(Path(req.__file__)),
        "capture": checksum(Path(cap.__file__)),
        "baseline": req.config(k),
        "sources": [read(cap.stage().marker(x))["digest"] for x in (k, cap.parent.KEY)],
        "inputs": read(cap.cases.READY)["digest"],
    }


def training(data, wide):
    x, z = (d["records"][-96:] for d in (data, wide))
    if (
        data["tokens"] != wide["tokens"]
        or [v[:4] for v in x] != [v[:4] for v in z]
        or any(v[:2] != [320 + i, 0] or v[3] != -1 for i, v in enumerate(x))
    ):
        raise ValueError("Incompatible turn features")
    labels = [label for seq, label in cap.cases.checked()]
    indices = [i for i, y in enumerate(labels) if y in req.TOOLS]
    if indices != [i for i in range(96) if i % 8 not in (3, 7)]:
        raise ValueError("Unrecognized histories")
    return (
        x,
        labels,
        indices,
        {
            "before": req.counts(labels, [v[4] for v in x]),
            "wide": req.counts(labels, [v[4] for v in z]),
            "selected": [labels.count(y) for y in req.TOOLS],
        },
    )


def targets(rows, labels, scores):
    import numpy as np

    fact, web = req.TOOLS
    if labels != [fact, web, fact, web, fact, web] * 12:
        raise ValueError("Changed turn order")
    y = np.zeros((72, len(RULES), 2))
    for i, (row, label, pair) in enumerate(zip(rows, labels, scores, strict=True)):
        pos = i % 6
        swap = labels[i + 1] if pos == 3 else labels[i - 1] if pos == 4 else label
        for j, token in enumerate((label, label if pos < 3 else None, swap)):
            if token is None:
                continue
            col = req.TOOLS.index(token)
            rival = row[7] if row[4] == token else row[6]
            y[i, j, col] = max(0.0, 3 + rival - pair[col])
    return y


def checked(k, file=None):
    doc = req.c.load(file or marker(k), config(k))
    ref = req.joint.checked(k)["edits"][req.joint.JOINT]
    if (
        set(doc["edits"]) != set(RULES)
        or doc["selected"] != [36, 36]
        or not 0 <= doc["logit_error"] <= 0.5
    ):
        raise ValueError("Invalid measurement")
    for rule, stat in doc["edits"].items():
        dest = path(k, rule)
        if (
            any(stat[x] != ref[x] for x in ("bytes", "parameters", "model"))
            or dest.stat().st_size != req.joint.path(k, req.joint.JOINT).stat().st_size
            or checksum(dest) != stat["adapter"]
            or not all(
                0 <= stat[x] <= 0.1 for x in ("guard", "rounding_error", "preservation")
            )
            or not all(0 <= stat[x] < math.inf for x in ("response", "fit_error"))
        ):
            raise ValueError("File size or guard changed")
    for pair in (
        doc["before"],
        doc["wide"],
        *(x["approx"] for x in doc["edits"].values()),
    ):
        if len(pair) != 2 or not all(type(v) is int and 0 <= v <= 36 for v in pair):
            raise ValueError("Invalid tool counts")
    return doc


@lru_cache(maxsize=1)
def method():
    # The original fitter reads the two captures, then calls training and targets
    # before doing the same projection, ridge solve, storage and precision audit.
    fit = cap.parent.isolated(req)
    fit.ac = cap.stage()
    fit.parent = SimpleNamespace(KEY=cap.parent.KEY, stages=lambda: (cap.stage(),))
    fit.marker, fit.path, fit.config = marker, path, config
    fit.RULES, fit.ARMS, fit.RESET = RULES, ARMS, RESET
    fit.training, fit.targets, fit.checked = training, targets, checked
    return fit


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            "turn-fit-" + k,
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--turn-fit", k),
            (cap.stage().marker(k), cap.stage().marker(cap.parent.KEY), req.marker(k)),
        )


def run(k):
    for name in (cap.parent.KEY, k):
        cap.check(name)
    method().run(k)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
