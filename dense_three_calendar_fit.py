"""A four-weight update connecting the selected month to a measurement."""

import math
import struct
from functools import cache
from pathlib import Path

import dense_three_calendar_capture as cap

from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
C, panel = cap.C, cap.panel
ROOT = cap.ROOT / "fit"
READY = ROOT / "verified.json"
BASE, LINK, SHIFT, EARLY, LATE, ANTI, RESET = ORDER = (
    "refit",
    "link",
    "shift",
    "early",
    "late",
    "reverse",
    "restore",
)
EDITS = ORDER[1:-1]
SPLITS = ("training", "crossed", "single digit")
POLICY = cap.fit.parent.previous.POLICY
OFFSET = cap.fit.STOP - 16
SIZE = 868660
ROW = struct.Struct("<4f")


def head(c, a):
    if c != C or a not in ORDER:
        raise ValueError("Unknown month intervention")
    return cap.HEAD if a in (BASE, RESET) else ROOT / (a + ".head")


def config():
    return {
        "source": checksum(SCRIPT),
        "trace": read(cap.READY)["digest"],
        "base": checksum(cap.HEAD),
        "capture": checksum(cap.SCRIPT),
        "driver": checksum(cap.runner.SCRIPT),
        "objective": checksum(cap.fit.parent.previous.SCRIPT),
    }


def perturb(a, w):
    if len(w) != 4 or not all(map(math.isfinite, w)) or a not in ORDER:
        raise ValueError("Invalid month coefficients")
    if a in (BASE, RESET):
        return (0.0,) * 4
    if a == EARLY:
        return (*w[:2], 0.0, 0.0)
    if a == LATE:
        return (0.0, 0.0, *w[2:])
    if a == ANTI:
        return tuple(-v for v in w)
    return tuple(w)


def install(raw, a, w):
    if (
        len(raw) != SIZE
        or struct.unpack_from("<i", raw, POLICY) != (45,)
        or raw[OFFSET : OFFSET + 16] != bytes(16)
        or a not in EDITS
    ):
        raise ValueError("Changed refit layout")
    out = bytearray(raw)
    struct.pack_into("<i", out, POLICY, 47 if a == SHIFT else 46)
    ROW.pack_into(out, OFFSET, *perturb(a, w))
    return bytes(out)


def matrices(rows):
    import numpy as np

    if not rows:
        raise ValueError("No calendar states")
    length = np.array([h[0] for h, _, _ in rows])
    d = np.dtype(
        [
            ("score", "<f8"),
            ("match", "<f4", 4),
            ("shift", "<f4", 4),
            ("numbers", "<f4", 2),
        ]
    )
    if d.itemsize != cap.FIELD.size:
        raise ValueError("Bad capture stride")
    x = np.zeros((len(rows), max(length)), dtype=d)
    for i, (_, _, raw) in enumerate(rows):
        x[i, : length[i]] = np.frombuffer(raw, dtype=d)
    if any(not np.isfinite(x[k]).all() for k in d.names) or any(
        x[k].min() < 0 or x[k].max() > 1.00001 for k in ("match", "shift")
    ):
        raise ValueError("Invalid window scores")
    x["score"][np.arange(x.shape[1])[None, :] >= length[:, None]] = -np.inf
    if not np.array_equal(x["score"].argmax(1), [h[3] for h, _, _ in rows]):
        raise ValueError("Failed to reproduce the prior measurement selection")
    return x


def solve(training, targets):
    # The loss never receives test records or marked positions from held subjects.
    method = isolated(cap.fit.parent.previous)
    method.D = 4
    return method.location(training["match"], training["score"], targets).astype("<f4")


def selection(x, a, w):
    import numpy as np

    features = x["shift" if a == SHIFT else "match"]
    scores = x["score"] + features.astype(float) @ np.array(perturb(a, w))
    return scores.argmax(1)


def predictions(rows, x, j):
    import numpy as np

    # Predict just the gated first word. Later tokens always come from generation.
    ret = []
    for i, ((n, _, cut, _, _, slot, sign, gate), _, _) in enumerate(rows):
        k = j[i]
        if slot != 2 or gate < np.float32(0.7) or max(cut, k) + 2 >= n:
            ret.append(0)
            continue
        nums = x["numbers"][i]
        gap = (nums[k, 0] - nums[cut, 0]) + (nums[k + 2, 1] - nums[cut + 2, 1])
        ret.append(57445 if gap * sign > 0 else 14089)
    return ret


def compute():
    import numpy as np

    rows = cap.checked()
    x = matrices(rows)
    n = cap.TRAIN
    target = np.array([t[2] for _, t, _ in rows])
    w = solve(x[:n], target[:n])
    output = {"weights": w.astype(float).tolist(), "positions": {}, "first": {}}
    for a in ORDER[:-1]:
        j = selection(x, a, w)
        output["positions"][a] = j.tolist()
        output["first"][a] = predictions(rows[n:], x[n:], j[n:])
    return output


@cache
def checked(c=C, file=None):
    if c != C:
        raise ValueError("Unknown model")
    doc = cap.STORE.load(file or READY, config())
    raw = cap.HEAD.read_bytes()
    if doc["sha"] != {a: checksum(head(C, a)) for a in EDITS} or len(
        set(doc["sha"].values())
    ) != len(EDITS):
        raise ValueError("Missing or duplicate weights")
    if any(head(C, a).read_bytes() != install(raw, a, doc["weights"]) for a in EDITS):
        raise ValueError("Edit outside calendar terms")
    for col in ("positions", "first"):
        if set(doc[col]) != set(ORDER[:-1]):
            raise ValueError("Missing treatment")
    for a in ORDER[:-1]:
        if (
            len(doc["positions"][a]) != cap.N
            or any(not 0 <= p < 488 for p in doc["positions"][a])
            or len(doc["first"][a]) != cap.N - cap.TRAIN
            or set(doc["first"][a]) - {57445, 14089, 0}
        ):
            raise ValueError("Unmatched prediction")
    return doc


def run():
    if READY.is_file():
        return checked()
    cfg = config()
    d = compute()
    ROOT.mkdir(exist_ok=True, parents=True)
    raw = cap.HEAD.read_bytes()
    for a in EDITS:
        head(C, a).write_bytes(install(raw, a, d["weights"]))
    d["sha"] = {a: checksum(head(C, a)) for a in EDITS}
    cap.STORE.save(READY, cfg, d, lambda p: checked(C, p))
    print("Verified calendar coefficients and counterfactuals", flush=True)


def job():
    from campaign import Work

    return Work(
        "calendar-learn",
        READY,
        ("flock", ".local/coupled-rows.lock", "./run-block-cut", "--calendar-fit"),
        (cap.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
