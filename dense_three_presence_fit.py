"""Train two context pointers with explicit missing evidence and a small action readout."""

import math
import struct
from itertools import groupby
from pathlib import Path

import dense_three_presence_trace as capture
from binding_portable import checksum
from width_study import read

d, t, prev = capture.d, capture.t, capture.prev
old = prev.edit
ROOT = capture.ROOT
SCRIPT = Path(__file__)
READY = ROOT / "fit.json"
BASE, KEYS, VOTE, SMALL, NEG, RESET = ORDER = (
    "joint",
    "locate",
    "evidence",
    "compact",
    "reverse",
    "restore",
)
MODES = {BASE: 4, KEYS: 5, VOTE: 6, SMALL: 7, NEG: 6}
W, D = t.e.W, t.e.D
MATRIX = struct.Struct("<9f")
SAVING = 2 * D * 4 - MATRIX.size


def config():
    return {
        "driver": checksum(SCRIPT),
        "contexts": read(capture.READY)["digest"],
        "original": old.checked()["files"][old.BOTH],
        "panel": read(d.READY)["digest"],
    }


def supervision(seq, y, item, name):
    # An absent target is represented by the last prompt token. The reader
    # sees every context position, with no list of eligible spans.
    binary = item["gold"].split()[0]
    label = min(t.e.TAGS.index(binary), 2)
    if y[0] != d.c.s.WORDS[binary][0]:
        raise ValueError("Changed command")
    dates = [line for line in item["user"].splitlines() if "Catalog card " in line]
    matches = [k for k, a in enumerate(dates) if a.startswith(name + " exhibit.")]
    found = len(matches)
    if found != int(label != 0):
        raise ValueError("Unexpected subject record")
    month = number = len(seq) - 1
    if found:
        field = t.f.p.DIGIT
        runs = [
            [i for i, _ in g]
            for is_digit, g in groupby(
                enumerate(seq), lambda z: field <= z[1] < field + 10
            )
            if is_digit
        ]
        cards = [i for i, r in enumerate(runs) if len(r) == 3]
        if len(cards) != len(dates):
            raise ValueError("Non-unique training card")
        k = cards[matches[0]]
        month = runs[k - 2][0]
        date = dates[matches[0]].split("Sample month ")[1].split(".")[0]
        if (
            len(runs[k - 2]) != 4
            or len(runs[k - 1]) != 2
            or "".join(str(seq[i] - field) for i in runs[k - 2] + runs[k - 1])
            != date.replace("-", "")
            or (label == 1 and y[3:10] != seq[month : month + 7])
        ):
            raise ValueError("Wrong training month")
    if label == 2:
        candidates = [i for i in t.c.decimals(seq)[1:] if y[6:9] == seq[i : i + 3]]
        if len(candidates) != 1:
            raise ValueError("Changed training observation")
        number = candidates[0]
    return month, number, label


def targets():
    doc = d.checked()
    examples = list(d.examples(doc["names"]))
    return [
        supervision(*doc["data"][i], examples[i], doc["names"][examples[i]["index"]])
        for i in capture.indices()
    ]


def states():
    import numpy as np

    stage = capture.stage()
    seq = capture.training()
    source = stage.checked()
    lengths = np.array(list(map(len, seq)))
    x = np.zeros((len(seq), max(lengths), W), np.float32)
    for i, (q, (offset, _)) in enumerate(zip(seq, stage.spans(seq), strict=True)):
        z = np.memmap(
            source,
            mode="r",
            dtype="<f2",
            offset=offset,
            shape=(len(stage.LAYERS), len(q), W),
        )
        x[i, : len(q)] = t.f.gate.normalize(
            z[stage.LAYERS.index(12)].astype(np.float32)
        )
    return x, lengths


def margins(x, lengths, w):
    import numpy as np

    s = x @ w
    last = s[np.arange(len(x)), lengths - 1].copy()
    s[np.arange(x.shape[1])[None, :] >= lengths[:, None] - 1] = -np.inf
    return s.max(axis=1) - last, s.argmax(axis=1)


def readout(m, y):
    import numpy as np

    if m.shape != (len(y), 2) or set(y) != {0, 1, 2}:
        raise ValueError("Expected two margins and three actions")
    design = np.column_stack([m, np.ones(len(y))])
    weights = np.linalg.lstsq(design, np.eye(3)[y], rcond=1e-8)[0].T.astype("<f4")
    if not np.isfinite(weights).all():
        raise ValueError("Invalid readout")
    return weights, int(((design @ weights.T).argmax(axis=1) == y).sum())


def path(arm):
    if arm not in ORDER:
        raise ValueError("Unknown availability edit")
    return old.path(old.BOTH) if arm in (BASE, RESET) else ROOT / (arm + ".bin")


def offset(which):
    if which not in (2, 4):
        raise ValueError("Changed another pointer")
    return 11280 + t.e.HEADER.size + 4 * W * which


def merge(parent):
    _, start, stride = d.refit.boundaries(parent)
    rows = [struct.unpack_from(f"<{D}f", parent, start + k * stride) for k in range(3)]
    fused = struct.pack(f"<{D}f", *(sum(a) for a in zip(*rows, strict=True)))
    return parent[:start] + fused + parent[start + 3 * stride :]


def pack(parent, arm, keys, weights):
    if (
        arm not in MODES
        or len(keys) != 2
        or any(len(k) != W * 4 for k in keys)
        or len(weights) != 9
    ):
        raise ValueError("Wrong availability dimensions")
    if arm == BASE:
        return parent
    head, _, _ = d.refit.boundaries(parent)
    raw = bytearray(parent)
    struct.pack_into("<i", raw, head, MODES[arm])
    for k, w in zip((2, 4), keys, strict=True):
        raw[offset(k) : offset(k) + 4 * W] = w
    if arm == SMALL:
        raw = merge(raw)
    if arm != KEYS:
        raw += MATRIX.pack(
            *[-v if arm == NEG and i % 3 != 2 else v for i, v in enumerate(weights)]
        )
    return bytes(raw)


def checked(file=READY):
    doc = t.j.c.load(file, config())
    parent = path(BASE).read_bytes()
    keys = [path(KEYS).read_bytes()[offset(k) : offset(k) + 4 * W] for k in (2, 4)]
    w = MATRIX.unpack(path(VOTE).read_bytes()[-MATRIX.size :])
    if (
        set(doc["files"]) != set(MODES)
        or not all(map(math.isfinite, w))
        or path(SMALL).stat().st_size != len(parent) - SAVING
    ):
        raise ValueError("Changed head layout")
    for arm in MODES:
        if checksum(path(arm)) != doc["files"][arm] or path(arm).read_bytes() != pack(
            parent, arm, keys, w
        ):
            raise ValueError("Unexpected change outside selected rows")
    if any(
        not 0 <= v <= n
        for v, n in zip(doc["training"], [168, 72, 96, 144, 240], strict=True)
    ):
        raise ValueError("Impossible training diagnostic")
    return doc


def fit():
    if READY.exists():
        return checked()
    import numpy as np

    cfg = config()
    x, lengths = states()
    month, number, y = np.array(targets()).T
    print("Verified contexts", x.shape, flush=True)
    raw, stats, features = [], [], []
    for target in (month, number):
        w = t.f.optimize(x, target, lengths)
        raw.append(w.tobytes())
        margin, where = margins(x, lengths, w)
        features.append(margin)
        present = target != lengths - 1
        stats.extend(
            [
                int((present & (where == target) & (margin > 0)).sum()),
                int((~present & (margin < 0)).sum()),
            ]
        )
        print("Location and absence", stats[-2:], flush=True)
    weights, ok = readout(np.array(features).T, y)
    stats.append(ok)
    parent = path(BASE).read_bytes()
    files = {}
    for arm in MODES:
        if arm != BASE:
            path(arm).write_bytes(pack(parent, arm, raw, weights.ravel()))
        files[arm] = checksum(path(arm))
    t.j.c.save(READY, cfg, {"files": files, "training": stats}, checked)
    print("Verified development availability", stats, "saved", SAVING, flush=True)


def job():
    from campaign import Work

    return Work(
        "three-presence-fit",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--three-presence-fit",
        ),
        (capture.READY, old.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit()
