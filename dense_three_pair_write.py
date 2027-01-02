"""Locate interacting decision rows using paired training states across two sizes."""

import itertools
import math
import struct
from functools import cache
from pathlib import Path

import dense_three_exchange_trial as t
import dense_three_readapt_fit as fit
from binding_portable import checksum
from width_study import read

m = t.m
SCRIPT = Path(__file__)
ROOT = t.screen.ROOT / "coupled"
READY = ROOT / "screen.json"
BIG, SMALL = m.SOURCE, m.SMALL
BASE, RESET = t.FROZEN, m.RESET
RULE, VALUE, PAIR, CONTROL, THREE, FOUR, FULL = EDITS = (
    "rule",
    "mean",
    "pair",
    "control",
    "three",
    "four",
    "full",
)
ORDER = (BASE, *EDITS, RESET)
MASKS = dict(
    zip(ORDER, ("", "0", "2", "02", "24", "024", "0234", "01234", ""), strict=True)
)
WIDTH = 4 * fit.W
N = fit.cap.twin.N


def subsets():
    return ["".join(k) for n in range(6) for k in itertools.combinations("01234", n)]


def head(c, a):
    if c != SMALL or a not in ORDER:
        raise ValueError("Unknown deployment")
    if a in (BASE, RESET):
        return m.head(BIG, BASE)
    return ROOT / (a + ".head")


def bank(c):
    return fit.head(c, fit.TRANSPORT).read_bytes()[-fit.LENGTH :]


def edit(raw, old, new, mask, width=WIDTH):
    if (
        width < 1
        or len(old) != 5 * width
        or len(new) != len(old)
        or mask not in subsets()
        or raw.count(old) != 1
    ):
        raise ValueError("Expected one complete five-row table")
    i = raw.index(old)
    if i < 8 or raw[i - 8 : i] != struct.pack("<ii", 5, 0):
        raise ValueError("Unexpected selection format")
    result = bytearray(raw)
    for k in mask:
        j = int(k) * width
        if new[j : j + width] == old[j : j + width]:
            raise ValueError("Unchanged replacement")
        result[i + j : i + j + width] = new[j : j + width]
    return bytes(result)


def config():
    return {
        "program": checksum(SCRIPT),
        "parent": checksum(head(SMALL, BASE)),
        "models": read(fit.cap.export.READY)["digest"],
        "fit": checksum(fit.SCRIPT),
        "rows": [read(fit.marker(c))["digest"] for c in (BIG, SMALL)],
        "states": [
            read(fit.cap.marker(c, p))["digest"]
            for c in (BIG, SMALL)
            for p in fit.cap.VIEWS
        ],
        "views": list(fit.cap.VIEWS),
        "masks": MASKS,
        "native": m.old.fit.native(m.old.fit.LOGIC).built(),
    }


def weights():
    original = head(SMALL, BASE).read_bytes()
    old, new = bank(BIG), bank(SMALL)
    return {a: edit(original, old, new, MASKS[a]) for a in EDITS}


def replay(source, before, after):
    import numpy as np

    if (
        source.ndim != 3
        or source.shape[-1] != 5
        or before.shape != source.shape
        or after.shape != source.shape
        or not all(np.isfinite(x).all() for x in (source, before, after))
    ):
        raise ValueError("Unmatched projection values")
    out = {}
    target = fit.old.product(source)
    for key in subsets():
        chosen = [str(i) in key for i in range(5)]
        h = fit.old.product(np.where(chosen, after, before))
        out[key] = [
            (h * target > 0).sum(axis=1).tolist(),
            float(np.sqrt(np.mean((h - target) ** 2))),
        ]
    return out


def training():
    import numpy as np

    def scores(c):
        x = np.stack(
            [
                fit.cap.basis.states(fit.cap.stage(c, p).checked())[0]
                for p in fit.cap.VIEWS
            ]
        )
        return x

    def rows(c):
        return np.frombuffer(bank(c), "<f4").reshape(5, fit.W).T

    source = scores(BIG) @ rows(BIG)
    x = scores(SMALL)
    return replay(source, x @ rows(BIG), x @ rows(SMALL))


def validate(values):
    if set(values) != set(subsets()):
        raise ValueError("Missing row subset")
    for counts, error in values.values():
        if (
            len(counts) != len(fit.cap.VIEWS)
            or any(type(k) is not int or not 0 <= k <= N for k in counts)
            or not (math.isfinite(error) and error >= 0)
        ):
            raise ValueError("Invalid sign comparison")
    for n, a in ((2, PAIR), (3, THREE), (4, FOUR)):
        ranking = sorted(
            (k for k in values if len(k) == n), key=lambda k: (-sum(values[k][0]), k)
        )
        if ranking[0] != MASKS[a] or (n == 2 and ranking[1] != MASKS[CONTROL]):
            raise ValueError("Training ranking no longer reproduced")


@cache
def checked(c=SMALL, file=READY):
    if c != SMALL:
        raise ValueError("Only the smaller body is edited")
    doc = fit.STORE.load(file, config())
    validate(doc["scores"])
    edits = weights()
    if set(doc["files"]) != set(EDITS) or len(set(edits.values())) != len(EDITS):
        raise ValueError("Unregistered projections")
    for a, raw in edits.items():
        if head(c, a).read_bytes() != raw or checksum(head(c, a)) != doc["files"][a]:
            raise ValueError("Physical row change differs from prediction")
    return doc


def run():
    if READY.exists():
        return checked()
    fit.cap.validate_inputs()
    for c in (BIG, SMALL):
        fit.checked(c)
    m.checked(SMALL)
    cfg = config()
    values = training()
    validate(values)
    ROOT.mkdir(exist_ok=True, parents=True)
    for a, raw in weights().items():
        head(SMALL, a).write_bytes(raw)
    doc = {"scores": values, "files": {a: checksum(head(SMALL, a)) for a in EDITS}}
    fit.STORE.save(READY, cfg, doc, lambda p: checked(SMALL, p))
    print(
        "Verified row combinations and serialized edits",
        len(values),
        len(EDITS),
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "coupled-rows-write",
        READY,
        ("flock", ".local/coupled-rows.lock", "./run-block-cut", "--coupled-rows"),
        (fit.marker(BIG), fit.marker(SMALL), m.old.fit.marker(BIG), t.screen.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
