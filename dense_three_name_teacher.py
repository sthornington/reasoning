"""Probe the 120B teacher's sensitivity to the requested record on calibration cubes."""

from functools import cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import dense_three_donor as donor
import dense_three_roles_data as data
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = data.ROOT / "teacher-selection"
READY = ROOT / "teacher.json"
BATCH = 8
COUNT = 768
SEED = 813198
SITE = 65
BASE, RESET = donor.NATIVE, donor.RESTORE
BIAS, ROLE, SHAM = "bias", "selection", "shuffled"
ARMS = (BASE, BIAS, ROLE, SHAM, RESET)
CUBE = tuple(product((0, 1), repeat=3))


@cache
def questions():
    qs = sorted(
        [q for q in data.questions() if q.code == "word"],
        key=lambda q: (q.kind, q.world, q.limit, q.direction, q.query, q.left, q.right),
    )
    if len(qs) != COUNT or len({q.prompt for q in qs}) != COUNT:
        raise ValueError("Missing calibration questions")
    for i in range(0, COUNT, BATCH):
        batch = qs[i : i + BATCH]
        if (
            len({(q.kind, q.world, q.limit, q.direction) for q in batch}) != 1
            or tuple((q.query, q.left, q.right) for q in batch) != CUBE
        ):
            raise ValueError("Mismatched teacher comparisons")
    return qs


def component(h, arm):
    import numpy as np

    if h.ndim != 2 or len(h) != BATCH or arm not in (BIAS, ROLE, SHAM):
        raise ValueError("Unknown contrast")
    signs = np.array(
        [
            (1 - 2 * name) * (1 if arm == BIAS else left - right)
            for name, left, right in CUBE
        ],
        dtype=float,
    )
    effect = signs @ h / (signs @ signs)
    if arm == SHAM:
        effect = effect[np.random.default_rng(SEED).permutation(h.shape[1])]
    return signs[:, None] * effect


def patch(values, arm, _pair=None):
    import numpy as np

    if values.shape != (BATCH, len(donor.SITES), donor.probe.D):
        raise ValueError("Invalid teacher state shape")
    h = values[:, donor.SITES.index(SITE)]
    delta = -component(h, arm)
    if not np.isfinite(delta).all() or not np.any(delta):
        raise ValueError("Degenerate projection")
    return SITE, delta.astype("<f4").tobytes()


@cache
def teacher():
    z = isolated(donor)
    z.ROOT, z.READY, z.SCRIPT = ROOT, READY, SCRIPT
    z.COUNT, z.BATCH, z.SEED, z.ARMS = COUNT, BATCH, SEED, ARMS
    z.data = SimpleNamespace(READY=data.READY, panel=data.cases)
    z.questions, z.patch = questions, patch
    original = z.encode

    def encode(tok):
        seq = original(tok)
        for q, ids in zip(questions(), seq, strict=True):
            text = tok.decode(ids)
            if text.count(q.prompt) != 1 or text.count(data.cases.s.SYSTEM) != 1:
                raise ValueError("Altered question or system message")
        return seq

    z.encode = encode
    config = z.config
    z.config = lambda: {
        **config(),
        "runner": checksum(donor.SCRIPT),
        "calibration": checksum(data.SCRIPT),
        "site": SITE,
    }
    check = z.checked
    z.checked = lambda file=READY: check(file)
    return z


def job():
    from campaign import Work

    return Work(
        "record-component-teacher",
        READY,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (data.READY, donor.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        data.inputs().checked()
        teacher().run()
