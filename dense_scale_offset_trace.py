"""Training-only inputs for a paired SiLU offset at two physical widths."""

import random
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_after_fit as after
from binding_portable import checksum
from skills_probe import digest
from width_study import read

d, t, c, j = after.d, after.t, after.c, after.j
x, a, z = d.x, after.a, after.impact.z
ROOT = after.ROOT / "offset"
SCRIPT = Path(__file__)
SMALL, WIDE = "small", "wide"
WIDTHS = (SMALL, WIDE)
ORDER = (c.BASE, c.RESET)
PARTIAL = 384
SEED = 281623
N = a.N
TOTAL = x.N + 2 * N + PARTIAL


def subset(seqs, n):
    if len(set(map(tuple, seqs))) != len(seqs) or min(map(len, seqs)) < 6:
        raise ValueError("Incomplete training sequences")
    choices = set()
    exclude = set(map(tuple, seqs))
    rng = random.Random(SEED)
    order = list(range(len(seqs)))
    rng.shuffle(order)
    for idx in order:
        seq = seqs[idx]
        cut = len(seq) - 1 if idx % 3 == 0 else rng.randrange(5, len(seq))
        key = tuple(seq[:cut])
        if len(key) >= 5 and key not in exclude:
            choices.add(key)
    if len(choices) < n:
        for idx in order:
            seq = seqs[idx]
            key = tuple(seq[: -rng.randint(2, 4)])
            if len(key) >= 5 and key not in exclude:
                choices.add(key)
            if len(choices) >= n:
                break
    if len(choices) < n:
        raise ValueError("Too few distinct partial prompts")
    return [list(v) for v in rng.sample(sorted(choices), n)]


@cache
def inputs():
    seq = x.examples()[: x.N]
    opened = a.inputs()["train"][: 3 * N]
    if opened[:N] != seq[:N]:
        raise ValueError("Unexpected calibration")
    rows = opened + seq[N:] + subset(seq, PARTIAL)
    if (
        len(rows) != TOTAL
        or len(set(map(tuple, rows))) != TOTAL
        or any(not 4 < len(seq) <= 512 for seq in rows)
    ):
        raise ValueError("Invalid calibration")
    return {"train": rows}


def source(size):
    if size not in WIDTHS:
        raise ValueError("Unknown size")
    return x.deployment(x.FIT if size == SMALL else x.PARENT)


@cache
def stage(size):
    if size not in WIDTHS:
        raise ValueError("Unknown size")
    u = j.d.previous.isolate(t.r)
    u.ROOT = ROOT / size
    u.TOTAL = TOTAL
    u.REPEATS = tuple(range(0, TOTAL, 48))
    u.ORDER = ORDER
    u.MODES = ()
    u.SPLITS = ("train",)
    u.origin = SimpleNamespace(inputs=inputs)
    u.deployment = lambda _: source(size)

    def config(m):
        return {
            "driver": checksum(SCRIPT),
            "recorder": checksum(t.r.SCRIPT),
            "prefixes": checksum(a.SCRIPT),
            "source": source(size)[1],
            "mode": m,
            "size": size,
            "ids": digest(inputs()),
            "native": c.trace.built(),
            "exports": read(after.READY)["digest"],
        }

    u.config = config
    return u


def jobs():
    from campaign import Work

    for size in WIDTHS:
        u = stage(size)
        needs = [after.READY, x.marker(x.BACK)]
        for m in ORDER:
            yield Work(
                "offset-trace-" + size + "-" + m,
                u.marker(m),
                (*j.c.d.job().command[:-2], SCRIPT.name, size, m),
                tuple(needs),
            )
            needs.append(u.marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        size, m = sys.argv[1:]
        stage(size).run(m)
