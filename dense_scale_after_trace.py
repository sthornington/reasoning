"""Capture legal and alternative answer continuations on the fitting split only."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_stop as z
from binding_portable import checksum
from width_study import read

t, j, c, s = z.t, z.j, z.c, z.s
d = t.d
SCRIPT = Path(__file__)
ROOT = z.ROOT / "training"
ORDER = (c.BASE, "own", c.RESET)
N = t.r.N
POSITIONS = ("first", "yes", "no", "other-yes", "other-no")


def expand(qs, seq):
    result = z.extend(qs, seq)
    for k in (0, 1):
        for q, tokens in zip(qs, seq, strict=True):
            other = "ab" if q.code == "word" else "word"
            result.append(tokens + [z.TOKENS[s.CODES[other][k]]])
    n = len(seq)
    if len(set(map(tuple, result))) != 5 * n or any(len(v) > 512 for v in result):
        raise ValueError("Invalid calibration examples")
    for i in range(n):
        if {result[j * n + i][-1] for j in range(1, 5)} != set(z.TOKENS.values()):
            raise ValueError("Missing counterfactual")
    return result


def inputs():
    qs = s.study()[s.TRAIN]
    ids = t.r.origin.inputs()[s.TRAIN]
    if (
        len(ids) != N
        or ids != d.x.examples()[:N]
        or any(not q.group.startswith(s.TRAIN + "-") for q in qs)
    ):
        raise ValueError("Unexpected training partition")
    return {"train": expand(qs, ids)}


@cache
def stage():
    a = j.d.previous.isolate(t.r)
    a.ROOT = ROOT
    a.ORDER = ORDER
    a.MODES = ("own",)
    a.TOTAL = len(POSITIONS) * N
    a.REPEATS = tuple(range(0, a.TOTAL, 48))
    a.SPLITS = ("train",)
    a.origin = SimpleNamespace(inputs=inputs)
    a.deployment = t.deployment

    def config(m):
        return {
            "driver": checksum(SCRIPT),
            "recorder": checksum(t.r.SCRIPT),
            "native": c.trace.built(),
            "file": t.deployment(m)[1],
            "tokens": z.TOKENS,
            "append": checksum(z.SCRIPT),
            "fit": read(d.v.stage().marker(c.BASE))["digest"],
            "panel": read(s.SEAL)["digest"],
            "mode": m,
        }

    a.config = config
    return a


def validate(m):
    a = stage()
    doc = a.checked(m, verify=True)
    if m in (c.BASE, c.RESET):
        prior = d.v.stage()
        size = c.trace.stride(c.W)
        before = prior.checked(c.BASE)
        if before["rows"][:N] != doc["rows"][:N]:
            raise ValueError("Training decisions changed")
        with (
            prior.marker(c.BASE).with_suffix(".bin").open("rb") as src,
            a.marker(m).with_suffix(".bin").open("rb") as current,
        ):
            for _ in range(N):
                if current.read(size) != src.read(size):
                    raise ValueError("Training inputs changed")
    return doc


def jobs():
    from campaign import Work

    deps = [z.stage().marker(c.RESET), d.READY, d.v.stage().marker(c.RESET)]
    for m in ORDER:
        yield Work(
            "after-answer-train-" + m,
            stage().marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(stage().marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        m = sys.argv[1]
        stage().run(m)
        validate(m)
