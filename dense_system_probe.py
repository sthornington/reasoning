"""Probe full next-token distributions after a matched system state transplant."""

import math
import sys
from pathlib import Path
from time import monotonic

import dense_system as s
from binding_portable import checksum
from skills_probe import digest
from width_study import read

ROOT = s.ROOT / "probe"
SCORE = ROOT / "scores.json"
COUNTS = (256, 131072)
STAGES = ("begin", "middle", "end", "tools")


def modes(k):
    s.marker(k)
    swaps = () if k == s.WIDE else (s.DONOR, *s.PARTS)
    return s.RAW, s.SELF, *swaps, s.RESET


def marker(k):
    s.marker(k)
    return ROOT / (k + ".json")


def path(k, mode):
    if mode not in modes(k):
        raise ValueError("Unknown test")
    return ROOT / (k + "-" + mode + ".f32")


def config(k):
    return {
        "source": checksum(Path(__file__)),
        "setup": s.config(k),
        "record": read(s.marker(k))["digest"],
        "panel": digest(s.cases()[1]),
    }


def checked(k, file=None, deep=False):
    info = s.c.load(file or marker(k), config(k))
    if set(info) != set(modes(k)) or info[s.SELF]["logits"] != info[s.RESET]["logits"]:
        raise ValueError("Incomplete rollback")
    for mode, rec in info.items():
        file = path(k, mode)
        if (
            file.stat().st_size != math.prod(COUNTS) * 4
            or (deep and checksum(file) != rec["logits"])
            or not 0 < rec["seconds"] < math.inf
            or rec["buffers"] != info[s.SELF]["buffers"]
        ):
            raise ValueError("Damaged predictions")
    return info


def probe(k):
    dest = marker(k)
    if dest.exists():
        return checked(k, deep=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(k)
    s.checked(k)
    paths = s.verify(k)
    _, questions = s.cases()
    info = {}
    for mode in modes(k):
        output = path(k, mode)
        bank = "-" if mode == s.RAW else s.state(k, mode)
        start = monotonic()
        budget = s.call(
            paths, ("measure", bank, output), questions, output.with_suffix(".log")
        )
        elapsed = monotonic() - start
        info[mode] = {"seconds": elapsed, "logits": checksum(output), "buffers": budget}
        print("Recorded", k, mode, len(questions), round(elapsed, 2), flush=True)
    s.checked(k)
    if s.verify(k) != paths or config(k) != cfg:
        raise ValueError("Changed deployment")
    s.c.save(dest, cfg, info, lambda z: checked(k, z, deep=True))
    print("Verified rollback", k, flush=True)


def score_config():
    return {
        "driver": checksum(Path(__file__)),
        "native": {k: read(marker(k))["digest"] for k in s.LAYOUTS},
    }


def roots(logits):
    import numpy as np

    if logits.ndim != 2 or not np.isfinite(logits).all():
        raise ValueError("Invalid logits")
    shifted = logits.astype(np.float64)
    shifted -= shifted.max(axis=1, keepdims=True)
    np.exp(shifted, out=shifted)
    shifted /= shifted.sum(axis=1, keepdims=True)
    return np.sqrt(shifted, out=shifted)


def accumulate(x, y, tools):

    if x.shape != y.shape or len(x) != 8:
        raise ValueError("Missing matched prompts")
    a, z = roots(x), roots(y)
    left, right = (
        ([0, 0, 3, 7], [2, 4, 6, 5]) if tools else ([0, 2, 4, 6], [1, 3, 5, 7])
    )
    ref = a[left] - a[right]
    delta = z[left] - z[right] - ref
    power = lambda v: float((v * v).sum())
    return [
        power(a - z) / 2,
        power(delta),
        power(ref),
        int((x.argmax(1) != y.argmax(1)).sum()),
    ]


def summarize(reference, candidate):
    if candidate.shape != reference.shape or len(candidate) != 256:
        raise ValueError("Wrong panel")
    rows = []
    for j in range(0, 256, 64):
        parts = [
            accumulate(reference[i : i + 8], candidate[i : i + 8], j == 192)
            for i in range(j, j + 64, 8)
        ]
        h, error, denom, changes = map(sum, zip(*parts, strict=True))
        if denom <= 0:
            raise ValueError("Degenerate changes")
        rows.append([h / 64, error / denom, changes])
    return rows


def comparisons():
    for k in s.LAYOUTS:
        yield k, "split", k, s.RAW, s.SELF
        if k != s.WIDE:
            for m in modes(k)[1:-1]:
                yield k, m, s.WIDE, s.SELF, m


def scores(file=SCORE):
    data = s.c.load(file, score_config())
    if set(data) != set(s.LAYOUTS):
        raise ValueError("Missing layouts")
    for k in s.LAYOUTS:
        if set(data[k]) != {m for a, m, *_ in comparisons() if a == k}:
            raise ValueError("Missing intervention")
        for rows in data[k].values():
            if len(rows) != 4 or any(
                not (
                    0 <= h <= 1
                    and 0 <= e < math.inf
                    and type(n) == int
                    and 0 <= n <= 64
                )
                for h, e, n in rows
            ):
                raise ValueError("Bad scores")
    return data


def measure():
    import numpy as np

    if SCORE.exists():
        return scores()
    cfg = score_config()
    arrays = {}
    for k in s.LAYOUTS:
        checked(k, deep=True)
        for m in modes(k)[:-1]:
            arrays[k, m] = np.memmap(path(k, m), mode="r", dtype="<f4", shape=COUNTS)
    data = {k: {} for k in s.LAYOUTS}
    for k, name, gold, base, m in comparisons():
        data[k][name] = summarize(arrays[gold, base], arrays[k, m])
        print("Comparison", k, name, data[k][name], flush=True)
    if score_config() != cfg:
        raise ValueError("Changed scores")
    s.c.save(SCORE, cfg, data, scores)


def jobs():
    from campaign import Work

    base = (*s.c.d.job().command[:-2], "dense_system_probe.py")
    for k in s.LAYOUTS:
        yield Work("system-probe-" + k, marker(k), (*base, k), (s.marker(k),))
    yield Work(
        "system-probe-score",
        SCORE,
        ("./torch-run", "dense_system_probe.py", "score"),
        tuple(marker(k) for k in s.LAYOUTS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "score":
            measure()
        else:
            probe(sys.argv[1])
