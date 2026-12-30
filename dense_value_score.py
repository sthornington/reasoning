"""Evaluate projected values separately from the paired next-token effects."""

import math
from pathlib import Path

import dense_value_probe as p
from binding_portable import checksum
from width_study import read

v, s = p.v, p.s
d = v.prior.d
SCORE = p.ROOT / "scores.json"
PARTS = ("first", "second", "negation")
SIZES = (112, 112, 32)
ACT = (s.SELF, v.BACK, v.TWO)
NATIVE = (s.RAW, v.REVERSE)


def config():
    return {
        "source": checksum(Path(__file__)),
        "probe": checksum(Path(p.__file__)),
        "metrics": checksum(Path(d.__file__)),
        "inputs": {k: read(p.marker(k))["digest"] for k in s.LAYOUTS},
    }


def observed(k):

    sections = s.cases()[0]
    base = s.state(k, s.SELF).read_bytes()
    wide = s.state(s.WIDE, s.SELF).read_bytes()
    x = v.training(base, sections)
    a, b = v.regression(x, v.training(wide, sections) - x)
    held = lambda raw: v.matrices(raw, sections)[0][2:]
    prior = held(base)
    target = held(wide) - prior
    prediction = prior @ a @ b
    power = lambda z: float((z * z).sum())
    if not power(target) > 0 or not power(prediction) > 0:
        raise ValueError("No held-out signal")
    data = {}
    for m, sign in zip(v.WEIGHTS, (1, -1), strict=True):
        raw = p.path(k, m).with_suffix(".bin").read_bytes()
        p.protected(base, raw, sections)
        shift = held(raw) - prior
        data[m] = [
            power(target - shift) / power(target),
            power(shift - sign * prediction) / power(prediction),
            float(
                (shift * (sign * prediction)).sum()
                / math.sqrt(power(shift) * power(prediction))
            ),
        ]
    return data


def responses(target, source):
    if target.shape != source.shape or len(target) != sum(SIZES):
        raise ValueError("Unexpected response shape")
    out = {}
    start = 0
    for name, size in zip(PARTS, SIZES, strict=True):
        parts = [
            d.accumulate(target[i : i + 8], source[i : i + 8], False)
            for i in range(start, start + size, 8)
        ]
        h, error, norm, flips = map(sum, zip(*parts, strict=True))
        if norm <= 0:
            raise ValueError("Degenerate contrast")
        out[name] = [h / size, error / norm, flips]
        start += size
    return out


def improved(data, m, controls, split):
    row = data[m][split]
    return all(row[i] < data[c][split][i] for c in controls for i in range(2))


def decisions(entry):
    weights = entry["values"]
    acts = entry["effects"]
    return {
        "localized": all(improved(acts, v.ONE, ACT, k) for k in PARTS[:2]),
        "values": weights[v.EDIT][0] < min(1, weights[v.REVERSE][0]),
        "answers": all(improved(acts, v.EDIT, NATIVE, k) for k in PARTS[:2]),
    }


def checked(file=SCORE):
    data = s.c.load(file, config())
    if set(data) != set(v.CUTS):
        raise ValueError("Incomplete evaluation")
    for k, entry in data.items():
        if set(entry["values"]) != set(v.WEIGHTS) or set(entry["effects"]) != set(
            p.modes(k)
        ) - {s.RESET, p.BACK}:
            raise ValueError("Missing controls")
        for err, dis, sim in entry["values"].values():
            if not (
                0 <= err < math.inf
                and 0 <= dis < math.inf
                and -1.000001 <= sim <= 1.000001
            ):
                raise ValueError("Invalid value correspondence")
        for rows in entry["effects"].values():
            if set(rows) != set(PARTS):
                raise ValueError("Missing draw")
            for key, n in zip(PARTS, SIZES, strict=True):
                h, rel, flips = rows[key]
                if not (
                    0 <= h <= 1
                    and 0 <= rel < math.inf
                    and type(flips) is int
                    and 0 <= flips <= n
                ):
                    raise ValueError("Invalid comparison")
    return data


def run():
    import numpy as np

    if SCORE.exists():
        return checked()
    cfg = config()
    v.checked()
    for k in s.LAYOUTS:
        s.checked(k)
        p.checked(k, deep=True)

    def logits(k, m):
        return np.memmap(p.path(k, m), dtype="<f4", mode="r", shape=d.COUNTS)

    data = {}
    for k in v.CUTS:
        effects = {}
        for setting in (p.SPLIT, p.NATIVE):
            wide = logits(s.WIDE, setting[0])
            for arm in setting[:-1]:
                effects[arm] = responses(wide, logits(k, arm))
        data[k] = {"values": observed(k), "effects": effects}
        print("Verified", k, decisions(data[k]), flush=True)
    if config() != cfg:
        raise ValueError("Different inputs")
    s.c.save(SCORE, cfg, data, checked)


def job():
    from campaign import Work

    return Work(
        "value-score",
        SCORE,
        ("./torch-run", "dense_value_score.py"),
        tuple(p.marker(k) for k in s.LAYOUTS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
