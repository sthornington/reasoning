"""Separate residual additions, runtime scoring error and matched decision effects."""

import itertools
import math
import subprocess
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import rule_vote_trace as tr
from inquiry import write
from skills_probe import digest
from width_study import read

v, f = tr.v, tr.f
ROOT = tr.ROOT
DONE = ROOT / "sites.json"
SPLITS = ("first", "last")
METHODS = ("attention", "feed-forward")
LABELS = ("earthquake", "wave", "excess")
dot = math.sumprod


def readout():
    with TemporaryDirectory(dir=ROOT) as tmp:
        target = Path(tmp) / "readout.bin"
        subprocess.run(
            [v.HEAD, v.BASE, target, "extract"], check=True, stdout=subprocess.PIPE
        )
        return list(f.VECTOR.iter_unpack(target.read_bytes()))


def amounts(states, final, alpha, yes, no):
    weights = [w * (y - n) for w, y, n in zip(alpha, yes, no, strict=True)]
    scaled = [a * w for a, w in zip(states[-1], alpha, strict=True)]
    scale = dot(final[:-4], scaled) / dot(scaled, scaled)
    discrepancy = max(
        abs(z - x * scale) for x, z in zip(scaled, final[:-4], strict=True)
    )
    if not 0 <= discrepancy < 5e-5 or not scale > 0:
        raise ValueError("Wrong final normalization")
    prefix = [0.0] + [dot(h, weights) * scale for h in states]
    terms = [b - a for a, b in itertools.pairwise(prefix)]
    # GPU activation quantization and reduction are outside the float decomposition.
    error = f.margin(final[-4:]) - prefix[-1]
    if not all(math.isfinite(x) for x in (*terms, error)):
        raise ValueError("Invalid score")
    return terms + [error], discrepancy


def contrast(row):
    if len(row) != 18:
        raise ValueError("Incomplete record")

    def gap(start):
        lo, eq, hi = [row[start + i + 1] - row[start + i + 2] for i in (0, 3, 6)]
        return eq, eq - (lo + hi) / 2

    wave, w = gap(0)
    quake, q = gap(9)
    return quake, wave, q - w


def fields(series):
    if len(series) != 432:
        raise ValueError("Missing prompts")
    return [
        [contrast(v) for v in zip(*series[i : i + 18], strict=True)]
        for i in range(0, 432, 18)
    ]


def means(panel):
    return [
        [fmean(u) for u in zip(*block, strict=True)]
        for block in zip(*panel, strict=True)
    ]


def select(training):
    if len(training) != 53:
        raise ValueError("Missing site or runtime remainder")
    result = []
    for i, kind in enumerate(METHODS):
        options = list(range(2 - i, 52, 2))
        a = max(options, key=lambda k: (training[k][2], -k))
        b = min(options, key=lambda k: (abs(training[k][2]), k))
        c = max(options, key=lambda k: (training[k][0], -k))
        if a == b or training[a][2] <= 0:
            raise ValueError("No distinct positive effect")
        result.append([kind, a, b, c])
    return result


def cfg():
    return {
        "version": 1,
        "trace": tr.checked(),
        "sites": 52,
        "split": 12,
        "labels": list(LABELS),
    }


def checked(doc=None):
    doc = read(DONE) if doc is None else doc
    if doc["config"] != cfg() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed decomposition")
    data = doc["data"]
    terms = data["values"]
    if any(len(row) != 53 or not all(math.isfinite(k) for k in row) for row in terms):
        raise ValueError("Invalid additions")
    signals = fields(terms)
    if data["selection"] != select(means(signals[:12])):
        raise ValueError("Unreproducible sites")
    ref = tr.gpu.checked("parent")["cross"]
    for total, row in zip(ref, terms, strict=True):
        if abs(f.margin(total) - math.fsum(row)) > 1e-7:
            raise ValueError("Incorrect total margin")
    return data, signals


def run():
    config = cfg()
    if f.identity() != config["trace"]["config"]["parent"]["identity"]:
        raise ValueError("Mismatched export")
    head = readout()
    terms = []
    errors = []
    with tr.TRACE.open("rb") as h:
        for i in range(432):
            states = list(f.VECTOR.iter_unpack(h.read(f.VECTOR.size * 52)))
            final = f.CAPTURE.unpack(h.read(f.CAPTURE.size))
            row, error = amounts(states, final, *head)
            terms.append(row)
            errors.append(error)
    train = means(fields(terms)[:12])
    data = {"selection": select(train), "values": terms, "max_error": max(errors)}
    doc = {"config": config, "data": data, "digest": digest(data)}
    _, signals = checked(doc)
    write(DONE, doc)
    print(
        "Verified", data["selection"], data["max_error"], max(abs(x[-1]) for x in terms)
    )
    for split in (signals[:12], signals[12:]):
        averages = means(split)
        print(
            "Total", *[round(math.fsum(col), 4) for col in zip(*averages, strict=True)]
        )
        for kind, *choices in data["selection"]:
            print(kind, [(j // 2, [round(x, 4) for x in averages[j]]) for j in choices])


if __name__ == "__main__":
    run()
