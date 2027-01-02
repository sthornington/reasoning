"""Score frozen decision weights on sealed CPU activations, including both followups."""

import math
import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_operand_delta as f
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
panel, c, n, cap = f.panel, f.c, f.n, f.cap
p, q = panel.p, panel.q
ROOT = f.ROOT / "replay"
NUMERIC = (panel.HELD, panel.TRANSFER)
TEST = NUMERIC + p.TEST


def marker(s):
    if s not in TEST:
        raise ValueError("Invalid holdout")
    return ROOT / (s + ".json")


def spec(s):
    f.checked()
    cap.checked(s)
    return {
        "script": checksum(SCRIPT),
        "weights": read(f.DONE)["digest"],
        "trace": read(cap.marker(s))["digest"],
        "split": s,
        "score": checksum(q.SCRIPT),
    }


def play(s, actions):
    items = p.panel(s)
    turns = dict(zip(panel.requests(s), actions, strict=True))
    first = [turns[k] for k in q.first(items)]
    follow = [turns[k] for k in q.advance(items, first)]
    return q.score(items, first, follow), first, follow


def answers(s, raw):
    turns = [c.orig.act(v) for v in n.FLOATS.iter_unpack(raw)]
    if len(turns) != len(panel.requests(s)):
        raise ValueError("Wrong turn count")
    if s in p.TEST:
        return play(s, turns)
    return [v[0] for v in turns]


def verify_row(s, i, scores):
    trace = cap.checked(s)[0]
    vec = struct.Struct(f"<{n.D}f")
    row = struct.Struct(f"<{n.D + 1}f")
    pos = cap.SITES.index(c.location(f.MODEL, c.DEEP))
    with trace.open("rb") as h:
        h.seek(i * cap.STORAGE + pos * vec.size)
        v = vec.unpack(h.read(vec.size))
    norm = math.sqrt(sum(a * a for a in v))
    for arm in f.ARMS:
        actual = n.FLOATS.unpack_from(scores[arm], n.FLOATS.size * i)
        for w, got in zip(
            row.iter_unpack(f.head(arm).read_bytes()[4:]), actual, strict=True
        ):
            expected = sum(x * y for x, y in zip(v, w[:-1], strict=True)) / norm + w[-1]
            if abs(got - expected) > 1e-8:
                raise ValueError("Independent replay mismatch")


@cache
def checked(s, file=None):
    dest = marker(s)
    h = n.STORE.load(file or dest, spec(s))
    data = dest.with_suffix(".bin")
    if h != checksum(data):
        raise ValueError("Changed arithmetic replay")
    size = len(panel.requests(s)) * n.FLOATS.size
    blob = data.read_bytes()
    if len(blob) != len(f.ARMS) * size:
        raise ValueError("Wrong replay size")
    raw = {a: blob[j * size : (j + 1) * size] for j, a in enumerate(f.ARMS)}
    if raw[f.BASE] != raw[f.RESTORE]:
        raise ValueError("Original replay did not restore")
    for i in (0, 127, 288, len(panel.requests(s)) - 1):
        verify_row(s, i, raw)
    return {a: answers(s, b) for a, b in raw.items()}


def tally(s, pred, role=None):
    truths = list(map(panel.outcomes, panel.data()[s]))
    if len(pred) != len(truths):
        raise ValueError("Missing action")
    out = [0] * 6
    for i in range(0, len(pred), 2):
        if role is not None and i // 6 % 4 != role:
            continue
        a, b = pred[i : i + 2]
        x, y = truths[i : i + 2]
        out[0] += int(a == x) + int(b == y)
        out[1 if x != y else 2] += int(a == x and b == y)
        out[3] += int(x == y and a != b)
        out[4] += int(x != y and a == y and b == x)
        out[5] += int(a not in ("YES", "NO")) + int(b not in ("YES", "NO"))
    return out


def run(s):
    dest = marker(s)
    if not dest.is_file():
        cfg = spec(s)
        x = f.load_states(s)
        rows = []
        for arm in f.ARMS:
            w = f.weights(arm)
            scores = x @ w[:, :-1].T + w[:, -1]
            rows.append(scores.astype("<f8").tobytes())
        ROOT.mkdir(exist_ok=True)
        data = dest.with_suffix(".bin")
        data.write_bytes(b"".join(rows))
        n.STORE.save(dest, cfg, checksum(data), lambda tmp: checked(s, tmp))
    values = checked(s)
    print(
        "Verified replay",
        s,
        {a: tally(s, v) for a, v in values.items()} if s in NUMERIC else len(values),
        flush=True,
    )


def job():
    prev = f.job()
    return replace(
        prev,
        key="operand-delta-replay",
        marker=marker(TEST[-1]),
        command=(*prev.command[:-1], "--operand-eval"),
        requires=(prev.marker, cap.marker(panel.OTHER)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) != 1:
            raise ValueError("Unexpected replay option")
        for s in TEST:
            if cap.marker(s).is_file():
                run(s)
