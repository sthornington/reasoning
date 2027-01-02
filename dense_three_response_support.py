"""Fold action availability learned from prior teacher behavior into existing score rows."""

import math
import struct
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_response_gate as g
from binding_portable import checksum
from skills_probe import digest
from width_study import read

r, z, n, a = g.r, g.z, g.n, g.a
m, f, p = r.m, r.f, a.p
SCRIPT = Path(__file__)
ROOT = a.ROOT / "available"
DONE = ROOT / "fits.json"
D = 9
SEED = 659009
BASES = (m.BASE, z.BOOST, z.surgery.FIT)
PLAIN, LEARNED, CONTROL, MASK = "original", "learned", "shuffled", "interface"
EDITS = (LEARNED, CONTROL)
METHODS = (PLAIN, *EDITS, MASK)


def group(request):
    system, user = request
    sent = "\nAction " in user
    if sent != ("\nResult " in user):
        raise ValueError("Incomplete turn record")
    return system, sent


def groups(rows):
    allowed = {}
    for request, label in rows:
        if not 0 <= label < n.K:
            raise ValueError("Invalid training label")
        allowed.setdefault(group(request), set()).add(label)
    return {k: tuple(sorted(v)) for k, v in allowed.items()}


@cache
def supervision():
    rows = []
    for s in (a.TRAIN, *a.DEV):
        rows.extend(
            (request, label)
            for request, label in zip(a.requests(s), f.labels(s)[0], strict=True)
            if label >= 0
        )
    allowed = groups(rows)
    if (
        len(rows) != 993
        or len(allowed) != 6
        or set().union(*map(set, allowed.values())) != set(range(n.K))
    ):
        raise ValueError("Training coverage changed")
    return rows, allowed


def permitted(request):
    _, allowed = supervision()
    key = group(request)
    if key not in allowed:
        raise ValueError("Unfamiliar instruction or turn")
    return allowed[key]


def restrict(scores, allowed):
    if len(scores) != n.K or not all(map(math.isfinite, scores)) or not allowed:
        raise ValueError("Invalid scores or empty choice set")
    best = max(scores[i] for i in allowed)
    picks = [i for i in allowed if scores[i] == best]
    if len(picks) != 1:
        raise ValueError("Ambiguous permitted choice")
    return p.ACTIONS[picks[0]], 1, True


def head(base, method):
    if base not in BASES or method not in METHODS:
        raise ValueError("Unknown support condition")
    if method in (PLAIN, MASK):
        return z.head(D, base)
    return ROOT / f"{base}-{method}.head"


def config():
    z.checked()
    rows, allowed = supervision()
    return {
        "script": checksum(SCRIPT),
        "models": read(z.DONE)["digest"],
        "labels": digest([(y, allowed[group(request)]) for request, y in rows]),
        "seed": SEED,
        "depth": D,
    }


def correction(x, targets):
    import numpy as np

    if not np.isin(targets, [0, 1]).all() or np.any(targets.sum(1) < 1):
        raise ValueError("Invalid availability indicators")
    order = np.random.default_rng(SEED).permutation(len(x))
    for k, y in [(LEARNED, targets), (CONTROL, targets[order])]:
        w = f.fit(x, y).astype(float)
        for i in range(n.K):
            for j in range(i):
                if np.array_equal(y[:, i], y[:, j]) and not np.array_equal(w[i], w[j]):
                    raise ValueError("Same support received different correction")
        yield k, w


def load(base, method):
    import numpy as np

    return (
        np.frombuffer(head(base, method).read_bytes(), dtype="<f4", offset=4)
        .reshape(n.K, n.D + 1)
        .astype(float)
    )


def compute():
    import numpy as np

    x, y, _ = f.training(D)
    rows, allowed = supervision()
    if not np.array_equal(np.eye(n.K)[[label for _, label in rows]], y):
        raise ValueError("Wrong training order")
    support = np.array(
        [[float(i in allowed[group(req)]) for i in range(n.K)] for req, _ in rows]
    )
    files = {}
    for method, delta in correction(x, support):
        for base in BASES:
            w = load(base, PLAIN)
            blob = f.c.prior.pack(D - 1, (w + delta).astype("<f4"))
            result = (
                np.frombuffer(blob, dtype="<f4", offset=4)
                .reshape(n.K, n.D + 1)
                .astype(float)
            )
            error = np.max(
                np.abs(m.predict(x, result) - m.predict(x, w) - m.predict(x, delta))
            )
            if not math.isfinite(error) or error > 2.0e-6:
                raise ValueError("Weight addition differs from score addition")
            files[head(base, method).name] = blob, float(error)
    return files


@cache
def checked(file=DONE):
    payload = n.STORE.load(file, config())
    known = set()
    for base in BASES:
        known.add(checksum(head(base, PLAIN)))
    for base in BASES:
        for method in EDITS:
            path = head(base, method)
            sha, error = payload[path.name]
            if (
                sha in known
                or path.stat().st_size != n.HEAD
                or sha != checksum(path)
                or struct.unpack_from("<i", path.read_bytes())[0] != D - 1
                or not 0 <= error <= 2.0e-6
            ):
                raise ValueError("Different availability edit")
            known.add(sha)
    return payload


def run():
    if DONE.is_file():
        return checked()
    cfg = config()
    files = compute()
    if files != compute():
        raise ValueError("Different weights on second fit")
    ROOT.mkdir(exist_ok=True, parents=True)
    data = {}
    for name, (blob, error) in files.items():
        path = ROOT / name
        path.write_bytes(blob)
        data[name] = [checksum(path), error]
    n.STORE.save(DONE, cfg, data, checked)
    print(
        "Verified six availability edits", max(x[1] for x in data.values()), flush=True
    )


def job():
    return replace(
        z.job(),
        key="portable-exit-available-fit",
        marker=DONE,
        command=(*z.job().command[:-1], SCRIPT.name),
        requires=(z.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
