"""Choose a readout site from paired interventions and fit a nine-action teacher projection."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_policy_native as n
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
p, q = n.p, n.p.q
ROOT = n.ROOT / "weights"
SELECT, FINAL, SHUFFLE, LONG, RESET = ARMS = (
    "selected",
    "last",
    "shuffled",
    "long",
    "restore",
)
WEIGHTS = ARMS[:-1]
RIDGE = 0.001
SEED = 10828


def marker(c):
    if c not in n.MODELS:
        raise ValueError("Unknown projection")
    return ROOT / c / "fit.json"


def head(c, a):
    if a not in ARMS:
        raise ValueError("Invalid policy")
    return marker(c).with_name((SELECT if a == RESET else a) + ".head")


def teacher(mode):
    _, a, b, _ = p.ref.checked(mode)
    rows = p.panel(p.TRAIN)
    replies = dict(zip(q.first(rows) + q.advance(rows, a), a + b, strict=True))
    labels = []
    for key in p.all_requests(rows):
        text, _, stop = replies.get(key, ("", 0, False))
        labels.append(
            p.ACTIONS.index(text.strip()) if stop and text.strip() in p.ACTIONS else -1
        )
    return labels


def choose(traces, labels):
    rows = p.panel(p.TRAIN)
    # Only the teacher decides the preferred token. No correctness screen.
    by_prompt = dict(zip(p.all_requests(rows), labels, strict=True))
    targets = [by_prompt[q.follow(r) if r.move else (r.system, r.user)] for r in rows]
    up = [0] * n.SITES
    down = [0] * n.SITES
    count = 0
    for (x, y), a, b in zip(traces, targets[::2], targets[1::2], strict=True):
        if a == b or min(a, b) < 0 or max(a, b) >= 7:
            continue
        count += 1

        def margin(z, i=a, j=b):
            return z[2 + j] - z[2 + i]

        for k, (f, g) in enumerate(zip(x[1:], y[1:], strict=True)):
            l = margin(f) - margin(x[0])
            r = margin(y[0]) - margin(g)
            up[k] += int(l > 0 and r > 0)
            down[k] += int(l < 0 and r < 0)
    if count == 0:
        raise ValueError("No usable teacher changes")
    # Exclude the final swap, which directly copies all measured logits.
    site = max(range(n.SITES - 1), key=lambda i: up[i] - down[i])
    return {"site": site, "changes": count, "toward": up, "away": down}


def solve(features, labels, shuffle=False):
    import numpy as np

    keep = np.asarray(labels) >= 0
    x = np.asarray(features[keep], dtype=np.float64)
    y = np.asarray(labels)[keep]
    if len(x) < 2 or not np.isfinite(x).all() or np.any(np.linalg.norm(x, axis=1) == 0):
        raise ValueError("Unusable teacher states")
    if shuffle:
        y = np.random.default_rng(SEED).permutation(y)
    t = np.eye(n.K)[y]
    x /= np.linalg.norm(x, axis=1)[:, None]
    mean, intercept = x.mean(axis=0), t.mean(axis=0)
    x -= mean
    w = x.T @ np.linalg.solve(x @ x.T + RIDGE * np.eye(len(x)), t - intercept)
    return np.column_stack((w.T, intercept - mean @ w)).astype("<f4")


def pack(layer, w):
    raw = struct.pack("<i", layer) + w.tobytes()
    if len(raw) != n.HEAD:
        raise ValueError("Invalid action weights")
    return raw


def config(c):
    return {
        "script": checksum(SCRIPT),
        "features": read(n.marker(c))["digest"],
        "swap": read(n.prior.marker(c, n.prior.RESET))["digest"],
        "teachers": [read(p.ref.marker(m))["digest"] for m in p.ref.MODES],
        "ridge": RIDGE,
        "seed": SEED,
        "panel": p.validate(),
        "actions": list(p.ACTIONS),
    }


@cache
def checked(c, file=None):
    d = n.STORE.load(file or marker(c), config(c))
    n.checked(c)
    y = teacher(p.ref.DIRECT)
    site = choose(n.prior.checked(c, n.prior.ON)[0], y)
    if d["swap"] != site or d["counts"] != [
        sum(i >= 0 for i in teacher(m)) for m in p.ref.MODES
    ]:
        raise ValueError("Changed teacher or selection")
    for a in WEIGHTS:
        f = head(c, a)
        raw = f.read_bytes()
        s = struct.unpack_from("<i", raw)[0]
        if (
            len(raw) != n.HEAD
            or checksum(f) != d["heads"][a]
            or s != (n.SITES - 1 if a == FINAL else site["site"])
            or not all(math.isfinite(x) for (x,) in struct.iter_unpack("<f", raw[4:]))
        ):
            raise ValueError("Unverified policy")
    return d


def run(c):
    import numpy as np

    file = marker(c)
    if file.is_file():
        return checked(c)
    cfg = config(c)
    file.parent.mkdir(parents=True, exist_ok=True)
    states = np.memmap(n.checked(c), dtype="<f4", mode="r", shape=(384, n.SITES, n.D))
    direct, slow = [teacher(m) for m in p.ref.MODES]
    selected = choose(n.prior.checked(c, n.prior.ON)[0], direct)
    hashes = {}
    for a in WEIGHTS:
        site = n.SITES - 1 if a == FINAL else selected["site"]
        labels = slow if a == LONG else direct
        features = states[:, site]
        raw = pack(site, solve(features, labels, a == SHUFFLE))
        if raw != pack(site, solve(features, labels, a == SHUFFLE)):
            raise ValueError("Unstable fit")
        head(c, a).write_bytes(raw)
        hashes[a] = checksum(head(c, a))
    doc = {
        "swap": selected,
        "counts": [sum(i >= 0 for i in labels) for labels in (direct, slow)],
        "heads": hashes,
    }
    n.STORE.save(file, cfg, doc, lambda f: checked(c, f))
    print(
        "Verified fitted action weights", c, selected["site"], doc["counts"], flush=True
    )


def job(c):
    from campaign import Work

    return Work(
        f"actions-learn-{c}",
        marker(c),
        ("flock", ".local/coupled-rows.lock", "./run-block-cut", "--learn-actions", c),
        (n.marker(c), p.ref.marker(p.ref.LONG)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
