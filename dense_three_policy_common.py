"""Separate teacher-label quality, training coverage, and choice of readout block."""

import struct
import sys
from collections import defaultdict
from dataclasses import replace
from functools import cache
from pathlib import Path
from random import Random

import dense_three_policy_trial as orig
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
n, p, q, prior = orig.n, orig.p, orig.q, orig.fit
ROOT = orig.ROOT / "paired"
SEED = 78243
DIRECT, DEEP, FINAL, ORDERED, RESET = ARMS = (
    "same-direct",
    "same-long",
    "last-long",
    "permuted",
    "restore",
)


def fit_marker(c):
    if c not in n.MODELS:
        raise ValueError("Unknown action model")
    return ROOT / c / "weights.json"


def head(c, a):
    if a not in ARMS:
        raise ValueError("Unknown matched head")
    return fit_marker(c).with_name((DIRECT if a == RESET else a) + ".head")


def groups():
    cases = p.panel(p.TRAIN)
    mapping = {(r.system, r.user): (r.skill, 0) for r in cases}
    mapping.update({q.follow(r): (r.skill, 1) for r in cases if r.move})
    return [mapping[k] for k in p.all_requests(cases)]


def aligned(a, b, keys):
    if (
        len(a) != len(b)
        or len(keys) != len(a)
        or any(i not in range(-1, n.K) for i in (*a, *b))
    ):
        raise ValueError("Unmatched targets")
    x, y = [-1] * len(a), [-1] * len(a)
    g = defaultdict(list)
    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        if min(left, right) < 0:
            continue
        x[i], y[i] = left, right
        g[keys[i]].append(i)
    shuffled = y.copy()
    rng = Random(SEED)
    for ids in g.values():
        for i, j in zip(ids, rng.sample(ids, len(ids)), strict=True):
            shuffled[i] = y[j]
    return {DIRECT: x, DEEP: y, FINAL: y, ORDERED: shuffled}


@cache
def labels():
    return aligned(*(prior.teacher(m) for m in p.ref.MODES), groups())


def config(c):
    return {
        "script": checksum(SCRIPT),
        "fit": checksum(prior.SCRIPT),
        "trainer": read(prior.marker(c))["digest"],
        "trial": checksum(orig.SCRIPT),
        "targets": digest(labels()),
        "seed": SEED,
    }


def location(c, a):
    return n.SITES - 1 if a == FINAL else prior.checked(c)["swap"]["site"]


@cache
def checked(c, file=None):
    record = n.STORE.load(file or fit_marker(c), config(c))
    for a in ARMS[:-1]:
        f = head(c, a)
        raw = f.read_bytes()
        if (
            len(raw) != n.HEAD
            or checksum(f) != record[a]
            or struct.unpack_from("<i", raw)[0] != location(c, a)
        ):
            raise ValueError("Mismatch in matched action files")
    return record


def fit(c):
    import numpy as np

    dest = fit_marker(c)
    if dest.is_file():
        return checked(c)
    cfg = config(c)
    states = np.memmap(n.checked(c), dtype="<f4", mode="r", shape=(384, n.SITES, n.D))
    dest.parent.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for a, y in labels().items():
        k = location(c, a)
        x = states[:, k]
        buf = prior.pack(k, prior.solve(x, y))
        if buf != prior.pack(k, prior.solve(x, y)):
            raise ValueError("Unstable matched weights")
        head(c, a).write_bytes(buf)
        hashes[a] = checksum(head(c, a))
    n.STORE.save(dest, cfg, hashes, lambda f: checked(c, f))
    print(
        "Matched action training", c, sum(i >= 0 for i in labels()[DIRECT]), flush=True
    )


@cache
def study():
    from types import SimpleNamespace

    m = isolated(orig)
    m.SCRIPT, m.ROOT = SCRIPT, ROOT / "scores"
    m.fit = SimpleNamespace(
        ARMS=ARMS,
        SELECT=DIRECT,
        RESET=RESET,
        head=head,
        marker=fit_marker,
        checked=checked,
    )
    return m


def jobs(c):
    task = prior.job(c)
    yield replace(
        task,
        key=f"common-turns-{c}-fit",
        marker=fit_marker(c),
        command=(*task.command[:-2], "--paired-actions", c),
        requires=(orig.marker(c, prior.RESET),),
    )
    deps = [fit_marker(c)]
    if c != n.MODELS[0]:
        deps.append(study().marker(n.MODELS[0], DIRECT))
    start = n.z.trial.prior.job()
    for a in ARMS:
        path = study().marker(c, a)
        yield replace(
            start,
            key=f"common-turns-{c}-{a}",
            marker=path,
            command=(*start.command[:-2], SCRIPT.name, c, a),
            requires=tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 2:
            fit(sys.argv[1])
        else:
            study().run(*sys.argv[1:])
