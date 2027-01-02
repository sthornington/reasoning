"""Verify held actions and exchange response directions in frozen pooled policies."""

import math
import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_action_exit_trial as trial
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
a, f, n, p, q = trial.a, trial.f, trial.n, trial.p, trial.q
ROOT = a.ROOT / "replay"
COMPLEMENT = "complement"
CONDITIONS = (f.SIGNAL, f.SHAM, COMPLEMENT)
KEYS = tuple((d, arm) for d in a.DEPTHS for arm in f.ARMS)


def marker(s):
    if s not in a.TEST:
        raise ValueError("Unknown test")
    return ROOT / (s + ".json")


def config(s):
    a.checked(s)
    for stage in f.STAGES:
        f.checked(stage)
    return {
        "script": checksum(SCRIPT),
        "trial": checksum(trial.SCRIPT),
        "panel": s,
        "states": read(a.marker(s))["digest"],
        "files": [read(f.marker(stage))["digest"] for stage in f.STAGES],
    }


def exchange(x, basis, rest=False):
    import numpy as np

    if len(x) % 2 or x.ndim != 2:
        raise ValueError("Expected a matrix of matched pairs")
    change = x[np.arange(len(x)) ^ 1] - x
    part = change @ basis.T @ basis
    return x + (change - part if rest else part)


def effects(s, X, w, bases):
    import numpy as np

    ids = {k: i for i, k in enumerate(a.requests(s))}
    rows = a.panel(s)
    which = [ids[q.follow(v) if v.move else (v.system, v.user)] for v in rows]
    targets = np.array([p.ACTIONS.index(v.target) for v in rows])
    cases = X[which]
    alt = np.arange(len(rows)) ^ 1
    if np.any(targets == targets[alt]):
        raise ValueError("Missing response contrast")

    def scores(x):
        return x @ w[:, :-1].T + w[:, -1]

    original = scores(cases)
    win = (original.argmax(1) == targets).reshape(-1, 2).all(1)
    out = []
    for arm in CONDITIONS:
        complement = arm == COMPLEMENT
        U = bases[f.SIGNAL if complement else arm]
        swapped = exchange(cases, U, complement)
        if not np.allclose(exchange(swapped, U, complement), cases, atol=1e-11, rtol=0):
            raise ValueError("Cannot undo swap")
        scores_after = scores(swapped)
        switched = (scores_after.argmax(1) == targets[alt]).reshape(-1, 2).all(1)

        def change(i, scores_after=scores_after):
            target = targets[i]
            other = targets[i ^ 1]
            return (scores_after[i, other] - scores_after[i, target]) - (
                original[i, other] - original[i, target]
            )

        for skill in q.SKILLS:
            ix = [i for i in range(0, len(rows), 2) if rows[i].skill == skill]
            if len(ix) != q.N or any(
                rows[i].pair != rows[i + 1].pair or rows[i + 1].skill != skill
                for i in ix
            ):
                raise ValueError("Shifted family")
            j = np.array(ix) // 2
            out.append(
                [
                    arm,
                    skill,
                    int(win[j].sum()),
                    int((win[j] & switched[j]).sum()),
                    sum(int(min(change(i), change(i + 1)) > 0) for i in ix),
                ]
            )
    return out


def compute(s):
    import numpy as np

    scores = []
    swaps = []
    for d in a.DEPTHS:
        X = a.states(s, d)
        for arm in f.ARMS:
            w = f.weights(d, arm)
            pred = X @ w[:, :-1].T + w[:, -1]
            if not np.all(np.isfinite(pred)):
                raise ValueError("Invalid scores")
            scores.append(pred.astype("<f8").tobytes())
        _, _, bases = f.training(d)
        swaps.extend([[d, *v] for v in effects(s, X, f.weights(d, f.POOL), bases)])
    return b"".join(scores), swaps


@cache
def checked(s, file=None):
    dest = marker(s)
    sha, swaps = n.STORE.load(file or dest, config(s))
    scores = dest.with_suffix(".bin")
    if (
        checksum(scores) != sha
        or scores.stat().st_size != len(KEYS) * 384 * n.FLOATS.size
    ):
        raise ValueError("Corrupt scores")
    if [r[:3] for r in swaps] != [
        [d, arm, k] for d in a.DEPTHS for arm in CONDITIONS for k in q.SKILLS
    ]:
        raise ValueError("Missing interventions")
    for _, _, _, both, flipped, moved in swaps:
        if not 0 <= flipped <= both <= q.N or not flipped <= moved <= q.N:
            raise ValueError("Invalid exchange counts")
    data = scores.read_bytes()
    out = {}
    size = n.FLOATS.size * 384
    vec = struct.Struct(f"<{n.D}f")
    weight = struct.Struct(f"<{n.D + 1}f")
    with a.checked(s)[0].open("rb") as trace:
        for j, (d, arm) in enumerate(KEYS):
            block = data[j * size : (j + 1) * size]
            weights = f.head(d, arm).read_bytes()[4:]
            for i in (0, 127, 287, 288, 383):
                trace.seek((len(a.SITES) * i + a.DEPTHS.index(d)) * vec.size)
                x = vec.unpack(trace.read(vec.size))
                length = math.sqrt(sum(v * v for v in x))
                actual = n.FLOATS.unpack_from(block, i * n.FLOATS.size)
                for coef, value in zip(
                    weight.iter_unpack(weights), actual, strict=True
                ):
                    if (
                        abs(
                            sum(l * r for l, r in zip(x, coef[:-1], strict=True))
                            / length
                            + coef[-1]
                            - value
                        )
                        > 1e-8
                    ):
                        raise ValueError("Independent scalar projection mismatch")
            out[d, arm] = trial.play(
                a.panel(s), [f.c.orig.act(v) for v in n.FLOATS.iter_unpack(block)]
            )
    return out, swaps


def run(s):
    dest = marker(s)
    if dest.exists():
        return checked(s)
    cfg = config(s)
    result = compute(s)
    if result != compute(s):
        raise ValueError("Unstable response or intervention")
    ROOT.mkdir(exist_ok=True, parents=True)
    scores = dest.with_suffix(".bin")
    scores.write_bytes(result[0])
    n.STORE.save(dest, cfg, [checksum(scores), result[1]], lambda tmp: checked(s, tmp))
    print("Verified paired responses", s, flush=True)


def jobs():
    yield from trial.jobs()
    base = a.previous.fit.job()
    for s in a.TEST:
        yield replace(
            base,
            key="portable-exit-replay-" + s,
            marker=marker(s),
            command=(*base.command[:-1], "--action-exit", SCRIPT.name, s),
            requires=(f.marker(f.POOL), a.marker(s)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
