"""Reopen frozen projection files and act on new interactive episodes, one move at a time."""

import math
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_policy_fit as fit
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
n, p, q = fit.n, fit.p, fit.q
ROOT = fit.ROOT / "test"


def marker(c, a):
    if c not in n.MODELS or a not in fit.ARMS:
        raise ValueError("Wrong model")
    return ROOT / c / (a + ".json")


def path(c, a, s, turn):
    return marker(c, a).with_name(f"{a}-{s}-{turn}.bin")


def config(c, a):
    fit.checked(c)
    return {
        "driver": checksum(SCRIPT),
        "native": n.native.built(),
        "weights": checksum(fit.head(c, a)),
        "manifest": read(fit.marker(c))["digest"],
        "test": p.validate(),
        "model": n.z.export.engine().deployment(c)[1],
        "condition": a,
        "source": checksum(n.SCRIPT),
    }


def act(scores):
    if len(scores) != n.K or not all(map(math.isfinite, scores)):
        raise ValueError("Invalid scores")
    m = max(scores)
    if scores.count(m) != 1:
        raise ValueError("Ambiguous action")
    return p.ACTIONS[scores.index(m)], 1, True


def episode(c, a, s, files=None):
    cases = p.panel(s)
    turns = []
    hashes = []
    ids = []
    seconds = rss = 0.0
    for t in (0, 1):
        requests = q.first(cases) if t == 0 else q.advance(cases, turns[0])
        if not requests:
            turns.append([])
            continue
        dest = path(c, a, s, t)
        if files is not None:
            n.collect(dest, files, requests, fit.head(c, a))
        tokens, time, peak = n.check_rows(dest, n.FLOATS.size, len(requests))
        hashes.append(
            [digest(requests), *n.hashes(dest), digest(dest.read_bytes()[:-16].hex())]
        )
        raw = dest.read_bytes()[: n.FLOATS.size * len(requests)]
        replies = [act(x) for x in n.FLOATS.iter_unpack(raw)]
        turns.append(replies)
        ids.extend(tokens)
        seconds += time
        rss = max(peak, rss)
    return hashes, (q.score(cases, *turns), *turns, ids, seconds, rss)


@cache
def checked(c, a, file=None):
    doc = n.STORE.load(file or marker(c, a), config(c, a))
    results = {}
    for split in p.TEST:
        hashes, res = episode(c, a, split)
        if doc[split] != hashes:
            raise ValueError("Changed interaction")
        if (c, a) != (n.MODELS[0], fit.SELECT):
            base = checked(n.MODELS[0], fit.SELECT)[split]
            if base[3][:288] != res[3][:288]:
                raise ValueError("Changed opening")
        if a == fit.RESET and any(
            x[-1] != y[-1]
            for x, y in zip(
                hashes,
                n.STORE.load(marker(c, fit.SELECT), config(c, fit.SELECT))[split],
                strict=True,
            )
        ):
            raise ValueError("Action scores did not restore")
        if a == fit.RESET and checked(c, fit.SELECT)[split][:4] != res[:4]:
            raise ValueError("Episode rollback failed")
        results[split] = res
    return results


def run(c, a):
    dest = marker(c, a)
    if dest.is_file():
        return checked(c, a)
    cfg = config(c, a)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with n.z.export.engine().active(c) as files:
        doc = {s: episode(c, a, s, files)[0] for s in p.TEST}
    n.STORE.save(dest, cfg, doc, lambda f: checked(c, a, f))
    print("Verified new action decisions", c, a, flush=True)


def jobs():
    kernel, *states = n.jobs()
    yield kernel
    start = n.z.trial.prior.job()
    for c, job in zip(n.MODELS, states, strict=True):
        yield job
        yield fit.job(c)
        deps = [fit.marker(c)]
        if c != n.MODELS[0]:
            deps.append(marker(n.MODELS[0], fit.SELECT))
        for a in fit.ARMS:
            dest = marker(c, a)
            yield replace(
                start,
                key=f"actions-test-{c}-{a}",
                marker=dest,
                command=(*start.command[:-2], SCRIPT.name, c, a),
                requires=tuple(deps),
            )
            deps.append(dest)
    yield p.job()


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
