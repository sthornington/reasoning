"""Predict an edited action using a stored deployment on the exact same requested inputs."""

import random
from functools import cache

import dense_three_device_fit as fit
import dense_three_response_support_report as studies

t, a, n, b = fit.t, fit.a, fit.n, studies.b
h, v = studies.h, studies.v
first, second, third = h.ALL
act = fit.f.c.orig.act


def deployed(group, d):
    if group == first:
        return t, t.settings(t.GPU).index((d, fit.f.POOL))
    if d != fit.patch.D or group not in (second, third):
        raise ValueError("No matching GPU trial")
    return (v.base.stage() if group == second else v.stage()), 0


def ready(group, d):
    trial, _ = deployed(group, d)
    return trial.marker(t.GPU, len(trial.settings(t.GPU)))


def packed_rows(path, count):
    raw = path.with_suffix(".bin").read_bytes()
    return tuple(n.FLOATS.iter_unpack(raw[: count * n.FLOATS.size]))


@cache
def paired(group, d):
    trial, i = deployed(group, d)
    target = trial.settings(t.GPU)[i]
    if trial.f.head(*target).read_bytes() != fit.head(d, fit.BASE).read_bytes():
        raise ValueError("Unexpected deployed weights")
    info, series, _, _ = trial.checked(t.GPU, i)
    if info != t.validate(t.CPU)[d, fit.f.BASE][0]:
        raise ValueError("Unexpected physical cut")
    if (
        trial.checked(t.GPU, len(trial.settings(t.GPU)))[:2]
        != trial.checked(t.GPU, 0)[:2]
    ):
        raise ValueError("Missing deployment rollback")
    src = h.source(group)
    keys = [k for s in a.TEST for k in src.requests(s)]
    if keys != trial.inputs(t.GPU) or len(set(keys)) != 1152:
        raise ValueError("Deployment requests differ")
    host = []
    for s in a.TEST:
        if group == third:
            h.checked(group, s)
            key, order, path = studies.BASE, h.KEYS, h.marker(group, s)
        else:
            h.r.checked(group, s)
            key, order, path = (d, fit.f.POOL), h.r.KEYS, h.r.marker(group, s)
        raw = path.with_suffix(".bin").read_bytes()
        host.extend(n.FLOATS.iter_unpack(h.r.block(raw, key, order)))
    gpu = packed_rows(trial.marker(t.GPU, i), len(keys))
    if len(host) != len(keys) or play(group, gpu) != series:
        raise ValueError("Reopened baseline changed")
    return tuple(host), gpu


def play(group, scores):
    if len(scores) != 1152:
        raise ValueError("Incomplete action list")
    src = h.source(group)
    return {
        s: t.play(src.panel(s), [act(y) for y in scores[384 * i : 384 * (i + 1)]])
        for i, s in enumerate(a.TEST)
    }


def outcomes(group, scores):
    return b.outcomes(play(group, scores), a.TEST, a.q.N)


@cache
def predict(group, d, arm):
    _, gpu = paired(group, d)
    e = fit.entry(d, arm)
    return tuple(fit.transform(z, e) for z in gpu)


@cache
def families(group):
    buckets = []
    src = h.source(group)
    for s in a.TEST:
        key = {}
        for case in src.panel(s):
            for turn in [(case.system, case.user)] + (
                [a.q.follow(case)] if case.move else []
            ):
                if key.setdefault(turn, case.pair) != case.pair:
                    raise ValueError("Shared request belongs to different families")
        buckets.extend(key[k] for k in src.requests(s))
    if any(buckets.count(i) != 48 for i in range(a.q.N)):
        raise ValueError("Nonuniform trial")
    return tuple(buckets)


def difference(before, after, ids):
    changes = [0] * a.q.N
    for i in after - before:
        changes[ids[i]] += 1
    for i in before - after:
        changes[ids[i]] -= 1
    rng = random.Random(791003)
    draws = sorted(sum(rng.choices(changes, k=a.q.N)) for _ in range(1000))
    return (
        len(before & after),
        len(after - before),
        len(before - after),
        sum(changes),
        draws[24],
        draws[974],
    )


def compare(group, d):
    cpu, gpu = paired(group, d)
    results = {}
    for arm in fit.ARMS:
        scores = predict(group, d, arm)
        bounds = fit.entry(d, arm)[2]
        uncertain = sum(not fit.certified(y, bounds) for y in scores)
        same = {
            i
            for i, (l, r) in enumerate(zip(cpu, scores, strict=True))
            if act(l) == act(r)
        }
        changed = sum(act(l) != act(r) for l, r in zip(gpu, scores, strict=True))
        right, both = outcomes(group, scores)
        results[arm] = (same, changed, uncertain, right, both)
    return results
