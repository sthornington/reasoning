"""Minimize peak damage then mean damage at exactly matched parameter counts."""

import math
import struct
from pathlib import Path
from statistics import fmean

import dense_budget_gram as g
from binding_portable import checksum
from width_study import read

p, c = g.p, g.c
ROOT = g.tr.ROOT
DONE = ROOT / "plans.json"
PEAK, MEAN, EVEN = METHODS = ("peak", "mean", "even")
LOCAL = "local"
BUDGETS = (16, 23)
MINIMUM = 10
SIZE = 33
LAYERS = 26
ADAPTED = tuple(p.ADAPTED)
PARTS = ADAPTED, tuple(i for i in range(LAYERS) if i not in ADAPTED)
LABELS = (
    "entry",
    "middle",
    "answer",
    "tools",
    "entry pair",
    "middle pair",
    "answer pair",
    "tool pair",
    "earlier",
)


def cfg():
    return {
        "driver": checksum(Path(__file__)),
        "metrics": read(g.DONE)["digest"],
        "parent": read(p.DONE)["digest"],
        "groups": SIZE,
        "minimum": MINIMUM,
        "budgets": list(BUDGETS),
        "adapted": list(ADAPTED),
    }


def metrics(i, check):
    stride = SIZE * SIZE
    views = 8 + int(i < 25)
    length = stride * views
    with g.layer_path(i).open("rb") as src:
        src.seek(8 * length * int(check))
        flat = struct.unpack(f"<{length}d", src.read(8 * length))
    return [
        [flat[j : j + SIZE] for j in range(k, k + stride, SIZE)]
        for k in range(0, length, stride)
    ]


def losses(grams, gone):
    return [sum(mat[i][j] for i in gone for j in gone) for mat in grams]


def sweep(grams, minimum=MINIMUM):
    n = len(grams[0])
    if not 0 < minimum < n or any(
        len(mat) != n or any(len(r) != n for r in mat) for mat in grams
    ):
        raise ValueError("Incompatible quadratics")
    keep = set(range(n - 1))
    gone = [n - 1]
    results = {}
    current = losses(grams, gone)
    while True:
        results[len(keep)] = (max(current), fmean(current), sorted(keep))
        if len(keep) == minimum:
            return results

        def score(j, current=current):
            update = [
                z + mat[j][j] + 2 * sum(mat[j][k] for k in gone)
                for z, mat in zip(current, grams, strict=True)
            ]
            return max(update), fmean(update), j, update

        _, _, i, current = min(score(j) for j in keep)
        keep.remove(i)
        gone.append(i)


def solve(profiles, indices, budget, limit=None):
    """Pass one finds an attainable bottleneck. Pass two minimizes sum under it."""
    frontier = {0: (0.0, ())}
    for i in indices:
        following = {}
        for used, (cost, seq) in frontier.items():
            for n, (peak, avg, _) in profiles[i].items():
                if used + n > budget or (limit is not None and peak > limit):
                    continue
                candidate = (
                    max(cost, peak) if limit is None else cost + avg,
                    (*seq, n),
                )
                if used + n not in following or candidate < following[used + n]:
                    following[used + n] = candidate
        frontier = following
    if budget not in frontier:
        raise ValueError("Infeasible cost ceiling")
    return frontier[budget]


def assignment(profiles, parts, avg, method):
    if method not in METHODS or sorted(i for part in parts for i in part) != list(
        range(len(profiles))
    ):
        raise ValueError("Missing or repeated layer")
    if method == EVEN:
        return [avg] * len(profiles)
    limit = math.inf
    if method == PEAK:
        limit = max(solve(profiles, part, len(part) * avg)[0] for part in parts)
    out = [None] * len(profiles)
    for part in parts:
        _, widths = solve(profiles, part, len(part) * avg, limit)
        for i, w in zip(part, widths, strict=True):
            out[i] = w
    return out


def shape(keep, avg):
    if (
        len(keep) != LAYERS
        or avg not in BUDGETS
        or any(
            not MINIMUM <= len(group) < SIZE
            or group != sorted(set(group))
            or any(type(j) is not int or not 0 <= j < SIZE - 1 for j in group)
            for group in keep
        )
        or any(sum(len(keep[i]) for i in part) != avg * len(part) for part in PARTS)
    ):
        raise ValueError("Invalid width budget")
    drop = LAYERS * (SIZE - avg)
    rows = len(ADAPTED) * 4 * (SIZE - avg) * p.BLOCK
    return {
        "widths": [p.BLOCK * len(k) for k in keep],
        "parameters": p.BASE_PARAMS - drop * p.BLOCK * 3072 * 3 - rows,
        "payload": p.BASE_BYTES - drop * 110 * 3072 * 3 - 2 * rows,
    }


def summarize(keep, views):
    scores = []
    for layer, (groups, grams) in enumerate(zip(keep, views, strict=True)):
        removed = sorted(set(range(SIZE)) - set(groups))
        scores.append(losses(grams, removed))
    top = max(
        (v, i, j) for i, values in enumerate(scores) for j, v in enumerate(values)
    )
    return {
        "peak": top[0],
        "layer": top[1],
        "view": LABELS[top[2]],
        "mean": fmean(fmean(values) for values in scores),
        "pairs": fmean(fmean(values[4:8]) for values in scores),
    }


def select(training):
    profiles = list(map(sweep, training))
    selected = {}
    for avg in BUDGETS:
        for method in METHODS:
            allocation = assignment(profiles, PARTS, avg, method)
            selected[f"{method}-{avg}"] = [
                profile[n][2] for profile, n in zip(profiles, allocation, strict=True)
            ]
    selected["local-23"] = p.keep_ids()
    return selected


def checked(file=None):
    results = c.load(file or DONE, cfg())
    expected = {f"{key}-{budget}" for key in METHODS for budget in BUDGETS} | {
        "local-23"
    }
    if set(results) != expected:
        raise ValueError("Missing allocations")
    for key, record in results.items():
        avg = int(key.split("-")[-1])
        if shape(record["keep"], avg) != record["shape"]:
            raise ValueError("Wrong deployment")
        for label in ("training", "check"):
            fields = record[label]
            if (
                fields["view"] not in LABELS
                or not 0 <= fields["layer"] < LAYERS
                or any(
                    not math.isfinite(fields[k]) or fields[k] < -1e-8
                    for k in ("mean", "peak", "pairs")
                )
            ):
                raise ValueError("Bad profile")
    for avg in BUDGETS:
        train = [results[f"{m}-{avg}"]["training"] for m in METHODS]
        for n, key in enumerate(("peak", "mean")):
            if train[n][key] > min(r[key] for r in train) + 1e-8:
                raise ValueError("Worse than feasible solution")
    return results


def run():
    if DONE.is_file():
        return checked()
    g.checked()
    conf = cfg()
    training = [metrics(i, False) for i in range(LAYERS)]
    keep = select(training)
    checks = [metrics(i, True) for i in range(LAYERS)]
    results = {}
    for key, selection in keep.items():
        avg = int(key.split("-")[-1])
        results[key] = {
            "keep": selection,
            "shape": shape(selection, avg),
            "training": summarize(selection, training),
            "check": summarize(selection, checks),
        }
        print(key, results[key]["check"], flush=True)
    g.checked()
    c.save(DONE, conf, results, checked)


def job():
    from campaign import Work

    return Work(
        "budget-plan", DONE, ("python3", "-u", "dense_budget_plan.py"), (g.DONE,)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
