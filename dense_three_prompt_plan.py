"""Compare ranking positions with layer quotas and with an equal-byte redistribution."""

import math
import random
from collections import Counter
from pathlib import Path

import dense_three_prompt_rank as stats
import dense_three_reallocate as old
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
READY = stats.scan.ROOT / "plans.json"
rank = stats.rank
BUDGETS = old.BUDGETS
LAST, RANDOM, HISTORY, SPREAD, CONTROL = RULES = (
    "spared",
    "shuffled",
    "history",
    "spread",
    "control",
)
EDITS = {k + str(n): (k, n) for n in BUDGETS for k in RULES}


def config():
    return {
        "script": checksum(SCRIPT),
        "source": checksum(old.SCRIPT),
        "statistics": read(stats.READY)["digest"],
        "previous": read(old.fit.READY)["digest"],
        "order": list(EDITS),
    }


def randomize(ids, sizes):
    rng = random.Random(rank.SEED)
    shuffled = [rng.sample(range(n), n) for n in sizes]
    return [[i, shuffled[i][k]] for i, k in ids]


def choose(grams, reference, fixed, copies=(0, 1)):
    """Minimize mean marginal error at fixed layer counts, or cap worst layer damage."""
    import numpy as np

    if (
        not copies
        or len(set(copies)) != len(copies)
        or any(r not in (0, 1) for r in copies)
    ):
        raise ValueError("Invalid sketch partition")
    rows = [i for r in copies for i in (3 + 2 * r, 4 + 2 * r)]
    group = (lambda i: i) if fixed else (lambda i: i in old.ADAPTED)
    quota = Counter(group(i) for i, _ in reference)
    costs = []
    for g in grams:
        n = g.shape[-1]
        if g.shape != (7, n, n) or not np.isfinite(g).all():
            raise ValueError("Bad response matrix")
        # Half the weight on the original criteria and half on earlier tokens.
        avg = (g[:3].mean(0) + g[rows].mean(0)) / 2
        costs.append(np.concatenate([avg[None], g[:3], g[rows]]))
    remaining = [np.diagonal(g, axis1=1, axis2=2).copy() for g in costs]
    energy = [np.zeros(len(g)) for g in costs]
    used = Counter()
    chosen = []
    for _ in reference:
        options = []
        for i, g in enumerate(remaining):
            if not i or not quota[group(i)] or used[i] >= g.shape[1] // 2:
                continue
            next_cost = g + energy[i][:, None]
            peak = next_cost[1:].max(0)
            price = g[0]
            if fixed:
                k = int(price.argmin())
                key = (float(price[k]), float(peak[k]))
            else:
                k = int(peak.argmin())
                key = (float(peak[k]), float(price[k]))
            options.append((key, i, k))
        if not options:
            raise ValueError("Cannot match layer budget")
        _, i, k = min(options)
        chosen.append([i, k])
        energy[i] += remaining[i][:, k]
        remaining[i] += 2 * costs[i][:, k, :]
        remaining[i][:, k] = math.inf
        quota[group(i)] -= 1
        used[i] += 1
    return chosen


def errors(grams, ids):
    import numpy as np

    energy = np.zeros(stats.ROWS)
    worst = 0.0
    for i, g in enumerate(grams):
        selected = [k for j, k in ids if j == i]
        e = g[:, selected, :][:, :, selected].sum((1, 2))
        energy += e
        worst = max(worst, float(e.max()))
    if not np.isfinite(energy).all() or energy.min() < -1e-6:
        raise ValueError("Invalid response error")
    avg = np.maximum(energy, 0) / len(grams)
    return [math.sqrt(v) for v in (*avg[:3], avg[3::2].mean(), avg[4::2].mean(), worst)]


def calculate(train, spared, shuffled):
    last = {LAST: spared, RANDOM: shuffled}
    if randomize(spared, rank.SIZES) != shuffled:
        raise ValueError("Different random control")
    repeat = {}
    for rule in (HISTORY, SPREAD):
        fixed = rule == HISTORY
        last[rule] = choose(train, spared, fixed)
        a, b = [choose(train, spared, fixed, (i,)) for i in range(2)]
        repeat[rule] = len(set(map(tuple, a)) & set(map(tuple, b)))
    last[CONTROL] = randomize(last[SPREAD], rank.SIZES)
    return last, repeat


def validate(doc, original):
    if set(doc) != set(EDITS):
        raise ValueError("Missing prompt plan")
    for a, (k, n) in EDITS.items():
        ids, fit, held, repeat = doc[a]
        ref = original[LAST + str(n)]
        old.fit.pack.layout(ids)
        if (
            len(ids) != n
            or any(i == 0 for i, _ in ids)
            or (k in (LAST, RANDOM) and ids != original[a])
            or (
                k == HISTORY
                and Counter(i for i, _ in ids) != Counter(i for i, _ in ref)
            )
            or (k == CONTROL and ids != randomize(doc[SPREAD + str(n)][0], rank.SIZES))
            or sum(i in old.ADAPTED for i, _ in ids)
            != sum(i in old.ADAPTED for i, _ in ref)
            or len(fit) != 6
            or len(held) != 6
            or not all(0 <= v < math.inf for v in fit + held)
            or (not 0 <= repeat <= n if k in (HISTORY, SPREAD) else repeat is not None)
        ):
            raise ValueError("Invalid prompt plan")
    return doc


def previous():
    return old.plans(old.fit.checked()["selected"])


def checked(file=READY):
    return validate(rank.fit.local.STORE.load(file, config()), previous())


def run():
    if READY.is_file():
        return checked()
    import numpy as np

    cfg = config()
    raw = stats.checked()
    train, check = [[np.asarray(g) for g in raw[k]] for k in ("train", "hold")]
    orig = previous()
    result = {}
    for n in BUDGETS:
        plans, repeat = calculate(train, orig[LAST + str(n)], orig[RANDOM + str(n)])
        for key, ids in plans.items():
            fit = errors(train, ids)
            held = errors(check, ids)
            result[key + str(n)] = [ids, fit, held, repeat.get(key)]
            print("Evaluated", n, key, held, repeat.get(key), flush=True)
    if cfg != config():
        raise ValueError("Changed plan")
    rank.fit.local.STORE.save(READY, cfg, result, checked)


def job():
    from campaign import Work

    return Work(
        "prompt-select",
        READY,
        ("flock", ".local/prompt-plan.lock", "./run-block-cut", "--prompt-select"),
        (stats.READY, old.fit.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
