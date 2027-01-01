"""Remove another 27 or 53 groups from the compact selector, pricing each after refit."""

import math
from pathlib import Path

import dense_three_prompt_trial as source
import dense_three_select_fit as selector
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
plan, fit = source.plan, source.fit
pack = fit.pack
ORIGIN = "spared53"
ROOT = fit.ROOT / "absorb"
READY = ROOT / "plans.json"
BUDGETS = (80, 106)
RIDGE = 0.1
BOUND = 0.35
PLAIN, UNIFORM, MOVED, LEARNED = METHODS = ("plain", "mean", "rotate", "fitted")
EDITS = {k + str(n): (k, n) for n in BUDGETS for k in METHODS}


def config():
    return {
        "program": checksum(SCRIPT),
        "measurements": read(plan.stats.READY)["digest"],
        "plan": read(plan.READY)["digest"],
        "origin": read(fit.READY)["digest"],
        "reader": read(selector.marker(ORIGIN))["digest"],
        "head": checksum(selector.head(ORIGIN, selector.ONLY)),
        "ridge": RIDGE,
        "bound": BOUND,
        "budgets": list(BUDGETS),
    }


def restrict(g, ids):
    """Measure incremental loss versus the surviving sum on the archived inputs."""
    import numpy as np

    g = np.asarray(g, dtype=float)
    x = g[:, ids, :][:, :, ids]
    den = x.sum(axis=(1, 2))
    if (
        len(x) != 7
        or not np.isfinite(x).all()
        or np.any(den <= 0)
        or not np.allclose(x, x.transpose(0, 2, 1), atol=1e-8)
    ):
        raise ValueError("Missing or invalid response matrix")
    return x / den[:, None, None]


def refit(g, drop):
    """Minimize response error with a ridge and hard limits on each surviving gain."""
    import numpy as np

    k = np.flatnonzero(~drop)
    d = drop.astype(float)
    if len(k) == 0:
        raise ValueError("Empty branch")
    ridge = RIDGE * g.trace() / len(g)
    h = g[np.ix_(k, k)] + ridge * np.eye(len(k))
    b = (g @ d)[k]
    delta = np.linalg.solve(h, b)
    if abs(delta).max() > BOUND:
        delta = np.clip(delta, -BOUND, BOUND)
        for _ in range(200):
            prev = delta.copy()
            for j in range(len(k)):
                v = delta[j] + (b[j] - h[j] @ delta) / h[j, j]
                delta[j] = max(-BOUND, min(BOUND, v))
            if abs(delta - prev).max() < 1e-10:
                break
        else:
            raise ValueError("Unconverged bounded regression")
    d[k] = -delta
    cost = d @ g @ d + ridge * (delta @ delta)
    if not 0 <= cost < math.inf:
        raise ValueError("Invalid fit")
    return float(cost), 1 - d


def select(train, kept, sizes, extra):
    """Update only the layer whose retained set changed. Never remove block zero."""
    import numpy as np

    drop = [np.zeros(len(k), dtype=bool) for k in kept]
    current = [0.0] * len(kept)
    gains = [np.ones(len(k)) for k in kept]
    options = {}
    removed = []

    def update(i):
        options.pop(i, None)
        free = np.flatnonzero(~drop[i])
        if i == 0 or 2 * (len(free) - 1) < sizes[i]:
            return
        x = train[i]
        g = 0.5 * (x[:3].mean(0) + x[3:].mean(0))
        trials = []
        for j in free:
            mask = drop[i].copy()
            mask[j] = True
            cost, w = refit(g, mask)
            trials.append((cost - current[i], i, int(j), cost, w))
        options[i] = min(trials, key=lambda r: r[:3])

    for i in range(len(kept)):
        update(i)
    for _ in range(extra):
        if not options:
            raise ValueError("Too many requested removals")
        _, i, j, current[i], gains[i] = min(options.values(), key=lambda r: r[:3])
        removed.append([i, kept[i][j]])
        drop[i][j] = True
        update(i)
    return removed, [g.tolist() for g in gains]


def variants(gains):
    out = {m: [] for m in METHODS}
    for v in gains:
        active = [x for x in v if x != 0]
        if not active:
            raise ValueError("No channels left")
        shift = len(active) // 2
        moved = iter(active[shift:] + active[:shift])
        mean = sum(active) / len(active)
        out[PLAIN].append([float(x != 0) for x in v])
        out[UNIFORM].append([mean if x else 0.0 for x in v])
        out[MOVED].append([next(moved) if x else 0.0 for x in v])
        out[LEARNED].append(v)
    return out


def errors(grams, values):
    import numpy as np

    loss = []
    for x, v in zip(grams, values, strict=True):
        d = 1.0 - np.asarray(v)
        loss.append(d @ x @ d)
    avg = np.mean(loss, 0)
    return [
        math.sqrt(t)
        for t in (*avg[:3], avg[3::2].mean(), avg[4::2].mean(), np.max(loss))
    ]


def start():
    return fit.checked()["selected"][ORIGIN]


def validate(doc, original):
    if set(doc) != set(EDITS):
        raise ValueError("Missing comparison")
    kept = pack.layout(original)
    previous = original
    for n in BUDGETS:
        mask, gains, *_ = doc[LEARNED + str(n)]
        if (
            mask[: len(previous)] != previous
            or len(mask) != n
            or any(i == 0 for i, _ in mask)
        ):
            raise ValueError("Changed prefix or protected layer")
        final = pack.layout(mask)
        for i, (ids, values) in enumerate(zip(kept, gains, strict=True)):
            if (
                tuple(j for j, v in zip(ids, values, strict=True) if v) != final[i]
                or any(v and not 1 - BOUND <= v <= 1 + BOUND for v in values)
                or (ids == final[i] and any(v != 1 for v in values))
            ):
                raise ValueError("Mismatched survivor groups or gains")
        for m, v in variants(gains).items():
            ids, actual, train, hold = doc[m + str(n)]
            if (
                ids != mask
                or actual != v
                or len(train) != 6
                or len(hold) != 6
                or any(not 0 <= t < math.inf for t in train + hold)
            ):
                raise ValueError("Changed matched control")
        previous = mask
    return doc


def checked(file=READY):
    return validate(fit.local.STORE.load(file, config()), start())


def run():
    if READY.exists():
        return checked()
    cfg = config()
    selector.checked(ORIGIN)
    orig = start()
    kept = pack.layout(orig)
    stats = plan.stats.checked()

    def split(name):
        return [restrict(x, v) for x, v in zip(stats[name], kept, strict=True)]

    train = split("train")
    choices = {n: select(train, kept, plan.rank.SIZES, n - len(orig)) for n in BUDGETS}
    hold = split("hold")
    doc = {}
    for n, (extra, w) in choices.items():
        for m, v in variants(w).items():
            doc[m + str(n)] = [orig + extra, v, errors(train, v), errors(hold, v)]
            print(
                m,
                n,
                "reserved errors",
                [round(t, 5) for t in doc[m + str(n)][3]],
                flush=True,
            )
    if cfg != config():
        raise ValueError("Inputs changed")
    ROOT.mkdir(parents=True, exist_ok=True)
    fit.local.STORE.save(READY, cfg, validate(doc, orig), checked)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
