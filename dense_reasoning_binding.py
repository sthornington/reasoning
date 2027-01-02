"""Separate exit identity from clause position on complete room holdouts."""

import math
from functools import cache
from pathlib import Path

import dense_reasoning_protection as k
from binding_portable import checksum
from width_study import read

t, c, m, b = k.t, k.f.c, k.m, k.b
SCRIPT = Path(__file__)
ROOT = t.ROOT / "binding"
DONE = ROOT / "folds.json"
ROOM, PAIR, WORDS = SPLITS = ("room", "pair", "words")
RIDGE = 0.001
SEED = 102071
ALL = "all"
COLUMNS = (ALL, "consistent", "random")
BINARY = ("native", "exit", "position", "sham")


@cache
def inventory():
    """Identify unordered signal pairs and verify every target from the written rule."""
    examples, _ = t.examples()
    rows = t.requests()
    ids = (rows[0][1], rows[1][1])
    colors = []
    for i, ((key, answer), (_, token)) in enumerate(
        zip(examples, rows[: t.EXIT], strict=True)
    ):
        text = key[1]
        rules = k.g.RULE.findall(text)
        signals = frozenset(word for word, _ in rules)
        obs = text.splitlines()[2]
        goal = [
            letter for word, letter in rules if obs == f"Result The signal is {word}."
        ]
        room = i // 2 % 24
        layout = i // 48 % 4
        expected = "AB"[(i % 2) ^ (layout % 2)]
        if (
            len(rules) != 2
            or len(signals) != 2
            or goal != [expected]
            or token != ids["AB".index(expected)]
            or expected != answer
            or rules[0][1] != ("B" if layout in (1, 2) else "A")
        ):
            raise ValueError("Unexpected exit or order")
        if i < 48 and not i % 2:
            colors.append(signals)
        if signals != colors[room]:
            raise ValueError("Signal names changed within room")
    if len(set(colors)) != 16 or len(set.union(*(set(v) for v in colors))) != 8:
        raise ValueError("Unexpected signal distribution")
    return tuple(colors)


def folds(colors, split):
    if split not in SPLITS:
        raise ValueError("Unknown exclusion rule")
    for i, signals in enumerate(colors):
        keep = [
            j
            for j, other in enumerate(colors)
            if j != i
            and (split == ROOM or other != signals)
            and (split != WORDS or not other & signals)
        ]
        if not keep or i in keep:
            raise ValueError("Empty or contaminated fold")
        yield i, keep


def labels(colors):
    import numpy as np

    # The first observation always requires A in plain, B after relabeling.
    room = np.tile(np.repeat(np.arange(24), 2), 8)
    side = np.tile([1, -1], t.EXIT // 2)
    layout = np.arange(t.EXIT) // 48 % 4
    exit_id = side * np.array([1, -1, 1, -1])[layout]
    position = side * np.array([1, 1, -1, -1])[layout]
    # Assign the same sign to each unordered pair in all wordings and rooms.
    distinct = list(dict.fromkeys(colors))
    signs = np.random.default_rng(SEED).permutation([1, -1] * (len(distinct) // 2))
    sign = np.array([signs[distinct.index(v)] for v in colors])
    return room, np.column_stack([exit_id, position, exit_id * sign[room]])


def features():
    import numpy as np

    t.checked()
    raw = np.fromfile(t.DATA, dtype="<f4", count=t.EXIT * c.width()).reshape(t.EXIT, -1)
    a = k.r.WIDTH + k.p.W
    ids = c.config()["vocab"]
    ix, iy = [ids.index(token) for _, token in t.requests()[:2]]
    if not np.isfinite(raw).all() or len(ids) != 11:
        raise ValueError("Invalid reference data")
    logits = raw[:, a : a + len(ids)].astype(np.float64)
    best = raw[:, a + len(ids)]
    if not np.isin(best, [ids[ix], ids[iy]]).all():
        raise ValueError("Parent has non-exit decisions")
    return raw[:, : k.r.WIDTH], logits[:, ix] - logits[:, iy]


def kernel(features):
    import numpy as np

    a = features.astype(np.float64)
    lengths = np.linalg.norm(a, axis=1)
    if (lengths <= 0).any() or not np.isfinite(lengths).all():
        raise ValueError("Missing or invalid feature")
    a /= lengths[:, None]
    return a @ a.T


def crossfit(gram, colors, split, ridge=RIDGE):
    import numpy as np

    room, targets = labels(colors)
    out = np.full(targets.shape, np.nan)
    for i, keep in folds(colors, split):
        train = np.isin(room, keep)
        test = room == i
        subset = gram[train][:, train]
        subset[np.diag_indices_from(subset)] += ridge
        out[test] = gram[test][:, train] @ np.linalg.solve(subset, targets[train])
    if not np.isfinite(out).all():
        raise ValueError("Unscored holdout")
    return out


def score(prediction, goal):
    import numpy as np

    if prediction.shape != (t.EXIT,) or not np.isfinite(prediction).all():
        raise ValueError("Invalid fold scores")
    good = (prediction * goal > 0).reshape(2, 4, 24, 2)
    complete = good.all(axis=(0, 3))
    return [
        int(good.sum()),
        *(int(n) for n in complete.sum(1)),
        int(complete.all(0).sum()),
    ]


@cache
def config():
    t.checked()
    m.checked()
    return {
        "script": checksum(SCRIPT),
        "parent": read(t.DONE)["digest"],
        "rank": read(m.DONE)["digest"],
        "ridge": RIDGE,
        "seed": SEED,
        "columns": list(COLUMNS),
        "splits": list(SPLITS),
    }


def checked(file=None):
    data = b.ref.STORE.load(file or DONE, config())
    expected = {(ALL, ROOM, BINARY[0])} | {
        (col, split, target)
        for col in COLUMNS
        for split in SPLITS
        for target in BINARY[1:]
    }
    if len(data) != len(expected) or {tuple(v[:3]) for v in data} != expected:
        raise ValueError("Missing binding comparison")
    for col, split, name, hits, position, rms in data:
        if not math.isfinite(rms) or rms <= 0:
            raise ValueError("Bad prediction scale")
        for v in (hits, position):
            if (
                len(v) != 6
                or not all(type(n) == int for n in v)
                or not 0 <= v[0] <= t.EXIT
                or not 0 <= v[5] <= min(v[1:5])
                or max(v[1:5]) > 24
                or sum(v[1:5]) * 4 > v[0]
            ):
                raise ValueError("Bad prediction counts")
    return data


def run():
    import numpy as np

    if DONE.exists():
        return checked()
    cfg = config()
    colors = inventory()
    _, targets = labels(colors)
    data = []

    def record(col, split, name, output):
        data.append(
            [
                col,
                split,
                name,
                score(output, targets[:, 0]),
                score(output, targets[:, 1]),
                float(np.sqrt(np.mean(output**2))),
            ]
        )

    x, native = features()
    record(ALL, ROOM, BINARY[0], native)
    for col in COLUMNS:
        gram = kernel(x if col == ALL else x[:, m.checked()["ids"][col]])
        for split in SPLITS:
            outputs = crossfit(gram, colors, split)
            for name, prediction in zip(BINARY[1:], outputs.T, strict=True):
                record(col, split, name, prediction)
    ROOT.mkdir(parents=True, exist_ok=True)
    b.ref.STORE.save(DONE, cfg, data, checked)
    return checked()


def job():
    from campaign import Work

    return Work(
        "reasoning-binding-folds", DONE, ("bash", "run-reasoning-binding"), (t.DONE,)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        for col, split, name, hits, position, rms in run():
            print(col, split, name, hits, position, round(rms, 4))
