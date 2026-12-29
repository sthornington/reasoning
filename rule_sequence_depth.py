"""Select joint four- and eight-cut layouts from independent and paired rankings."""

import random
from itertools import combinations
from statistics import mean

import rule_sequence as seq
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = seq.ROOT / "larger"
SCAN = ROOT / "scan.json"
DEPTHS = (4, 8)
METHODS = ("additive", "paired")
LIMIT = 12
RANDOM = 16
SEED = 493721
WIDE = tuple(sorted(seq.j.f.WIDE))
REGULAR = tuple(sorted(set(seq.j.BLOCKS) - set(WIDE)))


def job():
    from campaign import Work

    return Work(
        "rule-sequence-larger",
        SCAN,
        (*seq.job().command[:-1], "rule_sequence_depth.py"),
        (seq.SCAN,),
    )


def predictions(table, n):
    if n not in DEPTHS or set(table) != set(seq.PAIRS):
        raise ValueError("Unexpected pair grid")

    def pair(a, b):
        return table[tuple(sorted((a, b)))]

    grand = mean(table.values())
    w = {a: mean(pair(a, b) for b in REGULAR) for a in WIDE}
    r = {b: mean(pair(a, b) for a in WIDE) for b in REGULAR}
    grid = {}
    for ww in combinations(WIDE, 2):
        for rr in combinations(REGULAR, n - 2):
            layout = tuple(sorted(ww + rr))
            additive = (
                sum(w[i] for i in ww) / 2 + sum(r[i] for i in rr) / len(rr) - grand
            )
            paired = sum(pair(a, b) for a in ww for b in rr) / (2 * len(rr))
            grid[layout] = (additive, paired)
    return grid


def proposals(table, n):
    grid = predictions(table, n)
    lists = {
        m: sorted(grid, key=lambda x, i=i: (grid[x][i], x))[:LIMIT]
        for i, m in enumerate(METHODS)
    }
    pool = sorted(set(grid) - set().union(*lists.values()))
    lists["random"] = random.Random(SEED + n).sample(pool, RANDOM)
    return {k: list(map(list, v)) for k, v in lists.items()}


def score(rows, ref, changed):
    return mean(seq.scores(rows, ref, changed)["dense"])


def prior(panels, data):
    train = panels[0]
    return {
        pair: score(
            train, data["reference"][: len(train)], data["rows"][0][seq.key_for(pair)]
        )
        for pair in seq.PAIRS
    }


def config():
    meta, panels, parent = seq.config()
    original = seq.checked()
    costs = prior(panels, original)
    cfg = {
        "version": 1,
        "source": meta["source"],
        "scan": digest(original),
        "lists": {str(n): proposals(costs, n) for n in DEPTHS},
        "decoder": meta["code"],
        "seed": SEED,
    }
    return cfg, panels, parent, original["reference"]


def experiment(groups, panels, ref, evaluate):
    rows = [{}, {}]
    train, held = panels
    seq.validate([*train, *held], ref, True)
    winners = {}
    for n in DEPTHS:
        subsets = groups[str(n)]
        measured = {}
        for method in (*METHODS, "random"):
            for layout in subsets[method]:
                k = seq.key_for(layout)
                if k not in rows[0]:
                    values = evaluate(0, layout)
                    measured[k] = score(train, ref[: len(train)], values)
                    rows[0][k] = values

        def rank(v, costs=measured):
            return costs[seq.key_for(v)], v

        choice = {m: min(subsets[m], key=rank) for m in METHODS}
        choice["export"] = min(choice.values(), key=rank)
        winners[str(n)] = choice
    # Both sizes are locked before any checks.
    for group in winners.values():
        for layout in group.values():
            k = seq.key_for(layout)
            if k not in rows[1]:
                rows[1][k] = evaluate(1, layout)
                seq.validate(held, rows[1][k])
    return {"rows": rows, "winners": winners}


def checked():
    doc = read(SCAN)
    cfg, panels, _, ref = config()
    data = doc["data"]
    if doc["config"] != cfg or doc["digest"] != digest(data):
        raise ValueError("Modified grid")

    def replay(i, pair):
        return data["rows"][i][seq.key_for(pair)]

    if data != experiment(cfg["lists"], panels, ref, replay):
        raise ValueError("Changed choices")
    return data


def run():
    cfg, panels, parent, original = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    if checksum(parent) != cfg["source"]:
        raise ValueError("Changed source")
    seq.build()

    def scan(ref, times, query):
        if ref != original:
            raise ValueError("Changed intact scores")
        return experiment(cfg["lists"], panels, ref, lambda i, v: query(i, v)[0])

    data = seq.run_probe(parent, panels, scan, root=ROOT)
    if cfg != config()[0] or checksum(parent) != cfg["source"]:
        raise ValueError("Altered student or training material")
    write(SCAN, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified larger layouts", checked()["winners"])


if __name__ == "__main__":
    run()
