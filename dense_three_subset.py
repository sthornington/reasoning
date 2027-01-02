"""Enumerate simultaneous Q3_K removals from the 491 MB reader with exact layer quotas."""

import math
from functools import cache
from itertools import combinations
from pathlib import Path

import dense_three_absorb_export as prior
import dense_three_calendar_fit as reader
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
fit, pack = prior.fit, prior.pack
stats = fit.plan.stats
STORE = reader.cap.STORE
ROOT = reader.ROOT / "subsets"
READY = ROOT / "selection.json"
SIZES = pack.rank.SIZES
BASE, RESET = "intact", "restore"
BUDGETS = (32, 64)
JOINT, SINGLE = METHODS = ("joint", "single")
EDITS = {m + str(n): (m, n) for n in BUDGETS for m in METHODS}
ORDER = (BASE, *EDITS, RESET)


def config():
    return {
        "plan": checksum(SCRIPT),
        "fit": checksum(fit.SCRIPT),
        "prior": read(prior.READY)["digest"],
        "calibration": read(stats.READY)["digest"],
        "widths": list(SIZES),
        "budgets": list(BUDGETS),
        "origin": reader.C,
        "selection": read(fit.READY)["digest"],
        "reader": read(reader.READY)["digest"],
        "head": checksum(reader.head(reader.C, reader.LINK)),
    }


def layout():
    return pack.layout(fit.checked()[reader.C][0])


def restrict(rows, ids):
    # Rebase the archived projections on the surviving 491 MB groups.
    out = []
    if len(rows) != 7 or not ids or len(set(ids)) != len(ids):
        raise ValueError("Incomplete panel or layer")
    for m in rows:
        x = [[m[i][j] for j in ids] for i in ids]
        total = math.fsum(map(math.fsum, x))
        if not 0 < total < math.inf:
            raise ValueError("Invalid group response")
        out.append([[v / total for v in r] for r in x])
    return out


def errors(rows, indices):
    return [math.fsum(m[i][j] for i in indices for j in indices) for m in rows]


def layer(rows, capacity):
    """For each legal count, minimize the largest of the seven projected losses."""
    n = len(rows[0])
    if not 0 <= capacity < n or n > 16 or len(rows) != 7:
        raise ValueError("Invalid search size")
    prices = [max(errors(rows, (j,))) for j in range(n)]
    sorted_ids = sorted(range(n), key=prices.__getitem__)
    entries = []
    for count in range(capacity + 1):
        # Use the same objective for the diagonal comparator, ranking groups alone.
        individual = tuple(sorted(sorted_ids[:count]))
        cost, ids = min(
            (max(errors(rows, subset)), subset)
            for subset in combinations(range(n), count)
        )
        if not 0 <= cost < math.inf:
            raise ValueError("Invalid response cost")
        entries.append((cost, ids, individual))
    return entries


def allocate(layers, budgets):
    """Minimize the sum of layer costs for each exact group budget."""
    if not budgets or min(budgets) < 0 or len(set(budgets)) != len(budgets):
        raise ValueError("Expected distinct budgets")
    dp = {0: (0.0, ())}
    for choices in layers:
        next_dp = {}
        for count, (prev, path) in dp.items():
            for k, (cost, *_) in enumerate(choices):
                if count + k > max(budgets):
                    break
                item = (prev + cost, (*path, k))
                if count + k not in next_dp or item < next_dp[count + k]:
                    next_dp[count + k] = item
        dp = next_dp
    if any(n not in dp for n in budgets):
        raise ValueError("Unavailable group budget")
    return {n: dp[n][1] for n in budgets}


def make(train, kept, sizes, budgets):
    if not len(train) == len(kept) == len(sizes):
        raise ValueError("Missing layer")
    choices = [[(0.0, (), ())]]
    for i in range(1, len(sizes)):
        limit = len(kept[i]) - (sizes[i] + 3) // 4
        choices.append(layer(train[i], limit))
    plans = {}
    for n, quota in allocate(choices, budgets).items():
        for j, method in enumerate(METHODS, 1):
            plans[method + str(n)] = [
                [i, kept[i][k]]
                for i, count in enumerate(quota)
                for k in choices[i][count][j]
            ]
    return plans


def remaining(kept, removed):
    omit = set(map(tuple, removed))
    groups = [tuple(j for j in ids if (i, j) not in omit) for i, ids in enumerate(kept)]
    if (
        len(omit) != len(removed)
        or sum(map(len, groups)) + len(omit) != sum(map(len, kept))
        or groups[0] != kept[0]
        or any(len(g) * 4 < s for g, s in zip(groups, SIZES, strict=True))
    ):
        raise ValueError("Unmatched removal, block zero or quarter-width violation")
    return groups


def measure(x, kept, removed):
    gone = set(map(tuple, removed))
    response = [
        errors(rows, [k for k, j in enumerate(ids) if (i, j) in gone])
        for i, (rows, ids) in enumerate(zip(x, kept, strict=True))
    ]
    losses = [sum(col) for col in zip(*response, strict=True)]
    return [sum(map(max, response)), *losses]


def compute():
    kept = layout()
    observed = stats.checked()
    train = [restrict(g, ids) for g, ids in zip(observed["train"], kept, strict=True)]
    masks = make(train, kept, SIZES, BUDGETS)
    hold = [restrict(g, ids) for g, ids in zip(observed["hold"], kept, strict=True)]
    return {
        a: {
            "removed": ids,
            "train": measure(train, kept, ids),
            "hold": measure(hold, kept, ids),
        }
        for a, ids in masks.items()
    }


def validate(doc, kept):
    if set(doc) != set(EDITS):
        raise ValueError("Incomplete plans")
    for n in BUDGETS:
        layouts = []
        for m in METHODS:
            record = doc[m + str(n)]
            gone = record["removed"]
            if len(gone) != n or any(
                len(record[s]) != 8 or any(not 0 <= x < math.inf for x in record[s])
                for s in ("train", "hold")
            ):
                raise ValueError("Invalid cost or count")
            layouts.append(remaining(kept, gone))
        if (
            layouts[0] == layouts[1]
            or list(map(len, layouts[0])) != list(map(len, layouts[1]))
            or doc[JOINT + str(n)]["train"][0]
            > doc[SINGLE + str(n)]["train"][0] + 1e-10
        ):
            raise ValueError("Unmatched quotas or suboptimal joint score")
    return doc


@cache
def checked(file=READY):
    return validate(STORE.load(file, config()), layout())


def run():
    if READY.is_file():
        return checked()
    cfg = config()
    doc = validate(compute(), layout())
    if cfg != config():
        raise ValueError("Changed calibration")
    ROOT.mkdir(parents=True, exist_ok=True)
    STORE.save(READY, cfg, doc, checked)
    for a, d in doc.items():
        print(a, d["train"][0], d["hold"][0], flush=True)


def job():
    from campaign import Work

    return Work(
        "subset-selection",
        READY,
        ("flock", ".local/subsets.lock", "python3", "-B", SCRIPT.name),
        (prior.READY, stats.READY, reader.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
