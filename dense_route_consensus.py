"""Ask which activation effects and decisions persist across numerical paths."""

import dense_route_boundary_report as b
import dense_route_path as t
from dense_channel_report import table
from followups import row

v = t.v
POINTS = ("F2", "F8", "F14", "F20", "F25", "norm", "scores")
ARMS = (v.FIT, *b.CONTROLS)
START = "**Which effects repeat across both widths and all three calculations?**"


def wins(item, work):
    errors = [item[k][0 if work else 1] for k in ARMS]
    along = [b.projection([item], k, 0, 1, work)[1] for k in ARMS]

    def best(values):
        return tuple(
            z < min(values[:i] + values[i + 1 :]) for i, z in enumerate(values)
        )

    return best(along) + best(errors)


def paired(meta, runs):
    if len(runs) != 6:
        raise ValueError("Incomplete arithmetic comparison")
    tests, direct = {}, {}
    for (name, i, mode, gold), *cases in zip(meta, *runs, strict=True):
        if name not in ("logic", "cards") or mode not in ("direct", "open"):
            raise ValueError("Unexpected condition")
        key = name, i
        found = tests.setdefault(key, {})
        if mode in found:
            raise ValueError("Repeated condition")
        found[mode] = [
            [wins(path[t.FINAL.index(p)], name == "logic") for path, _ in cases]
            for p in POINTS
        ]
        if mode == "direct":
            diff = [(z[v.FIT] == gold) - (z[v.JOINT] == gold) for _, z in cases]
            direct[key] = (
                all(x == 1 for x in diff),
                all(x == -1 for x in diff),
                any(x == 1 for x in diff),
                any(x == -1 for x in diff),
            )
    if set(tests) != set(direct) or any(len(z) != 2 for z in tests.values()):
        raise ValueError("Incomplete pair")
    for name in sorted({k[0] for k in tests}):
        keys = [k for k in tests if k[0] == name]
        for i, p in enumerate(POINTS):
            counts = [
                sum(
                    all(cell[j] for end in tests[k].values() for cell in end[i])
                    for k in keys
                )
                for j in range(6)
            ]
            yield name, p, len(keys), *counts
        yield (
            name,
            "direct",
            len(keys),
            *map(sum, zip(*(direct[k] for k in keys), strict=True)),
        )


def report(data):
    if len(data) < 2:
        return []
    (meta, *first), (other, *second) = data
    if meta != other:
        raise ValueError("Different inputs")
    points, decisions = [], []
    for name, p, n, *counts in paired(meta, first + second):
        if p == "direct":
            decisions.append(row(name, n, *counts))
        else:
            points.append(row(name, p, n, *counts))
    return [
        START
        + " [Protocol](ACTIVATIONS.md#which-part-of-the-edit-survives-different-calculations). Each count requires a strict win over both alternatives on the same prompt under all twelve conditions. The first three columns measure error along the line joining the two endpoints. The last three use the full distance. Target Joint on logic and the exchanged endpoint on cards.",
        "",
        *table(
            "Task/Point/N/Along fit/Along shuffle/Along center/Full fit/Full shuffle/Full center",
            points,
            2,
        ),
        "For the direct ending only, count prompts where Fit corrected a wrong Joint choice or lost a correct one. All requires repetition across six settings. Any requires at least one.",
        "",
        *table("Task/N/All gained/All lost/Any gained/Any lost", decisions, 1),
    ]
