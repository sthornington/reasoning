"""Score autonomous decisions, paired contrast and a separate formatting diagnostic."""

import dense_opening_play as p
from dense_channel_report import table
from followups import row
from width_study import read

g = p.g
START = (
    "**Can a single frozen opening help autonomous play on unfamiliar button sets?**"
)


def score(games, rows):
    g.validate(games, rows)
    if not games or len(games) % 2:
        raise ValueError("Unpaired panel")
    for a, b in zip(games[::2], games[1::2], strict=True):
        if a[:2] != b[:2] or sum(x != y for x, y in zip(a[2], b[2], strict=True)) != 2:
            raise ValueError("Unmatched contrast")

    def pair(s):
        return {j for j in range(len(rows) // 2) if {2 * j, 2 * j + 1} <= s}

    wins = {i for i, z in enumerate(rows) if z["correct"]}
    valid = {i for i, z in enumerate(rows) if len(z["moves"]) == 2}
    relaxed = set()
    for i in valid:
        k, w, t = games[i]
        if rows[i]["done"] and rows[i]["final"].replace(" ", "") == "".join(
            k[w.index(a)] for a in t
        ):
            relaxed.add(i)
    if not wins <= relaxed:
        raise ValueError("Lost a strict win")
    return wins, pair(wins), relaxed, pair(relaxed), valid


def passes(teacher, baseline, test, control):
    return (
        baseline[0] <= test[0]
        and baseline[1] <= test[1]
        and bool((teacher[1] & test[1]) - baseline[1])
        and len(test[1]) > max(len(baseline[1]), len(control[1]))
    )


def timing(doc):
    calls = doc["calls"]
    return sum(
        n for _, batch in calls for n, _ in batch
    ), f"{sum(t for t, _ in calls):.2f}"


def report():
    if not g.TEACHER.is_file():
        return []
    games = g.panel()
    leader = g.teacher()
    t = score(games, leader["games"])
    rows = []
    paired = []
    detail = []
    costs = []

    def add(name, arm, data, hits, base, changed):
        wins, pairs, loose, loosepairs, valid = hits
        rows.append(
            row(
                name,
                arm,
                len(valid),
                len(wins),
                len(pairs),
                len(loose),
                len(loosepairs),
                *timing(data),
                changed,
            )
        )
        paired.append(
            row(
                name,
                arm,
                *[
                    v
                    for j in range(2)
                    for v in (
                        len(hits[j] & t[j]),
                        len(t[j] - hits[j]),
                        len(hits[j] - base[j]),
                        len(base[j] - hits[j]),
                    )
                ],
            )
        )

    add("120B", "ordinary", leader, t, t, 0)
    for w in p.WIDTHS:
        if p.marker(w).is_file():
            cfg = p.config(w)
            result = p.checked(w)
            data = result["arms"]
            tag = "2.98B" if w == p.m.D else "3.25B"
            hits = {mode: score(games, doc["games"]) for mode, doc in data.items()}
            for a in g.ARMS:
                add(tag, a, data[a], hits[a], hits[p.FREE], sum(data[a]["changes"]))
            buf = result["buffers"]
            costs.append(
                row(
                    tag,
                    cfg["model"]["parameters"],
                    cfg["model"]["bytes"],
                    p.CONTROL.size,
                    *(buf[k] for k in ("model", "adapter", "KV", "compute")),
                    f"{result['seconds']:.2f}",
                    "yes"
                    if passes(t, hits[p.FREE], hits[p.FIXED], hits[p.MODAL])
                    else "no",
                )
            )
    if all(p.artifact(mode).is_file() for mode in p.VOTES):
        a, b = (p.policy(mode) for mode in p.VOTES)
        counts = read(p.artifact(p.MODAL))["data"]["support"]
        detail = [
            f"All 24 development histories agreed at each of the ten wider votes. Support for the smaller model's modal choices ranged from {min(counts)} to {max(counts)} of 24. The two policies differ in {sum(x != y for x, y in zip(a, b, strict=True))} positions.",
            "",
        ]
    return [
        START
        + " [Protocol](ACTIVATIONS.md#can-one-frozen-opening-help-a-model-play-on-its-own). Each player makes its own two tests in 48 games. Both targets in a pair use the same wiring. Free plays without intervention. Fixed uses the wider model's unanimous ten-position policy and modal uses the narrower model's own most frequent choices with ties broken by lowest token number. Both are learned offline on the same separate 24 development histories. Reset repeats free generation after both interventions.",
        "",
        *detail,
        "Exact requires three button letters together. Pairs require both exact replies. The two relaxed columns remove ordinary spaces only. Valid counts games with two legal tests. Seconds sum request times on the GB10. Tokens include all three turns and any imposed starting positions. Changed counts disagreements with the greedy choice at each forced step.",
        "",
        *table(
            "Model/Policy/Valid/Exact/Pairs/Relaxed/Relaxed pairs/Tokens/Seconds/Changed",
            rows,
            2,
        ),
        "Kept and missed use the teacher's exact wins. Gains and losses use the same model's free play. The teacher row supplies the reference for both units.",
        "",
        *table(
            "Model/Policy/Kept/Missed/Gained/Lost/Pairs kept/Pairs missed/Pairs gained/Pairs lost",
            paired,
            2,
        ),
        *(
            [
                "Model bytes and parameters include the adapter. Each fixed or modal run uses one additional ten-entry policy of signed 32-bit token identifiers. Free and reset require none. Memory columns are named CUDA allocations in MiB. Elapsed time covers model load, four runs and rollback. To pass, fixed must retain every previous individual and paired win, add a teacher pair and exceed both controls in exact pairs.",
                "",
                *table(
                    "Model/Parameters/Bytes/Policy bytes/Weights/Adapter/KV/Compute/Seconds/Pass",
                    costs,
                    1,
                ),
            ]
            if costs
            else []
        ),
    ]
