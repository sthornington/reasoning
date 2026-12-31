"""Aggregate conditional answers only. No generated work ever reaches the report."""

from collections import defaultdict
from itertools import permutations

import dense_channel_report as compact
import dense_joint_memory as m
from followups import row

START = "**Can one width use the other width's work or its attention state?**"
NAMES = {
    "w": "wide",
    "d": "narrow",
    "k": "keys",
    "v": "values",
    "l": "first 13",
    "h": "last 13",
}


def classify(answer, v, game):
    text, _n, done, _state, _k = v
    if not done:
        return False, False
    if game:
        return text == answer, text.replace(" ", "") == answer
    return text.casefold() == answer.casefold(), False


def score(targets, rows):
    groups = defaultdict(list)
    gold = defaultdict(set)
    for i, ((domain, uid, answer, ok), rec) in enumerate(
        zip(targets, rows, strict=True)
    ):
        if set(rec) != set(m.MODES):
            raise ValueError("Incomplete interventions")
        groups[domain, uid].append(i)
        truth = gold[domain]
        if ok:
            truth.add(uid)
    solved = {v: defaultdict(set) for v in m.MODES}
    relaxed = {v: set() for v in m.MODES}
    for (s, uid), ii in groups.items():
        game = s == "games"
        if len(ii) != (1 if game else 2) or len({targets[i][3] for i in ii}) != 1:
            raise ValueError("Missing pair or changed teacher")
        for v in m.MODES:
            val = [classify(targets[i][2], rows[i][v], game) for i in ii]
            if all(x[0] for x in val):
                solved[v][s].add(uid)
            if game and val[0][1]:
                relaxed[v].add(uid)
    if "games" not in gold:
        skills = [s for s in gold if s != "evidence"]
        for vals in (gold, *solved.values()):
            vals["unaided"] = set().union(*(vals[s] for s in skills))
    return gold, solved, relaxed


def direction(gold, solved, s):
    baseline = solved["ddd"][s] & gold[s]
    result = []
    for k in ("wdd", "dwd", "ddw"):
        trial = solved[k][s] & gold[s]
        result.extend([len(trial - baseline), len(baseline - trial)])
    return result


def split_gap(truth, hits):
    def utility(label):
        return len(truth & hits["".join(label)])

    effects = [[], [], []]
    for order in permutations(range(3)):
        key = list("ddd")
        for stage in order:
            old = utility(key)
            key[stage] = "w"
            effects[stage].append(utility(key) - old)
    gap = utility("www") - utility("ddd")
    if sum(map(sum, effects)) != 6 * gap:
        raise ValueError("Unaccounted endpoint difference")
    return gap, [(sum(z) / 6, min(z), max(z)) for z in effects]


def report():
    present = [q for q in m.PANELS if m.marker(q).is_file()]
    if not present:
        return []
    rates, counts, terms, measure = [], [], [], []
    effects = []
    for panel in present:
        targets, doc = m.checked(panel)
        rows = doc["rows"]
        gold, hits, spaces = score(targets, rows)
        measure.append(row(panel, len(targets), f"{doc['seconds']:.2f}"))
        for s in gold:
            if s in ("games", "unaided", "evidence"):
                versions = {s: {k: v[s] for k, v in hits.items()}}
                if s == "games":
                    versions["spaces"] = spaces
                for label, result in versions.items():
                    gap, parts = split_gap(gold[s], result)
                    effects.append(
                        row(
                            panel,
                            label,
                            gap,
                            *(
                                v
                                for mean, lo, hi in parts
                                for v in (f"{mean:.2f}", lo, hi)
                            ),
                        )
                    )
                rates.append(
                    row(
                        panel,
                        s,
                        len(gold[s]),
                        len(gold[s] & hits["ddd"][s]),
                        *direction(gold, hits, s),
                    )
                )
            for mode in m.MODES:
                v = hits[mode][s]
                is_game = s == "games"
                counts.append(
                    row(
                        panel,
                        s,
                        *[NAMES[k] for k in mode],
                        len(v),
                        len(v & gold[s]),
                        len(gold[s] - v),
                        len(v - gold[s]),
                        len(v - hits["ddd"][s]),
                        len(hits["ddd"][s] - v),
                        len(v - hits["www"][s]),
                        len(hits["www"][s] - v),
                        len(spaces[mode]) if is_game else "—",
                    )
                )
        for w in ("w", "d"):
            v = [z[w + "dd"] for z in rows]
            terms.append(
                row(
                    panel,
                    NAMES[w],
                    sum(r[4] for r in v),
                    sum(r[3] == "limit" for r in v),
                    sum(r[3] == "early" for r in v),
                )
            )
    return [
        START
        + " [Exploratory crossover](ACTIVATIONS.md#does-narrowing-damage-the-work-its-attention-memory-or-the-final-answer). Wide is 3.25B Joint and narrow is 2.98B Joint. The first two game panels use the same cases with observations from either width. Eighteen histories coincide. Repeat uses the earlier 24 games with wide observations. Games here score the final answer conditional on the recorded observations. Each reasoning draw has 48 unaided pairs and eight evidence pairs. The teacher target stays fixed.",
        "",
        "Use the smaller file throughout as the reference. Replace only the model writing the work, only the model computing attention memory from the fixed work or only the model generating the answer. Gains and losses count teacher successes.",
        "",
        *compact.table(
            "Panel/Skill/Teacher/Narrow kept/Work +/Work −/Memory +/Memory −/Answer +/Answer −",
            rates,
            2,
        ),
        "Start with the narrow file and change the three stages to wide in each of six orders. Each stage shows its mean change in teacher successes and the smallest and largest change. The three unrounded means sum to the wide minus narrow gap. A change that depends on order signals interaction between stages. Spaces is diagnostic.",
        "",
        *compact.table(
            "Panel/Skill/Gap/Work mean/Min/Max/Memory mean/Min/Max/Answer mean/Min/Max",
            effects,
            2,
        ),
        "Each row names the writer, the memory source and the answer reader. When the memory column names a subset, only that part comes from the wider encoder. All other memory stays narrow. Work ends before any answer token. Keep, miss and extra compare with the teacher. The last column allows removing ordinary spaces on games. Donor information would require a second model, so these rows measure interventions only.",
        "",
        *compact.table(
            "Panel/Skill/Writer/Memory/Reader/Solved/Keep/Miss/Extra/Narrow +/Narrow −/Wide +/Wide −/Spaces allowed",
            counts,
            5,
        ),
        "Prefix tokens include the transition to the answer. Limit and early count forced closures at the work limit and after an early stop. Both unmodified endpoints reproduced their generated paths after replay. Each narrower cache was restored after the partial exchanges.",
        "",
        *compact.table("Panel/Writer/Prefix tokens/Limit/Early", terms, 2),
        "Elapsed time includes both model loads, work generation, re-encoding, exchanges and rollback.",
        "",
        *compact.table("Panel/Prompts/Seconds", measure, 1),
    ]
