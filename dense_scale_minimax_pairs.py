"""Explain answer changes on matched pairs and complete premise-by-instruction sets."""

from collections import Counter

from dense_channel_report import table
from dense_switch_fit import response
from followups import row

PATTERNS = ("constant", "premise", "rule", "right", "wrong", "one", "three", "invalid")
STATES = ("right", "same", "wrong", "invalid")


def classify(values):
    # Coordinates are (premise, instruction), both binary.
    if set(values) != {(a, b) for a in (0, 1) for b in (0, 1)} or set(
        values.values()
    ) - {-1, 0, 1}:
        raise ValueError("Need four matched signed replies")
    if 0 in values.values():
        return "invalid"
    hits = sum((v > 0) == (a == b) for (a, b), v in values.items())
    if hits != 2:
        return {0: "wrong", 1: "one", 3: "three", 4: "right"}[hits]
    if len(set(values.values())) == 1:
        return "constant"
    return "premise" if values[0, 0] == values[0, 1] else "rule"


def profile(qs, rows):
    by_group = {}
    for q, (uid, text, _, done, _) in zip(qs, rows, strict=True):
        expected = 1 if q.side == q.direction else -1
        group = by_group.setdefault((q.group, q.code), {})
        if (
            uid != q.uid
            or response(q, q.answer) != expected
            or (q.side, q.direction) in group
        ):
            raise ValueError("Changed answer polarity or duplicate")
        group[q.side, q.direction] = response(q, text) if done else 0
    counts = Counter(classify(v) for v in by_group.values())
    if sum(counts.values()) != 96:
        raise ValueError("Incomplete transfer draw")
    pairs = {}
    for (g, code), v in by_group.items():
        for b in (0, 1):
            x, y = v[0, b], v[1, b]
            status = (
                "invalid"
                if not x * y
                else "same"
                if x == y
                else "right"
                if (x > 0) == (b == 0)
                else "wrong"
            )
            pairs[g, code, b] = status
    return counts, pairs


def changes(old, new, goal):
    result = Counter((old[k], new[k]) for k in goal)
    if sum(result.values()) != len(goal):
        raise ValueError("Incorrect transfer counts")
    return [[result[a, b] for b in STATES] for a in STATES]


def report(qs, teacher, docs, rec, gold, contrasts):
    patterns, transitions, summary = [], [], []
    goal = gold[1]["reversal"]
    states = {}
    for m, rows in [("teacher", teacher), *((m, v["rows"]) for m, v in docs.items())]:
        counts, marks = profile(qs, rows)
        records = gold if m == "teacher" else rec[m]
        if {k for k, state in marks.items() if state == "right"} != records[1][
            "reversal"
        ] or counts["right"] != records[0][5]:
            raise ValueError("Four-way and reversal scores disagree")
        patterns.append(row(m, *(counts[p] for p in PATTERNS)))
        states[m] = marks
    for a, b in contrasts:
        matrix = changes(states[a], states[b], goal)
        for state, v in zip(STATES, matrix, strict=True):
            transitions.append(row(a, b, state, *v))
        deltas = []
        for k in STATES:
            deltas.append(sum((states[b][p] == k) - (states[a][p] == k) for p in goal))
        gain = (rec[b][1]["answer"] - rec[a][1]["answer"]) & gold[1]["answer"]
        lost = (rec[a][1]["answer"] - rec[b][1]["answer"]) & gold[1]["answer"]
        paired = sum(p[:3] in goal for p in gain) - sum(p[:3] in goal for p in lost)
        part = len(gain) - len(lost) - paired
        if (
            not any(matrix[3])
            and not any(v[3] for v in matrix)
            and paired != deltas[0] - deltas[2]
        ):
            raise ValueError("Net answer change disagrees with paired changes")
        summary.append(row(a, b, len(goal), *deltas, paired, part, paired + part))
    return [
        "Exploratory response patterns across 96 sets of four prompts. Each crosses two premises with opposite instructions at a fixed answer code. Constant gives the same answer throughout. Premise and Rule vary only with that factor, in either direction. Right and Wrong require all four choices to have the stated outcome. One and Three count sets with exactly that many correct replies. Invalid includes any malformed reply.",
        "",
        *table("File/Constant/Premise/Rule/Right/Wrong/One/Three/Invalid", patterns, 1),
        "Net changes on pairs the teacher solved. Same means the reply stayed fixed across a premise change. Paired counts the net teacher answers gained on those pairs. Other counts the remaining individual teacher successes. When every reply is valid, Paired equals the change in Right minus the change in Wrong.",
        "",
        *table(
            "From/To/Teacher pairs/Right/Same/Wrong/Invalid/Paired/Other/Total",
            summary,
            2,
        ),
        "Transitions among those teacher pairs. Each row starts in the named state before the change. Columns show its state afterward.",
        "",
        *table("From/To/Before/Right/Same/Wrong/Invalid", transitions, 3),
    ]
