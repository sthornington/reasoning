"""Audit each model decision after generation and score entire counterfactual groups."""

import dense_atoms_trial as r
from followups import row
from width_study import read

f, a, h = r.f, r.a, r.h
PANELS = (("Letter", 0, 96, 4), ("Other", 96, 216, 4), ("Names", 216, 248, 2))


def verify(parts, gold, result):
    bits, counts, choice = result
    expected = f.truth(parts)

    def sums(bools):
        return [sum(bools[i : i + 4]) for i in range(0, 16, 4)]

    def eligible(values):
        return [name for name, n in zip(parts[0], values, strict=True) if n == parts[1]]

    if (
        eligible(sums(expected)) != [gold]
        or len(bits) != 16
        or len(counts) != 4
        or choice not in parts[0]
    ):
        raise ValueError("Unexpected reference or action")
    judged = [b == 0 for b in bits]
    correct = sum(x == y for x, y in zip(judged, expected, strict=True))
    counted = sum(x == y for x, y in zip(counts, sums(judged), strict=True))
    return (
        correct,
        counted,
        choice == gold,
        correct == 16 and counted == 4 and choice == gold,
    )


def solved(flags, width):
    if not flags or len(flags) % width:
        raise ValueError("Incomplete groups")
    return {
        i // width for i in range(0, len(flags), width) if all(flags[i : i + width])
    }


def count_errors(predictions):
    observed = {}
    for bits, counts, _ in predictions:
        for i, n in enumerate(counts):
            key = tuple(bits[4 * i : 4 * i + 4])
            if n != observed.setdefault(key, n):
                raise ValueError("Same count prompt produced distinct actions")
    return sorted((key, n) for key, n in observed.items() if key.count(0) != n), len(
        observed
    )


def reference():
    data = h.dataset()
    qs = [q for q in data[0][0] if q.domain == "logic"]
    wins = h.checked(h.TEACHER, data)["logic"]
    groups = {
        i // 2 for i in range(0, len(qs), 2) if qs[i].uid.rsplit("-", 1)[0] in wins
    }
    if len(groups) != len(wins):
        raise ValueError("Unmatched teacher cases")
    return [q.gold for q in a.t.rows(a.t.BASE)] + [q.answer for q in qs], {
        "Letter": set(a.t.verified("test")),
        "Names": groups,
    }


def audit(k, ref):
    keys, teachers = ref
    predictions = r.checked(k)
    scores = [
        verify(t, g, pred)
        for t, g, pred in zip(r.inputs(), keys, predictions, strict=True)
    ]
    summary = []
    for label, i, j, width in PANELS:
        hits, counts, right, strict = zip(*scores[i:j], strict=True)
        wins = solved(right, width)
        complete = solved(strict, width)
        gold = teachers.get(label)
        summary.append(
            row(
                k,
                label,
                f"{sum(hits)}/{16 * (j - i)}",
                hits.count(16),
                f"{sum(counts)}/{4 * (j - i)}",
                f"{sum(right)}/{j - i}",
                f"{len(wins)}/{(j - i) // width}",
                len(complete),
                "—" if gold is None else f"{len(wins & gold)}/{len(gold)}",
                "—" if gold is None else len(gold - wins),
            )
        )
    doc = read(r.marker(k))["data"]
    slots = [(0, 2), (2, 7), (7, 11)]
    mistakes, total = count_errors(predictions)
    costs = []
    for stage, (lo, hi) in zip(r.STAGES, slots, strict=True):
        batch = doc[stage]["rows"]
        costs.append(f"{sum(t in a.IDS[lo:hi] for _, t, _ in batch)}/{len(batch)}")
    return summary, row(
        k,
        *costs,
        f"{total - len(mistakes)}/{total}",
        sum(len(d["rows"]) for d in doc.values()),
        sum(x[0] for d in doc.values() for x in d["rows"]),
        f"{sum(d['seconds'] for d in doc.values()):.2f}",
    )


def report():
    if not r.marker(r.BASE).exists():
        return []
    records = f.records()
    parts = []
    runtime = []
    ref = reference()
    for k in r.ORDER:
        if not r.marker(k).exists():
            break
        rows, times = audit(k, ref)
        parts.extend(rows)
        runtime.append(times)
    size = records["files"][f.OUTCOME]["bytes"]
    return [
        "### Can the student solve a puzzle one statement at a time?",
        "",
        "The [registered procedure](ACTIVATIONS.md#can-final-puzzle-answers-teach-the-student-to-judge-individual-claims) uses the 1.52 GB student with 16 binary judgments, four counts and one choice per puzzle. Each decision takes the highest scoring allowed first token. The controller supplies the structure and reuses identical prompts. All 969 unique claim prompts differ from training. These are previously tested puzzle families. They measure transfer within a specific format.",
        "",
        f"Outcome uses the winning option from each of 98 correct teacher answers. Shuffle permutes the winning options within each required count. Explicit uses the truth of every claim. All three add 11,520 parameters in a rank-one adapter of {size:,} bytes. Threshold adds {records['bias']:+.3f} to the YES score, fitted using the same teacher answers as outcome. Baseline and reopen have no edit. At inference the student sees the requested total in the puzzle. It receives no answer key or computed count.",
        "",
        "A complete table requires all 16 judgments. We score counts against the model’s own judgments. A group requires the right final answer on all four versions of a letter puzzle or both versions of a named puzzle. Verified groups also require every judgment and count to be correct. Kept and missed use the teacher’s successful groups and the student's final answers. Other structures have no teacher comparison.",
        "",
        "| Student | Panel | Truth calls | Tables | Counts | Answers | Groups | Verified | Kept | Missed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *parts,
        "",
        "Each of the first three columns below counts distinct prompts where the unconstrained top token was in the allowed set, before applying any bias. Seconds include all three process launches, loading and internal replay checks. Calls and input tokens exclude replay checks. These times include reuse across questions and do not estimate standalone latency.",
        "",
        "| Student | Truth | Count | Choice | Counts correct | Calls | Input tokens | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *runtime,
        "",
    ]
