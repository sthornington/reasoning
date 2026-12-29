"""Separate pre-existing misses from damage and recovery after physical cuts."""

import rule_width as w
from followups import row
from signed_transfer import answers
from timed_report import change

LABELS = {
    "teacher": "120B teacher",
    "intact": "3.22B intact",
    "raw24": "2.69B cut",
    "fitted": "2.69B four fits",
    "anchor24": "2.69B sorted",
    "raw19": "2.39B cut",
    "anchor19": "2.39B sorted",
}
REFERENCE = {
    "raw24": "intact",
    "fitted": "raw24",
    "anchor24": "raw24",
    "raw19": "intact",
    "anchor19": "raw19",
}


def contrast(teacher, intact, before, after):
    if not (teacher | intact | before | after) <= set(range(72)):
        raise ValueError("Unknown pair")
    missed = teacher - after
    return [
        *change(before, after),
        len(teacher & before & after),
        *change(teacher & before, teacher & after),
        len(missed - intact),
        len(missed & intact),
    ]


def deployment(k, data):
    b = w.slots.j.b
    if k == "intact":
        info = b.o.checked(b.SOURCE)
        n = info["parameters"] - 3 * b.f.EXTRA * b.f.HIDDEN * b.f.N
    elif k == "fitted":
        info = w.slots.j.d.checked(w.slots.SIZES[24])
        n = info["parameters"]
        if w.q.s.f.t.path(w.q.r.BASE).stat().st_size != info["bytes"]:
            raise ValueError("Unmatched fit")
    else:
        info = data["plan"]
        n = info["parameters"]
    return f"{n:,}", f"{info['bytes']:,}"


def collect(panel, bench):
    for k in LABELS:
        if k in w.VARIANTS:
            if w.marker(panel, k).exists():
                yield k, w.checked(panel, k)
        else:
            role = {"teacher": "teacher", "intact": w.q.r.INTACT, "fitted": w.q.r.BASE}[
                k
            ]
            if bench.marker(role, w.BUDGET).exists():
                yield k, bench.checked(role, w.BUDGET)[0]


def report():
    scores, costs, pairs = [], [], []
    for panel, bench in w.PANELS.items():
        if (
            not bench.marker("teacher", w.BUDGET).exists()
            or not bench.marker(w.q.r.INTACT, w.BUDGET).exists()
        ):
            continue
        wins = {}
        for k, data in collect(panel, bench):
            solved = answers(bench.questions(), data["rows"])
            wins[k] = solved
            target = wins["teacher"]
            scores.append(
                row(
                    panel,
                    LABELS[k],
                    sum(q["correct"] for q in data["rows"]),
                    len(solved),
                    len(target & solved),
                    len(target - solved),
                    len(solved - target),
                )
            )
            if k == "teacher":
                continue
            calls = data["calls"]
            costs.append(
                row(
                    panel,
                    LABELS[k],
                    *deployment(k, data),
                    sum(x[1] == "limit" for _, batch in calls for x in batch),
                    sum(r["length"] for r in data["rows"]),
                    f"{sum(t for t, _ in calls):.1f}",
                    f"{sum(data['buffers'].values()):,.1f}",
                )
            )
            base = REFERENCE.get(k)
            if base in wins:
                pairs.append(
                    row(
                        panel,
                        LABELS[base],
                        LABELS[k],
                        *contrast(target, wins["intact"], wins[base], solved),
                    )
                )
    if not scores:
        return []
    lines = [
        "### How much of the reasoning gap came before the cut?",
        "",
        "Each [width comparison](ACTIVATIONS.md#how-much-of-the-long-answer-gap-predates-compression) replays the same 144 logic questions with a 768-token budget. A pair requires both exact replies after changing the rule. Each student uses the same final answer reserve. The teacher uses its native generation policy. Intact means the quantized student before channel removal. The four fits change down projections in the larger cut. Sorted repacks the same selected channels at each width. Changes in quantization can affect scores.",
        "",
        "| Panel | Model | Correct /144 | Pairs /72 | Teacher pairs kept | Missed | Student only |",
        "|---|---|---:|---:|---:|---:|---:|",
        *scores,
        "",
    ]
    if pairs:
        lines.extend(
            [
                "Gains and losses compare the two listed files on identical pairs. Shared counts teacher successes solved by both files. The final two columns divide the candidate’s misses on teacher successes according to whether the intact student missed them too or solved them. Net intervals resample twelve groups of names. Small counts limit sensitivity to damage.",
                "",
                "| Panel | Reference | Candidate | Gained | Lost | Net 95% interval | Shared | Teacher gains | Teacher losses | Net 95% interval | Already missed | Newly missed since intact |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *pairs,
                "",
            ]
        )
    return [
        *lines,
        "Parameters exclude zero padding. Bytes cover the deployed file. Limit counts questions that exhausted the allowance for working before the final answer. Seconds cover all batches on the GB10 after loading. Buffers sum model, attention cache and compute allocations reported by the server. Peak process memory can be higher.",
        "",
        "| Panel | Model | Parameters | Bytes | Limit /144 | Tokens | Seconds | Buffers MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]
