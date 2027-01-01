"""Identify premature stopping and transfer to decisions with evidence."""

import dense_three_bridge_report as br
import dense_three_finish_tools as tools
from dense_channel_report import table
from followups import row

f = tools.f
TITLE = "**Does a short-answer repair interrupt requests for evidence?**"


def milestones():
    for key in f.CUTS:
        yield tools.stage(key).marker(f.RESET)


def opening_comparison(base, changed):
    """Count a strict prefix only if the observed token sequence ends in EOS."""
    equal_first = same = early = broken = fixed = cut = 0
    for (a, kind), (b, now) in zip(base, changed, strict=True):
        equal_first += a[0] == b[0]
        same += a == b
        if (
            b[-1] == 2
            and len(b) - 1 < len(a) - int(a[-1] == 2)
            and a[: len(b) - 1] == b[:-1]
        ):
            early += 1
        valid = {"facts", "web", "answer"}
        broken += kind in valid and now not in valid
        fixed += kind not in valid and now in valid
        cut += now == "cutoff"
    return equal_first, same, early, broken, fixed, cut


def openings(doc, replies):
    out = []
    for label, bench in tools.depth.s.PANELS:
        n = len(bench.panel())
        out.extend(
            (tok, rec["actions"][0][0])
            for tok, rec in zip(replies[label][:n], doc[label]["rows"], strict=True)
        )
    if len(out) != 240:
        raise ValueError("Missing initial evidence turns")
    return out


def evidence(key):
    stage = tools.stage(key)
    if not stage.marker(f.RESET).is_file():
        return []
    stage.checked(f.RESET)
    goal = tools.depth.s.source.previous.mm.entry.dense_report.teacher()[1]
    comparisons = {"Original": stage.checked(f.ZERO)}
    comparisons.update((arm, stage.checked(arm)) for arm in (f.PLUS, f.TWICE))
    outcomes, rows, pairs, hits = {}, [], [], {}
    for name, (scores, seq, doc, sec, replies) in comparisons.items():
        hits[name] = [scores[u] & goal[u] for u in ("search", "reading")]
        values = [
            val
            for now, before in zip(hits[name], hits["Original"], strict=True)
            for val in (len(now), len(now - before), len(before - now))
        ]
        rows.append(row(name, *values, f"{sec:.2f}"))
        outcomes[name] = br.steps.stages(seq, doc, goal["search"], hits[name][0])
        turns = openings(doc, replies)
        if name == "Original":
            reference = turns
        pairs.append(row(name, *opening_comparison(reference, turns)))
    return [
        f"Independent evidence sessions for {key}. Original is the shortened model with the same adapter layout and a zero correction. Each turn has 24 tokens. Rollback reproduced all requests and replies. Search and reading count the teacher's 188 and 48 successes retained using the same fixed local sources.",
        "",
        *table("Edit/Search/Gained/Lost/Reading/Gained/Lost/Seconds", rows, 1),
        "Matched opening turns on all 240 tasks. First and Identical count the same first token and the entire same token sequence. Earlier stop requires a strict prefix of the original text tokens followed by the stop token. Broken and Fixed count losses and gains of parseable actions irrespective of correctness. Cutoff counts replies reaching the token limit without stopping.",
        "",
        *table("Edit/First/Identical/Earlier stop/Broken/Fixed/Cutoff", pairs, 1),
        *br.steps.report(outcomes, "Original"),
    ]


def report():
    lines = [line for key in f.CUTS for line in evidence(key)]
    if not lines:
        return []
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-a-short-answer-repair-interrupt-requests-for-evidence).",
        "",
        *lines,
    ]
