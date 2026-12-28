"""Distinguish learned evidence use from a constant first action or repeated request."""

from collections import Counter

import gate_trial as g
import state_tools as f
import trade_undo as u
from followups import row
from width_study import read

z, t = u.z, u.t


def decisions(cases, rows):
    bins = [0] * 7
    for q, r in zip(cases, rows, strict=True):
        if q["uid"] != r["uid"]:
            raise ValueError("Difference in action order")
        a = r["actions"]
        if not a:
            raise ValueError("No recorded action")
        bins[0] += 1
        if a[0][0] == "answer":
            bins[1] += 1
        if a[0][0] != "web":
            continue
        bins[2] += 1
        bins[3] += q["need"] != "web"
        bins[4] += q["need"] == "web" and a[0][1] == q["month"]
        bins[5] += len(a) > 1 and a[0][:2] == a[1][:2]
        bins[6] += len(a) == 3 and a[2][0] == "web"
    return bins


def opening_counts(rows):
    counts = Counter(r["actions"][0][0] for r in rows)
    if counts.keys() - {"answer", "web", "facts", "invalid", "cutoff"}:
        raise ValueError("Unknown opening action")
    return [counts[name] for name in ("facts", "invalid", "cutoff")]


def choices(n, teacher):
    table = []
    for label, bench, questions in (
        ("First", f, f.task.panel()),
        ("Independent", g, g.panel()),
    ):
        base = z.w.pg.base(n)
        proposed = z.keys(n, teacher)
        if not bench.marker(proposed[0], "direct").exists():
            continue
        field = "tools" if bench is f else "minimal"
        original = bench.checked(base, "direct")[0][field]
        reference = bench.checked("teacher", "direct")[0][field]
        for k in (base, *proposed, *(u.keys(teacher) if n == u.N else ())):
            path = bench.marker(k, "direct")
            if not path.exists():
                continue
            score, _ = bench.checked(k, "direct")
            rows = read(path)["data"]["rows"]
            strict, reading = (
                (len(score["tools"]), score["read"])
                if bench is f
                else (len(score["minimal"]), len(score["reading"]))
            )
            table.append(
                row(
                    teacher,
                    label,
                    t.FILES[k],
                    *decisions(questions, rows),
                    strict,
                    reading,
                    *opening_counts(rows),
                    len(score[field] & original),
                    len(score[field] & reference),
                    len(reference - score[field]),
                )
            )
    return table


def trace(teacher):
    if not u.marker(teacher).exists():
        return [], [], []
    book = u.verify(teacher, read(u.marker(teacher)), u.config(teacher))
    scan = book["scan"]
    effects = u.attribution(scan)
    picks = u.choose(scan)
    rows = []
    for j, (case, stats) in enumerate(zip(scan["moves"], effects, strict=True)):
        name = ("Strongest", "Quiet")[picks.index(j)] if j in picks else "–"
        rows.append(
            row(
                teacher,
                *case["swap"],
                name,
                *(
                    f"{v:+.3f}"
                    for v in (
                        stats[0],
                        stats[1],
                        stats[6],
                        stats[6] - stats[1],
                        stats[4],
                        stats[9],
                    )
                ),
            )
        )
    files = read(z.marker(u.N, teacher))["data"]["results"]
    out = []
    for k, item in {
        **book["ends"],
        **{a: q["actions"] for a, q in book["files"].items()},
    }.items():
        scores = (files[k] if k in files else book["files"][k])["physical"]
        out.append(
            row(
                teacher,
                t.FILES[k],
                *(f"{v:+.3f}" for v in u.metrics(item)[1:]),
                *(f"{z.average(s):.5f}" for s in scores),
            )
        )
    all_effects = u.metrics(u.diffs(scan["final"], scan["local"]))[0]
    alone = sum(e[1] for e in effects)
    return (
        rows,
        out,
        [
            row(
                teacher,
                len(effects),
                f"{all_effects:+.3f}",
                f"{alone:+.3f}",
                f"{all_effects - alone:+.3f}",
            )
        ],
    )


def report():
    table = []
    swaps = []
    scores = []
    joint = []
    for teacher in z.TEACHERS:
        for n in t.WIDTHS:
            table += choices(n, teacher)
        a, b, c = trace(teacher)
        swaps += a
        scores += b
        joint += c
    if not table:
        return []
    lines = [
        "### Which accepted exchange caused the unconditional web request?",
        "",
        "Each deployed model gets 24 tokens per turn. Answer and web count the first action. Premature counts a web request where the model should first ask the fact database or answer from the supplied evidence. Correct web requires both a need for the measurement now and a request for the right month. Repeated counts a second request for the identical month. Third web is an attempted call after the two lookups are spent. Search and reading count completed minimal tasks.",
        "",
        "Facts, invalid and cutoff count first actions. Kept counts completed searches shared with the starting cut. Kept 120B and missed 120B compare the same searches with the behavioral reference at this budget.",
        "",
        "| Teacher | Catalog | File | Cases | Answer | Web | Premature | Correct web | Repeated | Third web | Search | Reading | Facts | Invalid | Cutoff | Kept | Kept 120B | Missed 120B |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]
    if scores:
        lines += [
            "We [trace individual exchanges](ACTIVATIONS.md#which-accepted-exchange-caused-the-unconditional-web-request) on 24 training scenarios in three evidence states. Log odds favoring a web request are measured against the combined fact request and verdict tokens. The first score averages the forward introduction and reverse removal of an exchange on cases where a web request is inappropriate. Interaction subtracts the forward effect from the reverse effect. The last two columns use cases that actually require a web lookup. Blocks and layers count from zero.",
            "",
            "| Teacher | Layer | Removed | Restored | Choice | Mean | Alone | Reverse | Interaction | Needed alone | Needed reverse |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
            *swaps,
            "",
            "The combined effect on inappropriate first requests is compared with the sum of the individual effects.",
            "",
            "| Teacher | Exchanges | Combined | Sum alone | Difference |",
            "|---|---:|---:|---:|---:|",
            *joint,
            "",
            "For each reloaded file, compare log odds when all evidence is present, the card is missing or the available observation refers to another month. Gap subtracts complete from wrong month. Fit and check are the mean next-token divergences from the training teacher, using the original split.",
            "",
            "| Teacher | File | Complete | Missing card | Wrong month | Gap | Fit | Check |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *scores,
            "",
        ]
    return lines
