"""Teacher retention and matched tool choice after separating the tied copies."""

from statistics import mean

import verb_factor as f
from followups import row

s, t = f.s, f.t
transfer = s.r.vote.slots.transfer


def contrasts(questions, scores):
    """Compare only the card, measurement and reading states of each question."""
    groups = {}
    for q, v in zip(questions, scores, strict=True):
        name = (q["name"], q["above"])
        if q["condition"] in ("card", "measurement", "reading"):
            by = groups.setdefault(name, {})
            if q["condition"] in by:
                raise ValueError("Duplicate contrast")
            by[q["condition"]] = v
    if len(groups) != 24 or any(
        set(by) != {"card", "measurement", "reading"} for by in groups.values()
    ):
        raise ValueError("Incomplete contrast")
    results = []
    for by in groups.values():
        a, b, r = [by[k] for k in ("measurement", "card", "reading")]
        db, web = s.r.SELECT
        a_ok, b_ok = f.winner(a) == db, f.winner(b) == web
        quiet = f.winner(r) not in s.r.SELECT
        results.append(
            [
                a_ok,
                b_ok,
                quiet,
                a_ok and b_ok,
                a_ok and b_ok and quiet,
                (a[0] - a[1]) - (b[0] - b[1]),
                a[0] - a[2],
                b[1] - b[2],
                max(r[:2]) - r[2],
            ]
        )
    return [
        sum(v) if i < 5 else mean(v) for i, v in enumerate(zip(*results, strict=True))
    ]


def retention(panel, k, raw):
    if panel == "prior":
        return transfer.combined(raw)[::2]
    return raw[k]["minimal"], raw[k]["reading"]


def reference(panel):
    if panel == "prior":
        return {
            "first": s.c.g.t.checked("teacher", "direct", keep_reading=True)[0],
            "second": s.c.g.checked("teacher", "direct")[0],
        }
    return t.checked("teacher")[0]["teacher"]


def analyze(panel, label, scores, data, teacher):
    questions = f.panels(panel)
    trials = data["trials"]
    behavior, select, interactions = [], [], []
    offset = 0
    for k, qs in questions.items():
        name = "Previous" if panel == "prior" else t.LABELS[k]
        values = {}
        if any(q["condition"] == "card" for q in qs):
            for arm in ("0", "3", "4", "1"):
                results = contrasts(
                    qs, trials[arm]["scores"][offset : offset + len(qs)]
                )
                values[arm] = results[5]
                select.append(
                    row(
                        label,
                        name,
                        f.MODES[arm],
                        *results[:5],
                        *[f"{x:+.2f}" for x in results[5:]],
                    )
                )
            a, b, c, d = [values[arm] for arm in ("0", "3", "4", "1")]
            interactions.append(
                row(
                    label,
                    name,
                    *[f"{x:+.2f}" for x in (b - a, c - a, d - c, d - b, d - c - b + a)],
                )
            )
        offset += len(qs)
    if offset != f.SIZES[panel]:
        raise ValueError("Unexpected cases")
    groups = {}
    if panel == "prior":
        groups = {
            (key, q["name"], q["condition"], q["above"]): q["month"]
            for key, qs in questions.items()
            for q in qs
        }
    else:
        import season_report

        groups = season_report.groups(t.b.load())
    for k in [None] if panel == "prior" else t.LABELS:
        name = "Previous" if k is None else t.LABELS[k]
        want, reading = retention(panel, k, teacher)
        old, read = retention(panel, k, scores["0"])
        subset = ("first", "second") if k is None else (k,)
        for arm, desc in f.MODES.items():
            search, reads = retention(panel, k, scores[arm])
            first = 0
            for key in subset:
                first_steps = scores[arm][key]["first"]
                first += (
                    first_steps if isinstance(first_steps, int) else len(first_steps)
                )
            delta = transfer.compare_paths(want & search, want & old, groups)
            behavior.append(
                row(
                    label,
                    name,
                    desc,
                    first,
                    len(search),
                    len(want & search),
                    len(want - search),
                    delta[1],
                    delta[2],
                    delta[-1],
                    len(reads),
                    len(reading & reads),
                    len(reading - reads),
                    len((reads - read) & reading),
                    len((read - reads) & reading),
                )
            )
    return behavior, select, interactions


def report():
    behavior, select, interactions = [], [], []
    for panel in f.SIZES:
        if panel == "season" and not t.marker("teacher").exists():
            continue
        for n, label in ((24, "2.69B"), (19, "2.39B")):
            if not f.marker(n, panel).exists():
                continue
            scores, data = f.checked(n, panel)
            tables = analyze(panel, label, scores, data, reference(panel))
            for table, rows in zip(
                (behavior, select, interactions), tables, strict=True
            ):
                table.extend(rows)
    if not behavior:
        return []
    return [
        "### Which copy of the tool rows changes behavior?",
        "",
        "The [copy experiment](ACTIVATIONS.md#did-reading-the-tool-names-or-writing-them-change-the-decision) changes the prompt embedding, the output scores or both. Turn keeps the change through the first reply. Token restores the original after the first prediction, before the generated token enters the model. Later replies always use the original rows. Each opening contains each target token once. The runner compares every other opening logit bit for bit across output edits, verifies restoration and replays original and both-copy trajectories.",
        "",
        "Previous combines 192 searches and 48 readings. Familiar and Reworded use identical decisions on a different year with 120 searches and 24 readings each. Start requires the precise opening request. Gains and losses are relative to Original on 120B successes at 24 tokens per turn. The exploratory 95% interval for net teacher searches resamples twelve target months on Previous and six pairs on the new year.",
        "",
        "| Model | Records | Edit | Start | Searches | Kept | Missed | Gain | Loss | Interval | Reads | Kept | Missed | Gain | Loss |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        *behavior,
        "",
        "For each of 24 matched questions, change only which source is missing. Previous uses only its second catalog here because the first lacks a web-only condition. Quiet requires neither tool token when both sources are given. Both and Triple require the correct first tokens across the two searches and then all three states. They do not require complete answers. Turn and Token must have identical opening logits.",
        "",
        "Gap is the average database score minus web score when the database is needed, minus the same difference when the web is needed. A constant preference for a tool cancels. The last three columns compare the desired tool with the best other non-tool token, or the stronger tool with that alternative on readings. Positive reading margins indicate unwanted tool use.",
        "",
        "| Model | Records | Edit | Database | Web | Quiet | Both | Triple | Gap | Database margin | Web margin | Reading margin |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *select,
        "",
        "Effects on the gap in logit units. Interaction measures how much more the input edit changes the gap when the output edit is also present.",
        "",
        "| Model | Records | Input alone | Output alone | Input after output | Output after input | Interaction |",
        "|---|---|---:|---:|---:|---:|---:|",
        *interactions,
        "",
    ]
