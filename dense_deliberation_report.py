"""Aggregate only verified, independently generated outcomes."""

import dense_card_report as card
import dense_deliberation_teacher as q
import dense_deliberation_tokens as probe
import dense_deliberation_trial as t
from followups import row

f, d = t.fit, t.d


def fits():
    rows = []
    for k in d.FILES:
        if not f.marker(k).exists():
            continue
        data = f.checked(k)
        for arm in f.CHANGED:
            item = data["files"][arm]
            n, rmse, guard, change = item["estimate"]
            rows.append(
                row(
                    k,
                    arm,
                    data["changed"],
                    n,
                    f"{rmse:.4f}",
                    f"{guard:.5f}",
                    f"{change:.5f}",
                    f"{data['ratio']:.3f}",
                    item["parameters"],
                    item["bytes"],
                )
            )
    if not rows:
        return []
    return [
        "**Distilling the teacher's verdict.** The [fit](ACTIVATIONS.md#can-the-deliberating-teacher-change-a-compact-models-short-verdict-without-adding-parameters) uses 160 comparisons and protects 96 tool histories. Long and short use the same teacher at 768 and 24 tokens. Disagreements count different verdicts in the training set. The long teacher agrees with all exact labels. Shuffle permutes long labels within each exhibit and question direction. These three fits use the existing four output columns. Free writes in an independent direction. Pad is the same larger adapter with a zero write.",
        "",
        "These estimates hold the last normalization scale fixed and consider only YES and NO. Binary counts agreement with the long teacher on 160 fitting examples. Error is the root mean squared distance to the signed target margin of three. Guard is the maximum absolute change in margin on protected histories. Change measures the root mean squared residual perturbation in normalized units. The length ratio compares constrained and unrestricted writes for a unit margin change.",
        "",
        "| File | Rule | Disagreements | Binary | Error | Guard | Change | Length ratio | Parameters | Bytes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def compare(gold, before, current):
    return (
        len(gold),
        len(gold & current),
        len(gold - current),
        len((gold & current) - before),
        len((gold & before) - current),
    )


def boundary():
    if not t.b.marker(t.b.TEACHER).is_file():
        return []
    _, ref, teacher = t.b.checked(t.b.TEACHER)
    totals, costs, rows = [], [], []

    def record(k, arm, result, run):
        for label, train in (("Fit", True), ("Check", False)):

            def take(items, train=train):
                return {v for v in items if (v[0] < 8) == train}

            trials = run["rows"][: d.TRAIN] if train else run["rows"][d.TRAIN :]
            groups = take(result["groups"])
            totals.append(
                row(
                    k,
                    arm,
                    label,
                    len(trials),
                    sum(not v[-1] for v in trials),
                    len(take(result["solved"])),
                    len(take(result["grounded"])),
                    len(groups),
                )
            )
            if k == "120B":
                continue
            for comparison in (
                (f.BASE, f.PAD) if arm == f.FREE and f.PAD in seen else (f.BASE,)
            ):
                for limit, reference in teacher.items():
                    for unit, key in (("Groups", "groups"), ("Answers", "solved")):
                        rows.append(
                            row(
                                k,
                                arm,
                                label,
                                comparison,
                                unit,
                                limit,
                                *compare(
                                    take(reference[key]),
                                    take(seen[comparison][key]),
                                    take(result[key]),
                                ),
                            )
                        )

    for limit, result in teacher.items():
        record("120B", limit, result, ref["trials"][limit])
    for k in d.FILES:
        seen = {}
        for arm in (f.BASE, *f.FIXED, f.PAD, f.FREE, f.RESET):
            if not t.marker(k, arm, t.BOUND).is_file():
                continue
            cfg, data, scores = t.checked(k, arm, t.BOUND)
            seen[arm] = scores["boundary"]
            record(k, arm, seen[arm], data["trials"][t.FIRST])
            costs.extend(expense(k, arm, cfg, data, t.BOUND))
    if not rows:
        return []
    return [
        "**Complete responses after reload.** Count an answer only with the right verdict, card and value. A complete group requires both question directions and both unrelated readings. Fit covers eight names and 40 groups. Check covers four other names and 20 groups from this previously reported panel. Limit counts replies that exhausted the budget. Each student has 24 tokens. All replies must repeat with the request order reversed. Reset must reproduce the original.",
        "",
        "| File | Rule | Split | Questions | Limit | Correct | Cited | Groups |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "Kept and missed refer to the teacher's successes at the indicated budget. Gains and losses count changes on that same subset versus the stated control.",
        "",
        "| File | Rule | Split | Control | Unit | Teacher cap | Teacher solved | Kept | Missed | Gained | Lost |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *cost_table(costs),
    ]


def expense(k, arm, cfg, data, panel):
    rows = []
    for order in t.e.ORDERS:
        if panel == t.BOUND:
            records = [data["trials"][order]]
        else:
            cat = data["catalog"]["runs"][t.e.STATIC][order]["data"]
            records = [
                data["runs"][order],
                data["cold"][order],
                cat["first"],
                cat["second"],
            ]
        rows.append(
            row(
                panel,
                k,
                arm,
                order,
                cfg["parameters"],
                cfg["bytes"],
                f"{sum(data['buffers'].values()):.2f}",
                sum(v["tokens"] for v in records),
                f"{sum(v['seconds'] for v in records):.2f}",
            )
        )
    return rows


def cost_table(rows):
    if not rows:
        return []
    return [
        "Buffer allocation includes the model, adapter, KV cache and compute buffers. Elapsed seconds sum prompt and generation time within one order. They exclude file loading and external tool execution.",
        "",
        "| Panel | File | Rule | Order | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def tokens():
    rows = []
    for k in d.FILES:
        seen = {}
        for arm in probe.ARMS:
            if not probe.marker(k, arm).exists():
                continue
            results = probe.checked(k, arm)
            seen[arm] = results
            for label, (binary, valid, correct) in results.items():
                first = label in ("fit", "check")
                n = (
                    160
                    if label.startswith("fit")
                    else 80
                    if label.startswith("check")
                    else 96
                )
                for ref in (
                    (f.BASE, f.PAD) if arm == f.FREE and f.PAD in seen else (f.BASE,)
                ):
                    before = seen[ref][label][-1]
                    rows.append(
                        row(
                            k,
                            arm,
                            label,
                            n,
                            len(binary) if first else "–",
                            len(valid) if first else "–",
                            len(correct),
                            ref,
                            len(correct - before),
                            len(before - correct),
                        )
                    )
    if not rows:
        return []
    return [
        "**Where does the short answer break?** The [token audit](ACTIVATIONS.md#where-does-the-short-answer-break) measures the actual file. Binary uses only the two verdict logits. Valid requires either verdict to win against every token. Correct requires the expected token to win. Suffix tests one position after the correct beginning of each answer, including stop. Protected and other measure first actions on separate tool training histories. Gains and losses refer to correct next tokens.",
        "",
        "| File | Rule | Prompt | Cases | Binary | Valid | Correct | Control | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|",
        *rows,
        "",
    ]


def transfer():
    from dense_report import teacher

    results, overlap, costs = [], [], []
    ref = {}
    for cap in q.LIMITS:
        for key in q.SETS:
            if not q.marker(key, cap).is_file():
                continue
            data, counts = q.checked(key, cap)
            ref[key, cap] = counts[-1]
            results.append(
                row(
                    "120B",
                    cap,
                    key,
                    len(data["rows"]),
                    len(counts[0]),
                    len(counts[1]),
                    len(counts[-1]),
                    data["tokens"],
                    f"{data['seconds']:.2f}",
                )
            )
    if not results:
        return []
    if q.DONE.is_file():
        for cap, values in zip(q.LIMITS, teacher(), strict=True):
            for key in ("search", "reading"):
                ref[key, cap] = card.pairs(values[key])
        for k in d.FILES:
            seen = {}
            for arm in (f.BASE, *f.FIXED, f.PAD, f.FREE, f.RESET):
                if not t.marker(k, arm, t.TRANSFER).is_file():
                    continue
                cfg, data, scores = t.checked(k, arm, t.TRANSFER)
                costs.extend(expense(k, arm, cfg, data, t.TRANSFER))
                for key, n in (
                    ("cold", 240),
                    ("month", 384),
                    ("search", 192),
                    ("reading", 48),
                ):
                    if key in ("cold", "month"):
                        counts = scores[key]
                        hits, cited, groups = counts[0], len(counts[1]), counts[-1]
                    else:
                        hits, cited, groups = scores[key], "–", card.pairs(scores[key])
                    seen[arm, key] = groups
                    results.append(
                        row(k, arm, key, n, len(hits), cited, len(groups), "–", "–")
                    )
                    for control in (
                        (f.BASE, f.PAD)
                        if arm == f.FREE and (f.PAD, key) in seen
                        else (f.BASE,)
                    ):
                        for cap in q.LIMITS:
                            overlap.append(
                                row(
                                    k,
                                    arm,
                                    key,
                                    control,
                                    cap,
                                    *compare(ref[key, cap], seen[control, key], groups),
                                )
                            )
    return [
        "**Changing the measurement and wording.** The [temperature test](ACTIVATIONS.md#does-teacher-supervision-survive-a-new-measurement-and-a-changed-question) has 60 groups of four. Month uses 48 groups of eight on the third set of names. Search and reading use pairs of opposite questions. Only search requires autonomous calls. Teacher costs here cover each new panel. The student costs below combine all four panels.",
        "",
        "| File | Rule | Task | Cases | Correct | Cited | Groups | Tokens | Seconds |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
        *(
            [
                "| File | Rule | Task | Control | Teacher cap | Teacher groups | Kept | Missed | Gained | Lost |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
                *overlap,
                "",
            ]
            if overlap
            else []
        ),
        *cost_table(costs),
    ]


def report():
    return [*fits(), *boundary(), *tokens(), *transfer()]
