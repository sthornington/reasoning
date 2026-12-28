"""Compare fixed-width gradient and random command fits on reloaded models."""

import argument_fit as f
import month_progress as deployed
import trade_overlap as overlap
from followups import row
from width_study import read


def actions(result, start):
    f.a.parts(result)
    f.a.parts(start)
    data = result["actions"]
    clean = {i for i, v in enumerate(data[2::4]) if v[5]}
    prior = {i for i, v in enumerate(start["actions"][2::4]) if v[5]}
    wrong = data[3::4]
    return [
        sum(v[2] for v in data),
        *(sum(v[3] for v in data[i::4]) for i in range(4)),
        sum(all(v[3] for v in data[i : i + 4]) for i in range(0, len(data), 4)),
        len(clean),
        len(prior - clean),
        sum(v[5] for v in wrong),
        sum(v[6] for v in wrong),
    ]


def count(initial, final):
    return sum(len(set(a) - set(b)) for a, b in zip(initial, final, strict=True))


def outcomes(cases, records, score, catalog, state):
    from collections import Counter

    counts = Counter()
    for q, rec in zip(cases, records, strict=True):
        if q["uid"] != rec["uid"]:
            raise ValueError("Reordered requests")
        item = q["name"], q["condition"], q["above"]
        if item[1] != state or item not in score["first"]:
            continue
        counts[item[2], "first"] += 1
        kind, value, _ = rec["actions"][1]
        if item in score["minimal"]:
            counts[item[2], "done"] += 1
        elif kind in ("web", "facts"):
            counts["again"] += 1
        elif kind == "answer":
            _, card, reading = value.split()
            same = (
                card == q["card"] and float(reading) == catalog[q["month"]]["magnitude"]
            )
            counts["verdict" if same else "source"] += 1
        else:
            counts["other"] += 1
    return [
        *(counts[side, step] for side in (True, False) for step in ("first", "done")),
        *(counts[k] for k in ("again", "verdict", "source", "other")),
        sum(tag == state for _, tag in score["pairs"]),
    ]


def completion(arms):
    import gate_trial as g

    rows = []
    cat = read(g.h.x.h.SNAPSHOT)
    for mode, limit in g.t.MODE.items():
        if not any(g.marker(k, mode).exists() for k in arms[1:]):
            continue
        for k in ("teacher", *arms):
            if not g.marker(k, mode).exists():
                continue
            stats, _ = g.checked(k, mode)
            records = read(g.marker(k, mode))["data"]["rows"]
            for state in ("card", "mismatch"):
                rows.append(
                    row(
                        limit,
                        g.FILES[k],
                        state,
                        *outcomes(g.panel(), records, stats, cat, state),
                    )
                )
    return rows


def report():
    sizes, search, scores, commands, work, cost = [], [], [], [], [], []
    finishes = []
    for width in f.t.WIDTHS:
        base = f.z.w.pg.base(width)
        ready = []
        for teacher in f.GUIDES:
            file = f.marker(width, teacher)
            if not file.is_file():
                continue
            cfg = f.config(width, teacher)
            doc = read(file)
            records = f.verify(width, teacher, doc, cfg)
            for i, group in enumerate(doc["data"]["history"], 1):
                for key, target in zip(f.keys(width, teacher), group, strict=True):
                    search.append(
                        row(
                            f.t.FILES[key],
                            i,
                            *(f"{x:.4f}" for x in target["values"]),
                            target["chosen"],
                        )
                    )
            ready.extend(f.keys(width, teacher))
            for key in (base, *f.keys(width, teacher)):
                rec = records[key]
                if key != base or len(ready) == 2:
                    sizes.append(
                        row(
                            f.t.FILES[key],
                            f"{cfg['parameters']:,}",
                            f"{cfg['bytes']:,}",
                            count(records[base]["drop"], rec["drop"]),
                        )
                    )
                training, check = rec["physical"]
                scores.append(
                    row(
                        teacher,
                        f.t.FILES[key],
                        *(
                            f"{x:.4f}"
                            for x in (
                                f.a.objective(rec["masked"]),
                                f.a.objective(training),
                                f.a.objective(check),
                                *f.a.parts(check),
                            )
                        ),
                    )
                )
                if key != base or len(ready) == 2:
                    commands.append(
                        row(
                            f.t.FILES[key],
                            *actions(check, records[base]["physical"][1]),
                        )
                    )
        if ready:
            table, times = deployed.comparisons(base, [base, *ready])
            work.extend(table)
            cost.extend(times)
            finishes.extend(completion([base, *ready]))
    if not scores:
        return []
    lines = [
        "### Does training the request argument protect the decision after cutting?",
        "",
        "The [block search](ACTIVATIONS.md#does-training-the-request-argument-protect-the-decision-after-cutting) exchanges groups of 256 channels at fixed width. Controls search random pairs in the same nominated layers. Each file is physically sliced, exported and reloaded. Net counts groups restored relative to the local cut.",
        "",
        "| File | Parameters | Bytes | Net |",
        "|---|---:|---:|---:|",
        *sizes,
        "",
        "Lower scores are better. Mask uses the original width with binary gates. Train and check use the reloaded file. Each loss is the mean of four components. The last four columns show these components on the check fold. KL compares next-token distributions to the reasoning teacher. Start and rest split the command at its first token. Month measures the cost at the first different digit on both web states.",
        "",
        "| Teacher | File | Mask | Train | Check | Reason KL | Start | Rest | Month |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *scores,
        "",
        "The check fold contains twelve comparisons on six other training exhibits. Predictions receive the correct preceding tokens. A complete sequence must win at every position including termination. All requires all four sequences. The final four columns count only the decisive digit of the requested month, clean losses against the local cut, correct choices with the distractor present and copies of that distractor.",
        "",
        "| File | Starts /48 | Read /12 | Facts /12 | Clean web /12 | Wrong supplied /12 | All /12 | Clean digit /12 | Lost | Distracted digit /12 | Copied /12 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *commands,
        "",
        "Each step tests three candidate counts on the training fold. The final column gives the number accepted. Zero keeps the starting set for that step.",
        "",
        "| File | Step | Before | One | Four | Eight | Accepted |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *search,
        "",
    ]
    if work:
        lines += [
            "These tests require autonomous generation. Tool tasks use the independent catalog. The [request breakdown](reports/cognition.md#does-an-irrelevant-observation-change-the-month-requested) distinguishes copied months from other errors. Kept and missed compare the student with the 120B reference at the same budget. Gained and lost compare retained reference successes with the local cut. All lost includes any local success lost.",
            "",
            "| Panel | Model | Task | Reference | Solved | Kept | Missed | Gained | Lost | All lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *work,
            "",
            "Runtime buffers and total batched inference time on the local GB10.",
            "",
            "| Panel | File | MiB | Seconds |",
            "|---|---|---:|---:|",
            *cost,
            "",
        ]
    if finishes:
        lines += [
            "### What happens after a correct first web request?",
            "",
            "The [direction check](ACTIVATIONS.md#what-happens-after-a-correct-first-web-request) separates clean trials (card) from those with a distractor (mismatch). Each direction has twelve trials. First requires a correct request. Done also requires the right verdict and both source values. The four failure columns classify the next action after a correct request. Again means another tool call, verdict means only the decision was wrong, source means at least one supporting value was wrong and other covers malformed or unfinished replies. Both requires two completed searches on the same exhibit.",
            "",
            "| Tokens | Model | State | At least first | Done | Less than first | Done | Again | Verdict | Source | Other | Both /12 |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *finishes,
            "",
        ]
    offers, final, repeat = overlap.compare_searches(f, f.GUIDES, arguments=True)
    if final:
        lines += [
            "### Do full-command edits repeat across reasoning teachers?",
            "",
            "The two searches start at the same cut. Only the reasoning teacher changes. Both searches use the same verified tool commands, so overlap can come from their shared training signal. Compare the first eight proposals and the final files. Expected counts assume uniform independent choices of groups within the same layers.",
            "",
            "| Width | Shared layers | Same removal | Same restoration | Full match | Expected |",
            "|---|---:|---:|---:|---:|---:|",
            *offers,
            "",
            "| Width | Net 14B | Net 8B | Shared removals | Expected | Shared restorations | Expected |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *final,
            "",
        ]
    if repeat:
        lines += [
            "A gain or loss must occur on the very same 120B success in both searches. Compare to the starting cut and to each search's own random control. Opposite indicates different directions versus the controls. Card and mismatch count correct first requests without and with a distracting measurement.",
            "",
            "| Width | Panel | Task | Reference | Local kept | Gained vs local | Lost vs local | Gained vs controls | Lost vs controls | Opposite |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *repeat,
            "",
        ]
    return lines
