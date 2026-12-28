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


def classify(rows):
    if not rows or len(rows) % 2:
        raise ValueError("Incomplete question panel")
    labels = {}
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        key = a["uid"].rsplit("-", 1)[0]
        if b["uid"].rsplit("-", 1)[0] != key or a["uid"] == b["uid"] or key in labels:
            raise ValueError("Changed question grouping")
        complete = all(v["done"] and v["pred"] for v in (a, b))
        same = complete and a["pred"].casefold() == b["pred"].casefold()
        count = sum(v["correct"] for v in (a, b))
        if count == 2 and (same or not complete):
            raise ValueError("Expected two distinct correct answers")
        labels[key] = (count, not complete, same)
    return labels


def changes(old, new):
    if old.keys() != new.keys():
        raise ValueError("Different problem sets")
    counts = [0] * 9
    blank = same = 0
    for key, (hits, missing, repeated) in new.items():
        before = old[key][0]
        counts[before * 3 + hits] += 1
        if before == 2 and hits < 2:
            blank += missing
            same += repeated
    return [*counts, blank, same]


def retention(arms):
    import writer_unaided as ua

    rows = []
    for panel, bench in ua.PANELS.items():
        if not bench.marker(arms[0]).exists():
            continue
        for k in arms:
            if not bench.marker(k).exists():
                continue
            data = read(bench.marker(k))
            checked = ua.summary(data, bench.spec(k), panel)
            result = classify(data["rows"])
            if {key for key, v in result.items() if v[0] == 2} != checked["pairs"]:
                raise ValueError("Wrong question pairing")
            if k == arms[0]:
                starting = result
            else:
                rows.append(
                    row(panel.capitalize(), f.t.FILES[k], *changes(starting, result))
                )
    return rows


def common_pairs(local, first, second, reference):
    kept = local & first & second
    lost = local - first - second
    gained = first & second - local
    return [
        len(local),
        len(local & first),
        len(local & second),
        len(kept),
        len(lost),
        len(lost & reference),
        len(gained),
        len(gained & reference),
    ]


def retained_in_both(width):
    import writer_unaided as ua

    arms = [
        f.z.w.pg.base(width),
        f.keys(width, "14B")[0],
        f.keys(width, "8B")[0],
    ]
    out = []
    for label, bench in ua.PANELS.items():
        if not all(bench.marker(k).exists() for k in arms):
            continue
        groups = [
            ua.unpack(ua.summary(read(bench.marker(k)), bench.spec(k), label))
            for k in arms
        ]
        ref = ua.unpack(ua.checked("teacher", label))
        for task in ref:
            if task == "Games":
                continue
            out.append(
                row(
                    f.t.WIDTHS[width],
                    label.capitalize(),
                    task,
                    *common_pairs(*(g[task] for g in groups), ref[task]),
                )
            )
    return out


def report():
    sizes, search, scores, commands, work, cost = [], [], [], [], [], []
    finishes = []
    retention_rows = []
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
            retention_rows.extend(retention([base, *ready]))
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
    if retention_rows:
        lines += [
            "### Did the edited file preserve the same reasoning pairs?",
            "",
            "Each unaided pair requires different answers. Columns show the number correct in the local file and then the edited file. For example, 2→1 counts fully solved pairs with only one answer remaining correct. The last two columns characterize lost pairs only. Missing includes any absent or unfinished reply. Same requires two nonempty replies with identical text after ignoring letter case.",
            "",
            "| Panel | Model | 0→0 | 0→1 | 0→2 | 1→0 | 1→1 | 1→2 | 2→0 | 2→1 | 2→2 | Missing | Same |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *retention_rows,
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
    shared = [line for width in f.t.WIDTHS for line in retained_in_both(width)]
    if shared:
        lines += [
            "### Which reasoning pairs survived both edits?",
            "",
            "The two full-command files start at the same local cut. Count the original pairs retained under each source of supervision and their intersection. Lost twice counts original successes that both edits lost. Gained twice counts previously unsolved pairs that both edits solved. Reference columns count how many of each were also solved by the 120B reference.",
            "",
            "| Width | Panel | Skill | Local | Kept 14B | Kept 8B | Kept both | Lost twice | Reference | Gained twice | Reference |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *shared,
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
