"""Report the measured two-row intervention and exact examples retained."""

from decimal import Decimal

import dense_operand_report as operand
import dense_rotation_trial as exp
import dense_station_report as station
from followups import row

fit, t = exp.fit, exp.t
START = "**Can two gate rows learn operand order without another prompt?**"


def change(before, after):
    return [len(before), len(after), len(after - before), len(before - after)]


def paired_breakdown(before, after):
    out = []
    for d in (before, after):
        if (
            d["solved"] != d["correct"] & d["cited"]
            or not (d["correct"] | d["cited"]) <= d["valid"]
        ):
            raise ValueError("Inconsistent reply counts")
    for a, b in ((before, after), (after, before)):
        improved = b["solved"] - a["solved"]
        changes = [
            len(improved & a["cited"]),
            len(improved & a["correct"]),
            len(improved & (a["valid"] - a["correct"] - a["cited"])),
            len(improved - a["valid"]),
        ]
        if sum(changes) != len(improved):
            raise ValueError("Overlapping causes")
        out.extend(changes)
    for key in ("solved", "quartets"):
        shifts = [
            len(v & after[key]) - len(v & before[key])
            for v in (set(range(i, i + 32)) for i in range(0, 384, 32))
        ]
        out.extend((sum(x > 0 for x in shifts), sum(x < 0 for x in shifts)))
    return out


def citations(questions, replies, scores):
    counts = [0, 0, 0, 0, 0]
    for i, (q, r) in enumerate(zip(questions, replies, strict=True)):
        if i - i % 4 not in scores["signs"]:
            continue
        if i not in scores["correct"]:
            raise ValueError("Incomplete verdict quartet")
        verdict, card, amt = r[0].split()
        x = Decimal(amt) * 10
        cutoff = q["value"] - q["step"]
        other = cutoff + (q["right"] if q["early"] else q["left"])
        if verdict != q["gold"] or len({q["value"], cutoff, other}) != 3:
            raise ValueError("Incorrect or ambiguous measurement")
        kind = (
            0
            if card != q["card"]
            else 1
            if x == cutoff
            else 2
            if x == other
            else 3
            if x != q["value"]
            else 4
        )
        if (kind == 4) != (i in scores["solved"]):
            raise ValueError("Unmatched replies")
        counts[kind] += 1
    if sum(counts) != 4 * len(scores["signs"]):
        raise ValueError("Wrong denominator")
    return counts


def matched_panel(name):
    test = exp.panel(name)
    hits = {}
    citation_rows = []
    rows, costs = [], []
    for key in (*test.ARMS, test.TEACHER):
        if not test.marker(key).is_file():
            continue
        _, data, scores = test.experiment().checked(key)
        for tag, d in data["trials"].items():
            if key == test.TEACHER:
                hits["120B " + tag] = scores[tag]
                buffers = "—"
            else:
                hits[key] = scores[t.FIRST]
                buffers = f"{sum(data['buffers'].values()):.2f}"
            if name != exp.DEPTH and (key == test.TEACHER or tag == t.FIRST):
                result = key if key != test.TEACHER else "120B " + tag
                values = citations(test.cases.cases(), d["rows"], hits[result])
                citation_rows.append(row(result, sum(values), *values))
            costs.append(row(key, tag, buffers, d["tokens"], f"{d['seconds']:.2f}"))
    if not any(k in hits and a != fit.BASE for k, (_, a) in test.ARMS.items()) and (
        name != exp.UNSEEN or not hits
    ):
        return []
    measures = (
        ("solved", "correct", "cited", "conflict")
        if name == exp.DEPTH
        else ("solved", "correct", "cited", "signs", "quartets", "both")
    )
    for key, d in hits.items():
        for metric in measures:
            after = d[metric]
            if key in test.ARMS:
                k, _ = test.ARMS[key]
                before = hits[k + "-" + fit.BASE][metric]
            else:
                before = after
            miss = [
                len(hits[q][metric] - after) if q in hits and key in test.ARMS else "—"
                for q in ("120B 24", "120B 768")
            ]
            rows.append(row(key, metric, *change(before, after), *miss))
    title = {
        exp.UNSEEN: "Unseen wording and twelve new stations",
        exp.PRIOR: "Exploratory repeat on the discovery questions",
        exp.DEPTH: "Original station retention",
    }[name]
    lines = [
        f"**{title}.** Compare each rule with the unchanged paired file. Missed counts teacher successes absent from the file at each budget. Correct counts correct verdicts in valid replies. Solved also requires both citations. Signs and Quartets require four correct verdicts and four complete replies respectively. Both requires success on both card months as well.",
        "",
        "| File | Measure | Before | After | Gained | Lost | Missed 24 | Missed 768 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if name != exp.DEPTH:
        lines.extend(
            [
                "| File | Reading first /192 | Cutoff first /192 | Both | Lost | Gained |",
                "|---|---:|---:|---:|---:|---:|",
                *(row(key, *operand.split(d["solved"])) for key, d in hits.items()),
                "",
            ]
        )
        lines.extend(
            [
                "On quartets with all verdicts correct, count the individual replies by citation. Check card errors first. Cutoff and Other report count the number given in place of the required reading.",
                "",
                "| File | Replies | Wrong card | Cutoff | Other report | Other number | Complete |",
                "|---|---:|---:|---:|---:|---:|---:|",
                *citation_rows,
                "",
            ]
        )
        changes = [
            row(k, *paired_breakdown(hits[layout + "-" + fit.BASE], hits[k]))
            for k, (layout, arm) in test.ARMS.items()
            if arm != fit.BASE and k in hits
        ]
        if changes:
            lines.extend(
                [
                    "Partition each gain by what was wrong in the paired file, and each loss by what became wrong in the edited file. V means the verdict alone, C the citation alone, VC both and Invalid a failed submission. The final columns count stations with a net gain or loss out of twelve. A station with different successes and unchanged totals counts as a tie.",
                    "",
                    "| File | Gained V | Gained C | Gained VC | Gained invalid | Lost V | Lost C | Lost VC | Lost invalid | Replies better | Replies worse | Quartets better | Quartets worse |",
                    "|---|" + "---:|" * 12,
                    *changes,
                    "",
                ]
            )
    return [
        *lines,
        "| File | Order or budget | Buffers MiB | Tokens | Seconds |",
        "|---|---|---:|---:|---:|",
        *costs,
        "",
    ]


def earlier():
    rows, controls = [], []
    for k in fit.FILES:
        study = exp.stage(k)
        for panel in t.PANELS:
            for arm in fit.ARMS:
                if not study.marker(k, arm, panel).is_file():
                    continue
                before = exp.original.stage(k).checked(k, fit.donor.PRODUCT, panel)[2]
                prior = station.requests.scores(panel, before)
                current = station.requests.scores(
                    panel, study.checked(k, arm, panel)[2]
                )
                for task, (solved, _) in current.items():
                    rows.append(row(k, arm, task, *change(prior[task][0], solved)))
            controls.extend(
                v.replace("after the tool correction", "after changing two gate rows")
                for v in station.requests.runs(panel, study)
            )
    if not rows:
        return []
    return [
        "Earlier successes compared to the 120B paired product. The additional control tables compare with Joint.",
        "",
        "| File | Rule | Task | Before | After | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|",
        *rows,
        "",
        *controls,
    ]


def report():
    fits = []
    for k in fit.FILES:
        if not fit.marker(k).is_file():
            continue
        doc = fit.checked(k)
        for arm, q in doc["edits"].items():
            fits.append(
                row(
                    k,
                    arm,
                    q["parameters"],
                    q["bytes"],
                    q["agree"],
                    q["same"],
                    f"{q['mean']:.6f}",
                    f"{q['guard']:.6f}",
                )
            )
    if not fits:
        return []
    return [
        START
        + " [Transfer the contrast between two gates](ACTIVATIONS.md#can-two-gate-rows-acquire-operand-order-from-equivalent-questions) on a separate set of twelve fitting stations. Align uses equivalent meaning. Word uses the same relation word. Round repeats quantization. Restore reloads the original paired model. Only two gate rows change. Fit agreement compares reversed questions with their ordinary equivalents. Preserved counts unchanged directions on ordinary training questions. Mean and Earlier are maximum changes in mean gate input on the entire fitting set and gate contrast on protected histories.",
        "",
        "| File | Rule | Parameters | Bytes | Fit agreement /192 | Preserved /192 | Mean | Earlier |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *fits,
        "",
        *(line for name in exp.PANELS for line in matched_panel(name)),
        *earlier(),
    ]
