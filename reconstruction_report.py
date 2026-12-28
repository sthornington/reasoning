"""Distinguish selecting survivors from changing their weights on identical teacher wins."""

import deletion_cost as d
import exchange_answers as e
import fresh_rank
import paired_stream as pairs
import puzzle_errors
import writer_unaided as ua
from followups import row
from fresh_rank import names
from width_study import read


def small(k):
    count, wins = e.checked(k)
    grouped = {}
    for i, (case, v) in enumerate(zip(e.cases()[::2], wins, strict=True)):
        values = grouped.setdefault(case.domain, set())
        if v:
            values.add(i)
    return {
        "answers": count,
        "pairs": set().union(*grouped.values()),
        "groups": grouped,
    }


def matched(reference, models):
    target = reference["pairs"]
    groups = {k: v for k, v in reference["groups"].items() if v}
    if (
        not target
        or set().union(*groups.values()) != target
        or sum(map(len, groups.values())) != len(target)
    ):
        raise ValueError("Inconsistent teacher breakdown")
    results = {label: item["pairs"] & target for label, item in models.items()}
    return groups, results


def comparison(groups, before, after):
    low, high = pairs.gain_interval(groups, before, after)
    return [
        len(before),
        len(after),
        len(before & after),
        len(after - before),
        len(before - after),
        len(after) - len(before),
        f"{low:+d} to {high:+d}",
    ]


def interaction(groups, block_raw, block_fit, single_raw, single_fit):
    """Keep all four outcomes of a question together when resampling."""
    changes = {
        i: (int(i in single_fit) - int(i in block_fit))
        - (int(i in single_raw) - int(i in block_raw))
        for i in block_raw | block_fit | single_raw | single_fit
    }
    low, high = pairs.interval(pairs.contrast_distribution(groups, changes))
    return [
        len(single_raw) - len(block_raw),
        len(single_fit) - len(block_fit),
        len(block_fit) - len(block_raw),
        len(single_fit) - len(single_raw),
        sum(changes.values()),
        f"{low:+d} to {high:+d}",
    ]


def contrasts(groups, results):
    for a, b in (
        ("Intact", "Individual fit"),
        ("Block cut", "Individual fit"),
        ("Earlier block fit", "Individual fit"),
        ("Block repack", "Individual repack"),
        ("Matched block fit", "Individual fit"),
        ("Block repack", "Matched block fit"),
        ("Individual repack", "Individual fit"),
        ("Block cut", "Block repack"),
    ):
        if a in results and b in results:
            yield a, b, *comparison(groups, results[a], results[b])


def get(bench, panel, k):
    if panel == "premise":
        return small(k)
    if panel == "fresh":
        return bench.checked(k)
    return ua.summary(read(bench.marker(k)), bench.spec(k), panel)


def report():
    sizes, comparisons, effects, details = [], [], [], []
    costs, rules = [], []
    panel_names = {
        "premise": "Premise",
        "main": "Main",
        "repeat": "Repeat",
        "fresh": "Fresh",
    }
    for panel, bench in {"premise": e, **ua.PANELS, "fresh": fresh_rank}.items():
        if not bench.marker("teacher").exists():
            continue
        if panel != "premise":
            questions = e.live.fresh() if panel == "main" else bench.panel()[0]
            ref = get(bench, panel, "teacher")
            for name, k in {"120B teacher": "teacher", **names(24)}.items():
                if bench.marker(k).exists():
                    if k != "teacher":
                        get(bench, panel, k)
                    rules.append(
                        puzzle_errors.results(
                            panel_names[panel],
                            name,
                            questions,
                            read(bench.marker(k))["rows"],
                            ref["pairs"],
                        )
                    )
        for n, label in d.t.WIDTHS.items():
            selected = names(n)
            if not bench.marker(selected["Individual fit"]).exists():
                continue
            ref = get(bench, panel, "teacher")
            models = {
                name: get(bench, panel, k)
                for name, k in selected.items()
                if bench.marker(k).exists()
            }
            groups, results = matched(ref, models)
            title = panel_names[panel]
            if panel == "fresh":
                for name, item in {"120B teacher": ref, **models}.items():
                    costs.append(
                        row(
                            label,
                            title,
                            name,
                            f"{item['tokens']:,}",
                            f"{item['seconds']:,.1f}",
                            f"{item['buffers']:,.1f}"
                            if name != "120B teacher"
                            else "–",
                        )
                    )
            for name, item in models.items():
                wins = results[name]
                game = "wins" in ref
                sizes.append(
                    row(
                        label,
                        title,
                        name,
                        item["answers"],
                        len(item["pairs"]),
                        len(ref["pairs"]),
                        len(wins),
                        len(ref["pairs"] - wins),
                        len(item["pairs"] - wins),
                        len(item["wins"]) if game else "–",
                        len(ref["wins"]) if game else "–",
                        len(item["wins"] & ref["wins"]) if game else "–",
                    )
                )
            for values in contrasts(groups, results):
                comparisons.append(row(label, title, *values))
            keys = (
                "Block repack",
                "Matched block fit",
                "Individual repack",
                "Individual fit",
            )
            if all(k in results for k in keys):
                effects.append(
                    row(label, title, *interaction(groups, *(results[k] for k in keys)))
                )
            if "Block cut" in results and "Intact" in results:
                intact, base, after = [
                    results[k] for k in ("Intact", "Block cut", "Individual fit")
                ]
                for skill, subset in ref["groups"].items():
                    details.append(
                        row(
                            label,
                            title,
                            skill,
                            len(subset),
                            len(subset & intact),
                            len(subset & base),
                            len(subset & after),
                            len(subset - after),
                            len((after - base) & subset),
                            len((base - after) & subset),
                        )
                    )
    if not sizes:
        return []
    output = [
        "### How much did channel selection and refitting each contribute?",
        "",
        "The [two by two test](ACTIVATIONS.md#how-much-did-channel-selection-and-refitting-each-contribute) holds channel indices fixed within each selection when the output fit changes. The repacks encode the original surviving weights. The matched fits use identical damping and rounding. The earlier block fit differs in both details and serves as a preliminary comparison. The block cut preserves the original packed codes. Intact is the 3.22B parent for every target width.",
        "",
        "The development panels are Premise with 32 pairs, Main with 112 pairs and 24 games, and Repeat with 56 pairs and 12 games. The [fresh test](ACTIVATIONS.md#will-the-channel-selection-advantage-repeat-on-new-questions) uses 56 new pairs and 12 games. Each question and game turn permits 768 tokens. Kept counts pairs solved by both the teacher and the student. Other counts student successes on teacher misses. Games require a correct legal final answer.",
        "",
        "| Width | Panel | File | Singles | Pairs | Teacher | Kept | Missed | Other | Games | Teacher games | Games kept |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *sizes,
        "",
        "From here on only the teacher's complete reasoning successes count. The gain and loss columns compare the second file with the first on the same questions. The descriptive 95% intervals resample complete pairs within skill.",
        "",
        "| Width | Panel | First | Second | First kept | Second kept | Both | Gained | Lost | Net | 95% interval |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *comparisons,
        "",
        "The per-skill breakdown compares the individual fit with the original block cut. Missed counts teacher successes absent from the individual fit.",
        "",
        "| Width | Panel | Skill | Teacher | Intact | Block cut | Individual fit | Missed | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *details,
        "",
    ]
    if effects:
        output += [
            "Selection effects subtract block from individual at a fixed fit setting. Fit effects subtract the repack from the fitted file at a fixed selection. The interaction is the difference between the selection effects, fitted minus repacked. Its interval keeps the four observations of each pair together.",
            "",
            "| Width | Panel | Selection, repacked | Selection, fitted | Fit, block | Fit, individual | Interaction | 95% interval |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *effects,
            "",
        ]
    if costs:
        output += [
            "Question tokens exclude games. Elapsed generation time includes all game moves. The 120B server uses a different runtime. Its memory figures are omitted because the client cannot measure server allocations.",
            "",
            "| Width | Panel | File | Question tokens | Batched seconds | Reported buffers (MiB) |",
            "|---|---|---|---:|---:|---:|",
            *costs,
            "",
        ]
    return output + puzzle_errors.report(rules)
