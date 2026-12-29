"""Measure tool recovery, protected logic and drift for both signed controls."""

from functools import cache

import rule_bridge_report as transfer
import rule_compose_trial as trial
import rule_opening_report as opening
from followups import row

gate, mix, g = trial.gate, trial.mix, trial.general


def compare(n, base, current, teacher=None, search=None):
    union = base | current
    if teacher is not None:
        union |= teacher
    if search is not None:
        union |= search
    if len(union) > n:
        raise ValueError("Unmatched cases")
    results = [n, len(base), len(current), len(current - base), len(base - current)]
    if search is None:
        results.extend(["–", "–"])
    else:
        missing = search - base
        results.extend([len(missing), len(missing & current)])
    if teacher is None:
        return [*results, "–", "–", "–"]
    return [
        *results,
        len(teacher & current),
        len(teacher - current),
        len((teacher & base) - current),
    ]


def paired(choices):
    if any(type(direction) is not bool for _, _, direction in choices):
        raise ValueError("Expected both directions of the inequality")
    return {
        (name, case)
        for name, case, direction in choices
        if direction and (name, case, False) in choices
    }


@mix.source_snapshot()
def report():
    checked = cache(trial.checked)
    prefix = opening.report(checked)
    if not gate.DONE.exists():
        return prefix
    data = gate.checked()
    info = gate.read(mix.DONE)["config"]
    effects, costs, responses = [], [], []
    for key in gate.PANELS:
        scores = data["scores"][key]
        values = [scores[mix.BOTH][0], *(v for k in gate.METHODS for v in scores[k])]
        responses.append(row(key, *(f"{v:.5g}" for v in values)))
    tools = [k for k in trial.STUDIES if trial.marker(k, "tools").exists()]
    if tools:
        target = g.categories("direct", g.teacher("direct"))
        search = g.categories("direct", g.c.checked(mix.e.COMMON, "direct")[0])
        for k in (mix.BOTH, *tools):
            scores, doc = checked(k, "tools")
            now = g.categories("direct", scores)
            elapsed = sum(doc[p]["seconds"] for p in ("first", "second"))
            costs.append(
                row(
                    "Tools", k, f"{elapsed:.2f}", f"{sum(doc['buffers'].values()):,.2f}"
                )
            )
            if k == mix.BOTH:
                base = now
                continue
            for key, (n, teacher) in target.items():
                effects.append(
                    row(
                        key,
                        k,
                        *compare(n, base[key][1], now[key][1], teacher, search[key][1]),
                    )
                )
                effects.append(
                    row(
                        key + " pairs",
                        k,
                        *compare(
                            n // 2,
                            *(
                                paired(choice)
                                for choice in (
                                    base[key][1],
                                    now[key][1],
                                    teacher,
                                    search[key][1],
                                )
                            ),
                        ),
                    )
                )
    logic = [k for k in trial.STUDIES if trial.marker(k, "logic").exists()]
    if logic:
        for k in (mix.BOTH, *logic):
            doc = checked(k, "logic")
            arm = doc["modes"]["00"]
            costs.append(
                row(
                    "Logic and controls",
                    k,
                    f"{arm['seconds']:.2f}",
                    f"{sum(doc['buffers'].values()):,.2f}",
                )
            )
            scores = arm["scores"]
            if k == mix.BOTH:
                original = scores
                continue
            pairs = trial.test.t.e.pairs
            for panel, bench in g.b.TEST.items():
                target = transfer.reference(panel, bench, 24)
                for key in (panel, panel + " extended"):
                    effects.append(
                        row(
                            key,
                            k,
                            *compare(
                                72, pairs(original[key]), pairs(scores[key]), target
                            ),
                        )
                    )
            # Even one lost answer can be hidden by an already incomplete pair.
            for title, suffix in (
                ("Brief replies", ""),
                ("Extended replies", " extended"),
            ):
                before, after = [
                    {
                        (panel, i)
                        for panel in g.b.TEST
                        for i, value in enumerate(flags[panel + suffix])
                        if value == "correct"
                    }
                    for flags in (original, scores)
                ]
                effects.append(
                    row(title, k, *compare(144 * len(g.b.TEST), before, after))
                )
            for key in trial.test.trial.GUARDS:
                before, after = [
                    {i for i, v in enumerate(flags[key]) if v == "correct"}
                    for flags in (original, scores)
                ]
                effects.append(row(key, k, *compare(len(scores[key]), before, after)))
    lines = [
        *prefix,
        "### Can a gate recover search without losing logic?",
        "",
        f"The [opposite updates](ACTIVATIONS.md#can-a-learned-gate-suppress-interference-only-on-tool-decisions) change the same 24 gate rows. Each file has {info['parameters']:,} parameters and {info['bytes']:,} bytes. Quiet reduces the signed response on training tool decisions. Louder reverses that update before quantization. Values measure the root mean square of the signed response before the gate nonlinearity. Drift measures the change from Combined on the same prompts. Catalogs include only the first decision, including reading controls.",
        "",
        "| Positions | Combined | Quiet | Quiet drift | Louder | Louder drift |",
        "|---|---:|---:|---:|---:|---:|",
        *responses,
        "",
    ]
    if effects:
        lines += [
            "### Which successes survived the gate and column changes?",
            "",
            "Gains and losses compare the same cases against Combined. Missing counts earlier Search successes absent from Combined. Recovered counts those same cases solved by the new file. Teacher lost counts cases previously solved by both Combined and the teacher. All trials use static weights and a 24-token answer budget. Each logic pair requires both correct answers. Catalog pairs require the same task to succeed with both directions of the inequality. A dash means a comparison is unavailable or inapplicable.",
            "",
            "| Task | Edit | Cases | Combined | Correct | Gains | Losses | Missing | Recovered | Teacher kept | Teacher missed | Teacher lost |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *effects,
            "",
            "| Trial | File | Seconds excluding load | GPU buffers MiB |",
            "|---|---|---:|---:|",
            *costs,
            "",
        ]
    if trial.marker(mix.BOTH, "Fifth").exists():
        target = transfer.reference("Fifth", mix.b.fifth, 768)
        rows = []
        for k in trial.LONG:
            if not trial.marker(k, "Fifth").exists():
                continue
            doc = checked(k, "Fifth")
            run = doc["modes"]["00"]
            now = trial.test.t.e.pairs(run["scores"])
            if k == mix.BOTH:
                original = now
            totals = compare(72, original, now, target)
            secs = doc["seconds"] + run["seconds"]
            tokens = sum(x[2] for x in doc["work"]) + sum(run["lengths"])
            rows.append(
                row(
                    k,
                    *totals[2:5],
                    *totals[7:],
                    tokens,
                    f"{secs:.2f}",
                    f"{sum(doc['buffers'].values()):,.2f}",
                )
            )
        lines.extend(
            [
                "### Do the combined edits survive a longer calculation?",
                "",
                "The fifth panel gives the 120B teacher and each 2.39B deployment 768 tokens per question. Only static weights are active. Both answers must be correct on each of the 72 pairs. Changes compare with Combined. Teacher lost counts the teacher successes that Combined also solved but the edited file misses. Timing excludes loading.",
                "",
                "| File | Pairs | Gained | Lost | Teacher kept | Teacher missed | Teacher lost | Tokens | Seconds | GPU buffers MiB |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *rows,
                "",
            ]
        )
    return lines
