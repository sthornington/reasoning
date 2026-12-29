"""Measure tool recovery, protected logic and drift for both signed controls."""

import rule_bridge_report as transfer
import rule_compose_trial as trial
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


def report():
    if not gate.DONE.exists():
        return []
    data = gate.checked()
    info = gate.read(mix.DONE)["config"]
    effects, costs, responses = [], [], []
    for key in gate.PANELS:
        scores = data["scores"][key]
        values = [scores[mix.BOTH][0], *(v for k in gate.METHODS for v in scores[k])]
        responses.append(row(key, *(f"{v:.5g}" for v in values)))
    tools = [k for k in gate.METHODS if trial.marker(k, "tools").exists()]
    if tools:
        target = g.categories("direct", g.teacher("direct"))
        search = g.categories("direct", g.c.checked(mix.e.COMMON, "direct")[0])
        for k in (mix.BOTH, *tools):
            scores, doc = trial.checked(k, "tools")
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
    logic = [k for k in gate.METHODS if trial.marker(k, "logic").exists()]
    if logic:
        for k in (mix.BOTH, *logic):
            doc = trial.checked(k, "logic")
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
            for key in trial.test.trial.GUARDS:
                before, after = [
                    {i for i, v in enumerate(flags[key]) if v == "correct"}
                    for flags in (original, scores)
                ]
                effects.append(row(key, k, *compare(len(scores[key]), before, after)))
    lines = [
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
            "Gains and losses compare the same cases against Combined. Missing counts earlier Search successes absent from Combined. Recovered counts those same cases solved by the new file. Teacher lost counts cases previously solved by both Combined and the teacher. All trials use static weights and a 24-token answer budget. Each logic pair requires both correct answers. A dash means a comparison is unavailable or inapplicable.",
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
    return lines
