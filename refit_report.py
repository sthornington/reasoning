"""Report projection repairs after reload, separately from independent behavior."""

import math
import random

import month_progress as mp
import preserve_report as pr
import projection_refit as r
from followups import row
from width_study import read


def interaction(small, wide):
    """Compare the change in error on the same pairs at the two widths."""
    records = [*small, *wide]
    energy = records[0][1]
    n = len(energy)
    if (
        len(records) != 4
        or n not in (32, 64)
        or min(energy) <= 0
        or any(len(v) != n or ref != energy for v, ref in records)
    ):
        raise ValueError("Cannot match intact targets across widths")

    def measure(indices):
        a, b, c, d = (math.sqrt(sum(v[i] for i in indices)) for v, _ in records)
        return ((c - d) - (a - b)) / math.sqrt(sum(energy[i] for i in indices))

    rng = random.Random(268481)
    stride = n // 8
    samples = sorted(
        measure([i // stride * stride + rng.randrange(stride) for i in range(n)])
        for _ in range(2000)
    )
    return measure(range(n)), samples[49], samples[1949]


def across_widths():
    if not all(r.marker(n).exists() for n in (14, 24)):
        return []
    runs = {n: read(r.marker(n))["results"] for n in (14, 24)}
    rows = []
    for panel, name in (("checked", "Work"), ("direct", "Direct")):
        for i in (1, 2):
            groups = [
                [runs[n][key]["paired"][panel] for key in (r.keys(n)[0], r.keys(n)[i])]
                for n in (14, 24)
            ]
            delta, lo, hi = interaction(*groups)
            rows.append(
                row(
                    name,
                    r.t.FILES[r.keys(24)[i]].split(", ", 1)[1],
                    f"{delta:+.4f}",
                    f"{lo:+.4f} to {hi:+.4f}",
                )
            )
    small, wide = [r.t.checked(r.pg.base(n))["drop"] for n in (14, 24)]
    exceptions = [len(set(w) - set(s)) for s, w in zip(small, wide, strict=True)]
    return [
        "This exploratory comparison subtracts the 2.08B reduction from the 2.69B reduction, both relative to repacking. Positive values mean the same procedure helped the wider file more. Each resample uses the same pair indices in all four files.",
        "",
        f"The narrower cut retained {sum(exceptions)} channel groups in {sum(bool(x) for x in exceptions)} layers that were absent from the wider cut. The comparison changes both width and channel selection.",
        "",
        "| Panel | Fit | Extra reduction at 2.69B | Descriptive 95% interval |",
        "|---|---|---:|---|",
        *rows,
        "",
    ]


def changes(rows, previous, teacher):
    """Account for every answer pair solved by both the cut and the reference."""
    if not rows or len(rows) % 2:
        raise ValueError("Missing answer partner")
    prior = [
        b["correct"] and c["correct"]
        for a, b, c in zip(rows, previous, teacher, strict=True)
        if a["uid"] == b["uid"] == c["uid"]
    ]
    if len(prior) != len(rows):
        raise ValueError("Unmatched answer panel")
    counts = [0] * 4
    for i, (a, b) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        if prior[2 * i] and prior[2 * i + 1]:
            if not (a["done"] and b["done"]):
                counts[3] += 1
            elif a["correct"] and b["correct"]:
                counts[0] += 1
            elif a["pred"].casefold() == b["pred"].casefold():
                counts[1] += 1
            else:
                counts[2] += 1
    return counts


def retention(keys=r.keys):
    import writer_unaided as ua

    rows, lost = [], []
    for panel, bench in ua.PANELS.items():
        if not bench.marker("teacher").exists():
            continue
        ref = ua.checked("teacher", panel)
        reference = read(bench.marker("teacher"))["rows"]
        cases = ua.r.live.fresh() if panel == "main" else ua.r.panel()[0]
        if any(
            a.answer.casefold() == b.answer.casefold()
            for a, b in zip(cases[::2], cases[1::2], strict=True)
        ):
            raise ValueError("Expected different answers")
        teacher = ref["pairs"], ref["wins"], ref["groups"]
        for width in (24, 14):
            base = r.pg.base(width)
            complete = [k for k in keys(width) if bench.marker(k).exists()]
            if not complete or not bench.marker(base).exists():
                continue
            for k in (base, *complete):
                doc = read(bench.marker(k))
                result = ua.summary(doc, bench.spec(k), panel)
                if k == base:
                    start = result
                    original = doc["rows"]
                prior = start["pairs"], start["wins"]
                trial = result["pairs"], result["wins"]
                gains = r.t.teacher_counts(teacher, prior, trial)
                counts = changes(doc["rows"], original, reference)
                if sum(counts[1:]) != gains[1] or sum(counts) != len(
                    prior[0] & teacher[0]
                ):
                    raise ValueError("Losses do not reconcile with retained pairs")
                states = [state for _, items in doc["calls"] for _, state in items][
                    : len(cases)
                ]
                lost.append(
                    row(
                        panel.capitalize(),
                        r.t.FILES[k],
                        len(cases),
                        states.count("limit"),
                        states.count("early"),
                        sum(counts),
                        *counts,
                    )
                )
                rows.append(
                    row(
                        panel.capitalize(),
                        r.t.FILES[k],
                        result["answers"],
                        len(result["pairs"]),
                        len(result["pairs"] & teacher[0]),
                        *gains[:4],
                        len(result["groups"]["grid"] & teacher[0]),
                        len((result["pairs"] - result["groups"]["grid"]) & teacher[0]),
                        len(result["wins"]),
                    )
                )
    if not rows:
        return []
    return [
        "The [unaided replication](ACTIVATIONS.md#does-the-grid-improvement-survive-a-second-panel) uses 112 pairs and 24 games on Main, then 56 pairs and 12 games on Repeat. Each question has a 768-token limit. The student reserves space for a final answer. The teacher uses its native stopping rule. Singles and pairs count all correct answers. Kept requires matching the same 120B successes, 95 on Main and 48 on Repeat. Changes compare those successes with the original cut. The descriptive 95% interval uses exact paired bootstrap probabilities within each skill. Grid and Other split the teacher successes retained. Games counts wins separately.",
        "",
        "| Panel | File | Singles | Pairs | Kept | Gained | Lost | Net | Interval | Grid | Other | Games |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        *rows,
        "",
        "Each pair requires two different answers. Limit counts questions reaching the end of the work allowance without closing it. Early counts questions ending with a stop token before closing the work. In both cases the student receives a separate final answer request. Prior counts pairs solved by both the original cut and the 120B teacher. The last four columns divide just those pairs into retained successes and three types of loss.",
        "",
        "| Panel | File | Questions | Limit | Early | Prior | Retained | Same reply twice | Different replies with errors | Incomplete |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lost,
        "",
    ]


def comparisons(n, results):
    base = r.pg.base(n)
    recode, intact, repaired = r.keys(n)
    for source, target in (
        (base, intact),
        (base, repaired),
        (recode, intact),
        (recode, repaired),
        (intact, repaired),
    ):
        for panel, name in (("checked", "Work"), ("direct", "Direct")):
            a, b = (results[k]["paired"][panel] for k in (source, target))
            wins, delta, lo, hi = r.t.contrast(a, b)
            expected = (
                results[source]["tests"][panel][1] - results[target]["tests"][panel][1]
            )
            if not math.isclose(expected, delta, abs_tol=1e-5):
                raise ValueError("Paired error does not match measured response")
            yield row(
                r.t.WIDTHS[n],
                name,
                r.t.FILES[source].split(", ", 1)[1],
                r.t.FILES[target].split(", ", 1)[1],
                f"{wins}/{len(a[0])}",
                f"{delta:+.4f}",
                f"{lo:+.4f} to {hi:+.4f}",
            )


def report():
    rows, files, behavior, cost = [], ["teacher"], [], []
    changes = []
    for n in (14, 24):
        if not r.marker(n).exists():
            continue
        base = r.pg.base(n)
        variants = r.keys(n)
        cfg = r.checked(variants[0])
        results = read(r.marker(n))["results"]
        changes.extend(comparisons(n, results))
        arms = [base, *variants]
        files.extend(arms)
        local = results[base]["local"]
        for k in arms:
            item = results[k]
            scores = item["tests"]
            ratio = math.sqrt(
                sum(v[0] for v in item["local"]) / sum(v[0] for v in local)
            )
            rows.append(
                row(
                    r.t.FILES[k],
                    f"{cfg['parameters']:,}",
                    f"{cfg['bytes']:,}",
                    f"{ratio:.4f}",
                    *(
                        v
                        for panel in ("checked", "direct")
                        for v in (f"{scores[panel][1]:.4f}", scores[panel][4])
                    ),
                )
            )
        for baseline in (base, variants[0]):
            a, b = mp.comparisons(
                baseline, [baseline, *[k for k in variants if k != baseline]]
            )
            if a:
                behavior += [
                    f"Relative to {r.t.FILES[baseline]}.",
                    "",
                    "| Panel | File | Task | Reference | Solved | Kept | Missed | Gained | Lost | All lost |",
                    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
                    *a,
                    "",
                ]
                if baseline == base:
                    cost += b
    if not rows:
        return []
    out = [
        "### Can refitting the surviving projections recover both widths?",
        "",
        "The [refit protocol](ACTIVATIONS.md#can-refitting-the-surviving-projections-recover-both-widths) fixes the retained channels. Repack only measures a second round of quantization. Each fit uses the same intact target, with either the intact inputs or the inputs produced by the preceding repacked edits. Local compares layer error on intact inputs with the unmodified cut. Work and Direct measure error in how each layer responds to a premise change at the last prompt token, relative to the intact response. The norm combines all 26 layers. Lower is better. The two panels have different questions. Token-pair scores require both first differing tokens to be correct, with any common answer prefix supplied. Work also supplies the calculation for the token score. The internal error is measured before that calculation.",
        "",
        "| File | Parameters | Bytes | Local | Work error | Pairs /32 | Direct error | Pairs /64 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "These comparisons use the same questions before and after each edit. Better counts individual pairs with less error in the response to a premise change. Reduction subtracts the new aggregate error from the previous error, so positive values favor the new file. Descriptive 95% intervals use 2,000 paired resamples within skill and difficulty. The same tasks are used at both widths. This measures internal responses only.",
        "",
        "| Width | Panel | Before | After | Better | Reduction | Interval |",
        "|---|---|---|---|---:|---:|---|",
        *changes,
        "",
        *across_widths(),
        *retention(),
    ]
    if behavior:
        out += [
            "Independent searches require a correct decision with the shortest permitted tool sequence. First actions cover 120 search tasks. Reading supplies the records on 24 other tasks.",
            "",
            "| Tokens | File | Web | Database | Answer | Invalid | Cutoff | Right | Done | Pairs /60 | Reading /24 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *pr.actions(files),
            "",
            "Gained and lost track individual 120B successes. All lost also includes regressions on tasks the teacher missed. Unaided reasoning requires complete generated answers. Pending runs are omitted.",
            "",
            *behavior,
            "| Panel | File | Runtime buffers MiB | Total batch seconds |",
            "|---|---|---:|---:|",
            *cost,
            "",
        ]
    return out
