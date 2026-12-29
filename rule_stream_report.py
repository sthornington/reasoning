"""Evaluate the frozen token projection on the original panel and the fresh panel."""

import rule_family_stats as family
import rule_stream as live
import rule_time_gate_report as base
from followups import row
from width_study import read

p = live.pack


def rows(panel, doc, teacher):
    study = live.PANELS[panel]
    groups = family.families(study)
    hits = {k: base.PAIRS(v["scores"]) for k, v in doc["results"].items()}
    ref = hits["after"]
    immediate = hits["empty"]
    out = []
    for k in live.ARMS:
        h = hits[k]
        added = h - ref
        missed = added - immediate
        comparison = base.comparison(ref, h, teacher)
        out.append(
            row(
                panel,
                k,
                len(base.correct(doc["results"][k]["scores"])),
                *comparison[1:4],
                len(missed),
                *comparison[4:],
                len(missed & teacher) if teacher is not None else "–",
            )
        )
    stats = []
    for k in ("now", "gate", "double", "early-double", "reverse"):
        for subset, mask in (("All", set(range(72))), ("Teacher", teacher)):
            if mask is None:
                continue
            g, l, up, down, tie, prob = family.grouped(
                groups, ref & mask, hits[k] & mask
            )
            stats.append(row(panel, k, subset, g, l, up, down, tie, f"{prob:.4f}"))
    return out, stats


def report():
    if not live.marker("Fifth").exists():
        return []
    results = []
    groups = []
    times = []
    for panel, bench in live.PANELS.items():
        if not live.marker(panel).exists():
            continue
        doc = live.checked(panel)
        teacher = live.r.transfer.reference(panel, bench, 768)
        current, stats = rows(panel, doc, teacher)
        results.extend(current)
        groups.extend(stats)
        t = doc["timings"]
        times.append(
            row(
                panel,
                *(f"{x:.3f}" for x in t),
                f"{t[3] + t[4]:.3f}",
                f"{t[0] + t[1] + t[3] + t[5]:.3f}",
                f"{sum(doc['buffers'].values()):,.2f}",
                "–" if doc["error"] is None else f"{doc['error']:.7f}",
            )
        )
    file = read(live.r.model.DONE)["config"]
    return [
        "### Can the student use the clue signal on a new prompt?",
        "",
        f"The [frozen adapter](ACTIVATIONS.md#can-a-local-two-head-adapter-reproduce-the-clue-effect) reads the current prompt at block 5. It adds {p.COEFFICIENTS:,} float32 numbers including a scale and 24 integer row indices. Its {p.SIZE:,} bytes bring the total to {file['bytes'] + p.SIZE:,} bytes and {file['parameters'] + p.COEFFICIENTS:,} numerical parameters. These sizes exclude the runtime. No stored activations, answer labels, matched prompts or teacher responses enter the decoder. Each unmodified run must reproduce its original tokens after the swaps. Fifth checks the earlier diagnostic. Seventh uses disjoint sets of people.",
        "",
        "Empty gives an immediate answer. Now uses the learned signal immediately. After lets Project work. Gate restores only its pre-work gate at the first answer token. Double uses only the learned clue signal at scale twenty. Early-double combines them. Reverse negates the signal with the same earlier gate. Changes compare with After. New counts gains on pairs the student missed both immediately and after work. The final six columns use the 120B teacher at 768 tokens and appear once its independent run completes.",
        "",
        "| Panel | Method | Answers /144 | Pairs /72 | Gains | Losses | New | Teacher | Kept | Missed | Teacher gains | Teacher losses | New teacher gains |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
        "The two-sided grouped test exchanges labels within each of twelve sets of related puzzles. It counts all 4,096 assignments. The primary test is Early-double against After on the seventh panel’s teacher successes. Other comparisons are exploratory.",
        "",
        "| Panel | Method | Subset | Gains | Losses | Better | Worse | Tied | Grouped p |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *groups,
        "",
        "Seconds for 144 questions on the GB10, excluding model loading. Read is a separate prompt pass and CPU projection. Before includes prompt processing and the entire immediate reply used to capture the gate. Now times a second answer on that cache. Work includes a fresh prompt pass. Base and Edited are the two final answers after work. Totals sum measured phases and omit diagnostic comparisons. The edited total includes Read and Before. The model has 768 tokens for its main response, with extra computation outside that budget. GPU buffers exclude host memory. Error is the largest absolute difference between the live signal and saved scores on Fifth only.",
        "",
        "| Panel | Read | Before | Now | Work | Base | Edited | Base total | Edited total | GPU MiB | Error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *times,
        "",
    ]


def short_results(data, previous, conditional=None):
    def buckets(flags):
        result = {}
        for suffix, name in (("", "Brief"), (" extended", "Extended")):
            result[name + " pairs"] = (
                216,
                {(p, i) for p in live.r.b.TEST for i in base.PAIRS(flags[p + suffix])},
            )
            result[name + " answers"] = (
                432,
                {
                    (p, i)
                    for p in live.r.b.TEST
                    for i in base.correct(flags[p + suffix])
                },
            )
        for k in live.r.test.trial.GUARDS:
            result[k] = len(flags[k]), base.correct(flags[k])
        return result

    before = buckets(previous)
    native = buckets(data["scores"]["base"])
    rows = []
    methods = {k: data["scores"][k] for k in ("adapter", "reverse")}
    if conditional is not None:
        methods["conditional"] = conditional["scores"]["conditional"]
    for k, flags in methods.items():
        now = buckets(flags)
        for label, (n, baseline) in native.items():
            previous_hits = before[label][1]
            hits = now[label][1]
            rows.append(
                row(
                    label,
                    k,
                    n,
                    len(previous_hits),
                    len(baseline),
                    len(previous_hits ^ baseline),
                    len(hits),
                    len(hits - baseline),
                    len(baseline - hits),
                )
            )
    return [
        "### What does the unfiltered adapter cost on other questions?",
        "",
        "Apply the same [immediate signal](ACTIVATIONS.md#does-the-live-clue-adapter-preserve-other-answers) without a task selector. Old uses a single prefill. Base separates the closing tokens into a second call. Changed counts cases whose correctness differs across those baselines. Measure all gains and losses against Base, keeping the timing identical. Reverse changes the sign of the same learned scores. All prompt types allow 24 reply tokens. These are short individual decisions about requests and evidence. They do not measure complete searches.",
        "",
        "| Test | Signal | Cases | Old | Base | Changed | Solved | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *(filter_report(conditional) if conditional is not None else []),
    ]


def filter_report(data):
    import rule_energy

    low, high = rule_energy.checked()
    masks = data["chosen"]
    lines = []
    for suffix, label in (("", "Brief"), (" extended", "Extended")):
        selected = [v for panel in live.r.b.TEST for v in masks[panel + suffix]]
        base_scores, all_scores, chosen = (
            {
                (p, i)
                for p in live.r.b.TEST
                for i in base.PAIRS(data["scores"][k][p + suffix])
            }
            for k in ("base", "adapter", "conditional")
        )
        added = all_scores - base_scores
        lines.append(
            row(
                label,
                len(selected),
                sum(selected),
                len(added),
                len(added & chosen),
                len((chosen - base_scores) - added),
            )
        )
    for k in live.r.test.trial.GUARDS:
        lines.append(row(k, len(masks[k]), sum(masks[k]), "–", "–", "–"))
    return [
        "### Does the activation range protect other tasks?",
        "",
        f"The [conditional test](ACTIVATIONS.md#can-the-value-projections-identify-where-an-edit-applies) uses the same weights and two bounds. It accepts the adapter when the sum of squared deviations from the twelve column means falls between {low:.4f} and {high:.4f}. These limits were set on the 256 training prompts. Every generated token must agree with the selected unfiltered or original reply. The adapter must still compute the projections before deciding whether to act.",
        "",
        "Active counts individual prompts. Gains counts complete pairs gained over Base by the unfiltered adapter. Survived counts those same gains retained by the conditional run. Mixed counts new pair successes that neither fixed method achieved.",
        "",
        "| Task | Prompts | Active | Gains | Survived | Mixed |",
        "|---|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def immediate():
    import rule_energy_trial as energy
    import rule_stream_guard as guard

    if not guard.DONE.exists():
        return []
    with live.r.trial.mix.source_snapshot():
        conditional = energy.checked() if energy.DONE.exists() else None
        result = short_results(*guard.checked(), conditional)
        if conditional is not None:
            result.extend(overlapping(conditional["scores"]))
        return result


def overlapping(scores):
    panels = live.r.b.TEST
    teacher = {p: live.r.transfer.reference(p, m, 768) for p, m in panels.items()}
    rows = []
    for name, keys in (
        ("Confirmation", ("Confirmation",)),
        ("Fourth", ("Fourth",)),
        ("First two", ("Confirmation", "Fourth")),
        ("Fifth", ("Fifth",)),
    ):
        if any(teacher[p] is None for p in keys):
            continue
        known = {(p, i) for p in keys for i in teacher[p]}
        groups = [{(p, i) for i in g} for p in keys for g in family.families(panels[p])]
        for k in ("base", "adapter", "conditional"):
            successes = {
                (p, i) for p in keys for i in base.PAIRS(scores[k][p + " extended"])
            }
            if k == "base":
                initial = successes
            values = base.comparison(initial, successes, known)
            _, _, up, down, tie, pvalue = family.grouped(
                groups, initial & known, successes & known
            )
            rows.append(
                row(
                    name, k, 72 * len(keys), *values[1:], up, down, tie, f"{pvalue:.4f}"
                )
            )
    return [
        "### Which teacher answers did the immediate adapter recover?",
        "",
        "Here the student answers immediately with 24 tokens after the extended instruction. The teacher may use 768 tokens. The comparison measures how much of the deliberating teacher’s performance appears in the shorter reply. The matched comparison is between student variants. First two combines Confirmation and Fourth. These two panels used disjoint groups and did not enter the block choice. They have been used for other experiments. Fifth influenced the choice of block and is shown separately.",
        "",
        "Gains and losses compare with Base on the same prompts. The last four columns measure changes on teacher successes. The two-sided permutation test exchanges the file labels within each group of six related pairs. These comparisons were chosen after seeing the results and have no multiple-testing adjustment.",
        "",
        "| Panel | Signal | Pairs | Solved | Gains | Losses | Teacher | Kept | Missed | Teacher gains | Teacher losses | Better | Worse | Tied | Grouped p |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
