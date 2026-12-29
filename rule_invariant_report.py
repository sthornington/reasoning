"""Report causal swaps and held-out performance separately from training costs."""

from collections import Counter
from statistics import mean

import rule_structure_report as scores
import rule_transplant as t
from followups import row

m, w = t.m, t.w
r = t.r


def effects(base, after):
    delta = [x - y for x, y in zip(base, after, strict=True)]
    if len(delta) != 96:
        raise ValueError("Expected both directions of 48 swaps")
    return [
        f"{mean(map(abs, delta)):.3f}",
        f"{mean(delta):+.3f}",
        f"{mean(delta[::2]):+.3f}",
        f"{mean(delta[1::2]):+.3f}",
        sum(x <= 0 < y for x, y in zip(base, after, strict=True)),
        sum(y <= 0 < x for x, y in zip(base, after, strict=True)),
    ]


def pathways(v):
    """Use one puzzle as the unit, keeping both directions in each contrast."""
    if len(v["Base"]) != 96:
        raise ValueError("Expected twelve complete puzzles")
    families = []
    for start in range(0, 96, 8):
        index = slice(start, start + 8)
        base = v["Base"][index]
        selected = []
        for branch, target, other in (
            ("Instruction", "Reverse rule", "Reverse clues"),
            ("Clues", "Reverse clues", "Reverse rule"),
        ):
            shifts = {
                change: [
                    x - y for x, y in zip(base, v[change][branch][index], strict=True)
                ]
                for change in t.MASKS
            }
            selected.append(
                mean(shifts[target])
                > max(
                    mean(map(abs, shifts[other])), mean(map(abs, shifts["Equivalent"]))
                )
            )
        clue = shifts["Reverse clues"]
        asymmetric = mean(clue[::2]) > 0 > mean(clue[1::2])
        families.append(
            (
                *selected,
                all(selected),
                min(base) > 0,
                all(selected) and min(base) > 0,
                asymmetric,
            )
        )
    return [sum(values) for values in zip(*families, strict=True)]


def transplant():
    if not t.DONE.exists():
        return []
    data = t.checked()
    rows, families = [], []
    for panel in t.PANELS:
        for k, measurements in data.items():
            v = measurements[panel]
            families.append(row(panel, r.MODELS[k], *pathways(v)))
            for change in t.MASKS:
                for path in t.PATHS:
                    rows.append(
                        row(
                            panel,
                            r.MODELS[k],
                            change,
                            path,
                            *effects(v["Base"], v[change][path]),
                        )
                    )
    return [
        "### Does the clue signal still distinguish an equivalent rewrite from a reversal?",
        "",
        "At the last prompt token, copy just the 24 gate values, the 24 clue values or both from the matched question. Equivalent preserves every truth value. Reverse clues negates all statements. Reverse rule changes the requested count. Each row includes both directions on twelve problems. We measured the original correct name’s first-token margin over its competitor before and after the swap. Absolute measures the mean magnitude of the change. Drop is the signed mean reduction. One and Three split that reduction by the recipient’s instruction. Gains and losses count changes in which name had the higher score. The weights stay fixed during each intervention.",
        "",
        "| Panel | Model | Change | Copied | Absolute | Drop | One | Three | Gain /96 | Loss /96 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "### Did the two pathways respond to different changes?",
        "",
        "Each puzzle contributes eight prompts. Count a pathway when its average signed drop on the intended reversal exceeds its average absolute change on both other interventions. The instruction pathway should respond to a change of rule, the clue pathway to a change of evidence. Both requires the two effects on the same puzzle. Perfect requires the right two-name preference on all eight prompts before any swap. After inspecting the signed means, we counted puzzles where swapping the clues for their opposite lowered the correct margin under one and raised it under three on average. These [family counts](ACTIVATIONS.md#can-the-clue-weights-ignore-a-rewrite-but-still-respond-to-a-reversal) describe sensitivity on twelve puzzles per panel. Free answers are measured separately.",
        "",
        "| Panel | Model | Instruction /12 | Clues /12 | Both /12 | Perfect /12 | Both and perfect /12 | Opposite signs /12 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *families,
        "",
    ]


def frequency(qs, rows):
    # The partial and reordered forms make every clue have the same polarity.
    counts = Counter()
    for q, answer in zip(qs, rows, strict=True):
        if q.uid.split("-")[2] == w.FORMS[0]:
            continue
        claims = m.f.names.CLAIM.findall(q.prompt)
        mentions = Counter(name for _, a, b in claims for name in (a, b))
        if (
            sorted(mentions.values()) != [1, 2, 2, 3]
            or len({neg for neg, _, _ in claims}) != 1
        ):
            raise ValueError("Ambiguous mention counts")
        chosen = answer["pred"].strip().casefold() if answer["done"] else ""
        winner = mentions[q.answer]
        if winner not in (1, 3):
            raise ValueError("Unexpected winner")
        counts[winner, "n"] += 1
        counts[winner, "correct"] += answer["correct"]
        counts[winner, "opposite"] += int(
            chosen == next(v for v, j in mentions.items() if j == 4 - winner).casefold()
        )
    if any(counts[i, "n"] != 48 for i in (1, 3)):
        raise ValueError("Unbalanced frequency contrast")
    return [counts[i, tag] for i in (1, 3) for tag in ("correct", "opposite")]


def generalization():
    if not w.marker(r.BASE, w.s.SHORT).exists():
        return []
    panels = {}
    totals, frequency_rows, teacher = [], [], []
    for b in (w.s.SHORT, w.s.LONG):
        for k in w.FILES:
            if w.marker(k, b).exists():
                data, _ = w.checked(k, b)
                panels[b, k] = scores.analyze(data["rows"], w)
                seconds = (
                    data["seconds"]
                    if b == w.s.SHORT
                    else sum(z[0] for z in data["calls"])
                )
                frequency_rows.append(
                    row(
                        b,
                        r.MODELS[k],
                        *frequency(w.questions(), data["rows"]),
                        sum(not v["done"] for v in data["rows"]),
                        f"{seconds:.1f}",
                        f"{sum(data['buffers'].values()):,.1f}"
                        if k != "teacher"
                        else "–",
                    )
                )
    for (b, k), v in panels.items():
        baseline = panels.get((b, m.f.BOTH))
        totals.append(row(b, r.MODELS[k], *scores.totals(v, baseline)))
        if k == "teacher" or baseline is None:
            continue
        for budget in sorted({b, w.s.LONG}):
            if (ref := panels.get((budget, "teacher"))) is not None:
                for form in w.FORMS:
                    teacher.append(
                        row(
                            budget,
                            b,
                            r.MODELS[k],
                            form,
                            *scores.teacher(ref[form], v[form], baseline[form]),
                        )
                    )
    lines = [
        "### Do the new weights handle partial rewrites and reordered clues?",
        "",
        "These twelve problems use name groups absent from the original panels. The first version uses four mixed statements. The second rewrites two statements without changing their truth. The third changes only the order of those four statements. Count changes against the previous combined refit on identical questions. Pairs require both instructions. Sets require both clue polarities too. Shared successes require every form to be correct.",
        "",
        "| Tokens | Model | Right /144 | Gain | Loss | Pairs /72 | Gain | Loss | Sets /36 | Gain | Loss | Shared pairs /24 | Shared sets /12 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *totals,
        "",
        *scores.budget_conservation(panels),
        *scores.refit_comparison(panels),
        "Half the partial and reordered questions require the least-mentioned name and half require the most-mentioned. Opposite counts choosing the other extreme. Time covers all 144 questions in batches excluding loading. Memory counts allocated server buffers.",
        "",
        "| Tokens | Model | Least /48 | Opposite | Most /48 | Opposite | Incomplete /144 | Seconds | MiB |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        *frequency_rows,
        "",
    ]
    if teacher:
        lines.extend(
            [
                "Shared answers refer to the teacher at the indicated budget. Extra counts student successes outside the teacher’s correct answers. Gains and losses are relative to the previous combined refit.",
                "",
                "| Teacher tokens | Student tokens | Model | Form | Teacher answers | Kept | Lost | Extra | Teacher pairs | Kept | Teacher sets | Kept | Gain | Loss |",
                "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *teacher,
                "",
            ]
        )
    return lines


def report():
    import deliberation_report
    import duration_report
    import early_reply
    import guidance_report
    import rule_align_report
    import rule_boundary_report
    import rule_bridge_general
    import rule_bridge_report
    import rule_brief
    import rule_clue_report
    import rule_compose_report
    import rule_confirm
    import rule_covary_report
    import rule_depth_report
    import rule_end
    import rule_fifth_report
    import rule_persistence
    import rule_pool
    import rule_quartet
    import rule_readout_report
    import rule_shield_report
    import rule_signed
    import rule_stage
    import rule_stream_report
    import rule_strength_report
    import rule_time_gate_report
    import rule_tool_gate_report
    import rule_tool_general
    import rule_width_report
    import timed_report

    if not m.DONE.exists():
        return []
    cfg, files = m.verified()
    rows = [
        row(
            r.MODELS[k],
            f"{cfg['parameters']:,}",
            f"{cfg['bytes']:,}",
            *(f"{x:.4g}" for x in v["cost"]),
            sum(x > 0 for x in v["margins"][::2]),
            sum(x > 0 for x in v["margins"][1::2]),
        )
        for k, v in files.items()
    ]
    return [
        "### Can a penalty tie equivalent clues without tying opposite clues?",
        "",
        "The [three physical edits](ACTIVATIONS.md#can-the-clue-weights-ignore-a-rewrite-but-still-respond-to-a-reversal) use identical training examples and change only 24 rows of the last up projection. Fit is squared training error. The next two columns measure the normalized differences between equivalent and opposite clues before packing. Smaller equivalent differences are desirable only if sensitivity to actual changes survives. The final columns count correct two-name preferences on a separate diagnostic panel after reloading. [Unrestricted answers](reports/cognition.md#does-the-same-decision-survive-a-change-in-clue-structure) can differ.",
        "",
        "| File | Parameters | Bytes | Fit | Equivalent | Opposite | One /24 | Three /24 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *transplant(),
        *generalization(),
        *rule_persistence.report(),
        *rule_signed.report(),
        *rule_strength_report.report(),
        *rule_end.report(),
        *rule_confirm.report(),
        *rule_quartet.report(),
        *timed_report.report(),
        *deliberation_report.report(),
        *duration_report.report(),
        *rule_brief.report(),
        *early_reply.report(),
        *guidance_report.report(),
        *rule_align_report.report(),
        *rule_fifth_report.report(),
        *rule_width_report.report(),
        *rule_bridge_report.report(),
        *rule_bridge_general.report(),
        *rule_compose_report.report(),
        *rule_tool_gate_report.report(),
        *rule_tool_general.report(),
        *rule_boundary_report.report(),
        *rule_time_gate_report.report(),
        *rule_shield_report.report(),
        *rule_readout_report.report(),
        *rule_clue_report.report(),
        *rule_covary_report.report(),
        *rule_stream_report.report(),
        *rule_stream_report.immediate(),
        *rule_depth_report.report(),
        *rule_stage.report(),
        *rule_pool.report(),
    ]
