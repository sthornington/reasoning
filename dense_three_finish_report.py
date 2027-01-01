"""Report restored stop behavior separately from recovering correct decisions."""

import dense_three_bridge_report as br
import dense_three_depth_report as depth
import dense_three_finish_transfer as follow
import dense_three_finish_trial as trial
import dense_three_transfer_report as transfer
from dense_channel_report import table
from followups import row

f, c, b = trial.f, trial.c, trial.b
TITLE = "**Can the shortened model learn when its parent stops?**"


def milestones():
    yield f.READY
    for key in f.CUTS:
        yield trial.marker(key, f.RESET)
        yield follow.marker(key, f.RESET)


def transferred(key):
    if not follow.marker(key, f.RESET).is_file():
        return []
    follow.checked(key, f.RESET)
    panel = follow.panel
    z = panel.stage()
    qs = z.questions()
    records = {"parent": z.checked(c.BOTH)}
    records.update((arm, follow.checked(key, arm)) for arm in follow.ORDER[:-1])
    teacher = z.study().teacher()
    target = None
    if teacher.marker(panel.s.TEST).is_file():
        rows = teacher.checked(panel.s.TEST)["rows"]
        target = br.scoring.score(qs, rows, panel.FAMILIES)[1]["both"]
    outcomes, overlap = [], []
    for arm, (items, sec, _) in records.items():
        raw, hits = br.scoring.score(qs, br.decode(qs, items), panel.FAMILIES)
        n = len(items) + len(b.d.source.repeats(len(items)))
        outcomes.append(
            row(
                arm,
                depth.openings(qs, items)[1],
                raw[1],
                raw[2],
                raw[3],
                *transfer.counts(hits["both"])[:4],
                f"{1000 * sec / n:.2f}",
            )
        )
        if target is not None:
            now = hits["both"] & target
            if arm == "parent":
                baseline = now
            overlap.append(
                row(
                    arm,
                    *transfer.counts(now)[:4],
                    len(now - baseline),
                    len(baseline - now),
                )
            )
    if target is not None:
        overlap.insert(0, row("120B", *transfer.counts(target)[:4], 0, 0))
    return [
        f"Transfer for {key} on 1,152 fresh prompts. The primary test is fit against zero. The parent uses the expanded connection at 2.28B. Each view has 96 sets of four, drawn from 32 problems. All requires the same complete set across every view. Restoring zero reproduced every token.",
        "",
        *table(
            "File/Correct first/Valid/Correct/Reversals/Familiar/Words/Structure/All/ms per request",
            outcomes,
            1,
        ),
        *(
            [
                "Complete sets also solved by the 120B teacher. Gains and losses for students compare with the parent across the 288 individual sets, counting each view separately.",
                "",
                *table("File/Familiar/Words/Structure/All/Gained/Lost", overlap, 1),
            ]
            if overlap
            else []
        ),
    ]


def generated(key):
    if not trial.marker(key, f.RESET).is_file():
        return []
    trial.checked(key, f.RESET)
    qs = b.confirm.questions()
    teacher = b.confirm.study().teacher().checked(b.t.s.TEST)["rows"]
    goal = br.scoring.score(qs, teacher, b.t.KINDS)[1]
    opening, answers, shared, costs, changes = [], [], [], [], []
    found = {}
    for arm in f.ORDER[:-1]:
        items, sec, rss = trial.checked(key, arm)
        valid, cutoff, hits = br.score(qs, br.decode(qs, items), None)
        opening.append(row(arm, *depth.openings(qs, items)))
        answers.append(
            row(arm, valid, cutoff, *(len(hits[u]) for u in br.scoring.UNITS))
        )
        held = {u: hits[u] & goal[u] for u in br.scoring.UNITS}
        found[arm] = held
        shared.append(row(arm, *(len(held[u]) for u in br.scoring.UNITS)))
        gpu, total = br.memory(
            trial.marker(key, arm).with_suffix(".log").read_text(errors="replace")
        )
        n, ref, _, _ = f.deployment(key, arm)
        count = len(items) + len(b.d.source.repeats(len(items)))
        costs.append(
            row(
                arm,
                26 - n,
                f"{ref['parameters'] + c.w.W:,}",
                f"{ref['bytes'] + b.VECTOR.size:,}",
                f"{1000 * sec / count:.2f}",
                f"{rss:.1f}",
                f"{gpu:.2f}",
                f"{total:.2f}",
            )
        )
    for ref in (f.BASE, f.ZERO, f.MINUS):
        for u in br.scoring.UNITS:
            before, after = found[ref][u], found[f.PLUS][u]
            changes.append(
                row(
                    ref,
                    "four" if u == "both" else u,
                    len(after - before),
                    len(before - after),
                )
            )
    return [
        f"Independent 24-token replies for {key} on 384 previously studied prompts. Base and rollback reproduced the original tokens. Zero keeps the expanded adapter layout. Only complete replies count toward task success.",
        "",
        *table(
            "File/Allowed first/Correct first/Later invalid/Correct then invalid",
            opening,
            1,
        ),
        *table("File/Valid/Cutoff/Answers/Reversals/Four/Twelve", answers, 1),
        "Successes also achieved by the 120B teacher. The second table compares the fitted direction at unit strength against each reference on those successes.",
        "",
        *table("File/Answers/Reversals/Four/Twelve", shared, 1),
        *table("Reference/Measure/Gained/Lost", changes, 2),
        "Storage includes the direct connection. Timing includes repeats. Peak resident memory and allocated buffers are separate measures in MiB.",
        "",
        *table(
            "File/Layers/Parameters/Bytes/ms per request/RSS/GPU buffers/All buffers",
            costs,
            1,
        ),
    ]


def report():
    if not f.READY.exists():
        return []
    data = f.checked(verify=True)
    rows = []
    for key in f.CUTS:
        parent, child, *stats = data[key]["stats"]
        rows.append(row(key, parent, child, *(f"{x:.5f}" for x in stats)))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-the-shortened-model-learn-when-its-parent-stops). "
        "Parent and child count how often stopping beat every other next token at 576 training continuations before the edit. Margins are medians. Error is the relative residual of the approximate fit after reopening the saved factors. Drift is its largest absolute predicted change on the 1,440 protected positions. Shift is the median predicted increase on continuations. Generation also changes normalization and rival logits.",
        "",
        *table(
            "File/Parent/Child/Parent margin/Child margin/Error/Drift/Shift", rows, 1
        ),
        *(line for key in f.CUTS for line in generated(key)),
        *(line for key in f.CUTS for line in transferred(key)),
    ]
