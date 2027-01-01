"""Report restored stop behavior separately from recovering correct decisions."""

import dense_three_bridge_report as br
import dense_three_depth_report as depth
import dense_three_finish_trial as trial
from dense_channel_report import table
from followups import row

f, c, b = trial.f, trial.c, trial.b
TITLE = "**Can the shortened model learn when its parent stops?**"


def milestones():
    yield f.READY
    for key in f.CUTS:
        yield trial.marker(key, f.RESET)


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
    ]
