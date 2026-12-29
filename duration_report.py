"""Read paired outcomes at increasing amounts of the same generated work."""

import rule_duration as u
from followups import row
from timed_report import change


def report():
    from signed_transfer import answers

    tables, resources = [], []
    for panel in u.PANELS:
        if not u.marker(panel).exists():
            continue
        data = u.checked(panel)
        ref = u.t.PANELS[panel]
        teacher = answers(ref.questions(), ref.checked("teacher", 768)[0]["rows"])
        full = data["lengths"]
        lengths = [min(x, full[i ^ 1]) for i, x in enumerate(full)]
        resources.append(
            row(
                panel,
                sum(v == max(u.LENGTHS) for v in full),
                sum(v == max(u.LENGTHS) for v in lengths),
                f"{data['draft_seconds']:.1f}",
                f"{sum(data['draft_buffers'].values()):,.2f}",
                f"{sum(data['buffers'].values()):,.2f}",
            )
        )
        pairs = {
            k: {label: u.t.e.pairs(scores) for label, scores in v["scores"].items()}
            for k, v in data["modes"].items()
        }
        for condition, label in u.LABELS.items():
            current = pairs["10"][condition]
            base = pairs["00"][condition]
            empty = pairs["10"]["empty"]
            tables.append(
                row(
                    panel,
                    label,
                    *(len(pairs[k][condition]) for k in u.t.MODES),
                    *change(base, current),
                    len(current - empty),
                    len(empty - current),
                    len(current & teacher),
                    len(teacher - current),
                )
            )
    if not tables:
        return []
    return [
        "### When does the same work prefix start to hurt?",
        "",
        "The [duration test](ACTIVATIONS.md#where-does-extra-work-start-to-cost-correct-answers) changes the work instruction first, then grows the prefix before the answer. Direct uses the short template. Empty uses the work instruction followed immediately by the fixed answer boundary. Own uses the student’s first few work tokens. Opposite borrows the same number of tokens from the paired question with the other instruction. It is a diagnostic only. All trials get 24 answer tokens.",
        "",
        "Every score counts whole pairs out of 72. First only gains and losses are against Original with identical inputs. Intervals resample the twelve groups of names. Added and dropped compare First only to its Empty result. The final columns use the teacher’s 768-token successes as a reference. The student has a shorter budget.",
        "",
        "| Panel | Work | Original | Double | First only | Later only | Gained | Lost | Net 95% interval | Added | Dropped | Teacher kept | Missed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
        *tables,
        "",
        "One draft per question supplies all lengths. We shorten both prefixes in a pair if either side stops early. Drafting and answering load the same 2.69B file in successive processes. The first two counts cover individual prompts out of 144. Buffer sizes are separate allocations.",
        "",
        "| Panel | Reached 128 | Used 128 | Draft s | Draft MiB | Answer MiB |",
        "|---|---:|---:|---:|---:|---:|",
        *resources,
        "",
    ]
