"""Measure prompt sensitivity separately from teacher actions on complete searches."""

import verb_factor_report as factors
import verb_four_report as previous
import verb_style_copies as c
import verb_style_trial as trial
from followups import row

m = trial.m


def metrics(label, setting, values, norm=None):
    return row(
        label,
        setting,
        *values[:6],
        f"{values[6]:.3f}",
        f"{norm:.4f}" if norm is not None else "–",
    )


def report():
    if not m.DONE.exists():
        return []
    data = m.checked()
    rows = [metrics("Original", "Check", data["base"])]
    records = []
    for method in m.METHODS:
        info = data["files"][method]
        for k, title in (
            ("train", "Fit, fixed"),
            ("fixed", "Check, fixed"),
            ("tied", "Check, tied"),
        ):
            rows.append(metrics(method, title, info[k], info["norm"]))
        if trial.marker(method).exists():
            records.extend(previous.summary(method, trial.checked(method)[0]))
    text = [
        "### Does fitting paired paraphrases make opening decisions more reliable?",
        "",
        "The [wording fit](ACTIVATIONS.md#can-a-weight-edit-remove-the-wording-preference-without-losing-the-evidence-distinction) uses four phrasings of each question and two displayed cards in all four evidence states. Paired gives four times the weight to deviations in the two margin errors around their mean over phrasings. Shuffled uses the same penalty after pairing phrasings from different exhibits with the same required action. Ridge has no extra penalty. All fits use the same training prompts and two packed output rows. The separate check uses six different exhibits and the same wording templates.",
        "",
        "The first four counts require the correct first token out of 48. Card needs a card lookup, Both also needs the web after the card, Web needs only the web and Read requires the right verdict. Four counts correct choices for all four evidence states of a given question and phrasing. Stable requires all sixteen choices across all phrasings. Spread measures the root mean square deviation in each tool score relative to the strongest non-tool score, centering across phrasings for each question, action and evidence state. Norm measures the weight change before packing. Fixed holds the original input states, while tied recomputes them with both packed rows active.",
        "",
        "| Edit | Test | Card | Both | Web | Read | Four /48 | Stable /12 | Spread | Norm |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if records:
        text.extend(
            [
                "Complete searches and readings at 24 tokens per turn. Old is the earlier matched fit. Only the initial turn uses the edit. Shared successes in the last five columns use the direct 120B teacher. The development panels motivated this experiment.",
                "",
                "| Edit | Panel | Need | Cases | Old | New | Gained | Lost | Teacher | Kept | Missed | Gained | Lost |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *records,
                "",
            ]
        )
    return text + copies()


def copies():
    rows = []
    for panel in c.f.SIZES:
        methods = [method for method in m.METHODS if c.marker(method, panel).exists()]
        if not methods or (panel == "season" and not c.f.t.marker("teacher").exists()):
            continue
        teacher = factors.reference(panel)
        panels = c.f.panels(panel)
        for method in methods:
            records = c.checked(method, panel)
            for key in [None] if panel == "prior" else c.f.t.LABELS:
                name = "Previous" if key is None else c.f.t.LABELS[key]
                groups = {k: set() for k in c.f.t.e.NEEDS}
                for label, items in panels.items():
                    if key is not None and label != key:
                        continue
                    for q in items:
                        uid = (q["name"], q["condition"], q["above"])
                        groups[q["need"]].add((label, *uid) if key is None else uid)
                target = previous.counts(panel, key, teacher)
                wins = {
                    arm: previous.counts(panel, key, raw)
                    for arm, raw in records.items()
                }
                for need, cases in groups.items():
                    if not cases:
                        continue
                    base, inp, out, tied = [cases & wins[arm] for arm in c.ARMS]
                    rows.append(
                        row(
                            method,
                            name,
                            need,
                            len(cases),
                            len(base),
                            len(inp),
                            len(out),
                            len(tied),
                            len(cases & target),
                            len(out & target),
                            len((cases & target) - out),
                            len((out - tied) & target),
                            len((tied - out) & target),
                        )
                    )
    if not rows:
        return []
    return [
        "### Can the output rows alone restore complete searches?",
        "",
        "The [physical copy comparison](ACTIVATIONS.md#can-separating-the-output-rows-recover-the-missing-requests) switches the same two fitted rows at the first turn. Original and Tied must reproduce the separate deployment run. The last four columns compare Output alone with the teacher, then count teacher successes gained and lost relative to Tied. Familiar and Reworded use the same underlying questions.",
        "",
        "| Fit | Panel | Need | Cases | Original | Input | Output | Tied | Teacher | Kept | Missed | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
