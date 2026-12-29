"""Aggregate held-out decisions, rollback and evidence-specific losses."""

import verb_four_trial as trial
from followups import row

m = trial.fit
t = trial.t


def evidence(groups, label, results, teacher):
    rows = []
    for condition, keys in groups.items():
        old, new = results["matched"] & keys, results["10"] & keys
        target = teacher & keys
        rows.append(
            row(
                *label,
                condition,
                len(keys),
                len(old),
                len(new),
                len(new - old),
                len(old - new),
                len(target),
                len(target & new),
                len(target - new),
                len(target & (new - old)),
                len(target & (old - new)),
            )
        )
    return rows


def counts(panel, key, raw):
    if panel == "prior":
        wins, _, reads = trial.s.r.vote.slots.transfer.combined(raw)
        return wins | reads
    return raw[key]["minimal"] | raw[key]["reading"]


def summary(method, scores):
    import verb_factor as f
    import verb_factor_report as r

    result = []
    for panel in trial.PANELS:
        if panel == "season" and not t.marker("teacher").exists():
            continue
        teacher = r.reference(panel)
        panels = f.panels(panel)
        for key in [None] if panel == "prior" else t.LABELS:
            groups = {k: set() for k in t.e.NEEDS}
            for label, items in panels.items():
                if key is not None and key != label:
                    continue
                for q in items:
                    uid = (q["name"], q["condition"], q["above"])
                    groups[q["need"]].add((label, *uid) if key is None else uid)
            results = {
                mode: counts(panel, key, out) for mode, out in scores[panel].items()
            }
            title = "Previous" if key is None else t.LABELS[key]
            result.extend(
                evidence(groups, (method, title), results, counts(panel, key, teacher))
            )
    return result


def report():
    if not m.DONE.exists():
        return []
    data = m.checked()
    rows = [row("Matched", "Input and output", *data["matched"])]
    norms, records = [], []
    for method in m.METHODS:
        info = data["files"][method]
        norms.append(row(method, *[f"{x:.5g}" for x in info["stats"]]))
        for name, title in (("fixed", "Fixed input"), ("tied", "Input and output")):
            rows.append(row(method, title, *info[name]))
        if trial.marker(method).exists():
            records.extend(summary(method, trial.checked(method)[0]))
    lines = [
        "### Does adding the missing evidence state recover two-step decisions?",
        "",
        f"The [four-state fit](ACTIVATIONS.md#can-we-add-the-missing-two-lookup-case-without-breaking-simpler-decisions) changes one database row in the existing 2.69B patch. It uses twelve demonstrations from the same training cases. The protected fit removes directions spanned by {data['anchors']} earlier and continuation positions of rank {data['rank']}. Opposite reverses this correction. Plain omits the projection. Norms are lengths of the correction before and after Q6 packing. Drift measures the largest absolute change in the database logit on the fixed protected states.",
        "",
        "| Edit | Norm | Packed norm | Drift | Packed drift |",
        "|---|---:|---:|---:|---:|",
        *norms,
        "",
        "These are exact first tokens across twelve held-out questions, each with four evidence conditions. Both means both sources are missing and the database must be queried first. Fixed input scores the old hidden vectors. Input and output reads the prompts again with the changed rows. A correct first token does not ensure a complete call.",
        "",
        "| Edit | Evaluation | Verdict | Card | Web | Both | All four |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if records:
        lines.extend(
            [
                "At 24 tokens per turn both edits apply only on the opening turn. Old is the previous matched fit. Both requires the two sources in sequence, catalog requires the card alone and read requires no calls. The last five columns compare to the 120B teacher at this same budget. The earlier results informed this change. These are development tests.",
                "",
                "| Edit | Panel | Need | Cases | Old | New | Gained | Lost | Teacher | Kept | Missed | Gained | Lost |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *records,
                "",
            ]
        )
    return lines
