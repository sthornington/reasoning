"""Demand correct tool switches with and without an unrelated measurement."""

import rule_narrow_report as report
from followups import row
from width_study import read

t = report.trial
CONDITIONS = ("neither", "card", "wrong", "mismatch")


def states(qs, rows, book, cat, limit=24):
    # Check the same two within-display comparisons as the earlier study.
    report.comparisons(qs, rows, book, cat, limit)
    groups = {}
    for q, rec in zip(qs, rows, strict=True):
        name = q["condition"]
        if name not in CONDITIONS:
            continue
        key = q["name"], q["above"]
        score = report.errors.e.score(q, rec["actions"], cat, limit, book)
        groups.setdefault(key, {})[name] = (q, score["first"], score["minimal"])
    if len(groups) != 24:
        raise ValueError("Incomplete switch coverage")
    for g in groups.values():
        a, b, c, d = (g[k][0] for k in CONDITIONS)
        changes = {k for k in c if c[k] != d[k]}
        if [q["need"] for q in (a, b, c, d)] != ["both", "web"] * 2 or changes != {
            "uid",
            "condition",
            "need",
            "others",
        }:
            raise ValueError("Unmatched card intervention")
    return groups


def joint(blocks):
    if not blocks or any(set(g) != set(blocks[0]) for g in blocks):
        raise ValueError("Missing decisions")
    masks = []
    for key in blocks[0]:
        for other in blocks[1:]:
            for k in CONDITIONS:
                a = blocks[0][key][k][0]
                b = other[key][k][0]
                if a.keys() != b.keys() or {j for j in a if a[j] != b[j]} != {"q"}:
                    raise ValueError("Other wording changed evidence")

        def passed(conditions, idx, key=key):
            return all(group[key][k][idx] for group in blocks for k in conditions)

        masks.append(
            [
                passed(pair, idx)
                for idx in (1, 2)
                for pair in (CONDITIONS[:2], CONDITIONS[2:], CONDITIONS)
            ]
        )
    return list(map(sum, zip(*masks, strict=True)))


def outcomes():
    lines = []
    for panel in t.live.PANELS:
        done = [
            n
            for n in (
                *t.local.ARMS,
                *t.handoff.ARMS,
                *t.mix.ARMS,
                *t.center.ARMS,
                *t.contrast.ARMS,
                *t.port.ARMS,
                *t.groups.ARMS,
            )
            if t.marker(n, panel).is_file()
        ]
        if not done:
            continue
        inputs = report.errors.panels(panel)
        for name in ("teacher", "during", "slice", "shield", t.local.PARENT, *done):
            doc = (
                report.teacher(panel)
                if name == "teacher"
                else read(t.marker(name, panel))["data"]
            )
            blocks = []
            for label, (qs, book, cat) in zip(("first", "second"), inputs, strict=True):
                if panel == "direct" and label == "first":
                    continue
                blocks.append(states(qs, doc[label]["rows"], book, cat))
            lines.append(row(panel, 24, name, *joint(blocks)))
        if panel == "direct":
            import rule_transfer_work as work
            from rule_transfer_pairs import teacher

            qs, book, cat = inputs[1]
            for name in ("teacher", "during", *work.PACKED):
                if name == "teacher":
                    work.work.target(work.work.MODE)
                    doc = teacher(work.work.MODE)
                else:
                    if not work.marker(name).is_file():
                        continue
                    work.checked(name)
                    doc = read(work.marker(name))["data"]
                block = states(qs, doc["second"]["rows"], book, cat, 768)
                lines.append(row(panel, 768, name, *joint([block])))
    if not lines:
        return []
    return [
        "### Does the deployed model switch sources when the card appears?",
        "",
        "Each row covers 24 decisions paired by topic and threshold direction. Without the card, the opening call must fetch it from the database. With the card, it must request the correct month from the archive. Empty tests both displays without a measurement. Distractor repeats both displays with an unrelated measurement. All requires both switches on the same decision. The last three columns also require completing each search with the correct verdict and support.",
        "",
        "Direct uses the second catalog, which has all four displays. Year requires each success under two wordings, so All checks eight actions or eight complete searches per decision. Tokens is the per-action limit. At 768 both models may deliberate. This exploratory check reuses the deployment trials.",
        "",
        "| Panel | Tokens | File | First empty | First distractor | First all | Solved empty | Solved distractor | Solved all |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]
