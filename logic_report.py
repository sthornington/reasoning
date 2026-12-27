"""Aggregate logic decisions, including invariant controls, across novel structures."""

from statistics import mean

import live_reserve as live
import logic_groups as g
import logic_map as m
import logic_teacher as teacher
from followups import row
from skills_probe import digest
from width_study import read

NAMES = {"parent": "3.22B", "small": "1.96B"}


def original():
    results = []
    for role in ("teacher", "core", "small"):
        for mode in live.MODES if role != "teacher" else ("ordinary",):
            file = live.path(role, mode)
            if not file.is_file():
                continue
            data = read(file)
            hits, _, _ = live.check(data, live.spec(role, mode))
            rows = [
                (q, r)
                for q, r in zip(live.fresh(), data["rows"], strict=True)
                if q.domain == "logic"
            ]
            if len(rows) != 32 or any(
                a.answer == b.answer
                for (a, _), (b, _) in zip(rows[::2], rows[1::2], strict=True)
            ):
                raise ValueError("Unmatched logic pairs")
            offered = [
                r["pred"]
                in q.prompt.removeprefix("One of ")
                .split(" holds a key.")[0]
                .split(", ")
                and r["done"]
                for q, r in rows
            ]
            valid = [
                (rows[i][1]["pred"], rows[i + 1][1]["pred"])
                for i in range(0, 32, 2)
                if all(offered[i : i + 2])
            ]
            correct = [hits[q.uid] for q, r in rows]
            results.append(
                row(
                    live.LABELS[role],
                    mode,
                    sum(r["done"] for _, r in rows),
                    sum(offered),
                    sum(correct),
                    len(valid),
                    sum(a != b for a, b in valid),
                    sum(
                        x and y
                        for x, y in zip(correct[::2], correct[1::2], strict=True)
                    ),
                )
            )
    return results


def aggregated(groups, split, sites):
    # Resampling a spelling is not a new independent structure.
    shifts = m.effects(groups, sites)
    by_structure = {k: [] for k in g.COUNTS}
    questions = g.panel(split)
    for j, v in enumerate(shifts):
        by_structure[questions[4 * j].need, questions[4 * j + 2].need].append(v)
    if any(len(items) != g.SPLITS[split] for items in by_structure.values()):
        raise ValueError("Unbalanced structures")
    per_type = [mean(items) for items in by_structure.values()]
    return [f"{mean(per_type):+.4f}", sum(x > 0 for x in per_type)]


def activation_results():
    if not m.MARKER.is_file():
        return []
    record = m.validate(read(m.MARKER))
    rows = []
    for role, panels in record["data"].items():
        for selection, sites in record["sites"].items():
            rowdata = []
            for kind in m.PARTS:
                for split in m.PANELS:
                    rowdata.extend(aggregated(panels[split][kind], split, sites))
            rows.append(
                row(NAMES[role], selection, ", ".join(map(str, sites)), *rowdata)
            )
    return [
        "### Which outputs respond to the relevant change?",
        "",
        "Each value measures the drop in the correct letter’s logit advantage when we swap layer outputs at the final prompt position. Subtract the same shift between the same letters under the stable condition. A positive value means the swap affected the relevant decision more. Positive counts structural groups out of six. We average single-site effects. A group of layers can behave differently if changed together.",
        "",
        "The 3.22B attention discovery column alone determines the selected layers for both sizes. Layer numbers start at zero. Feed-forward outputs at the same layers are a comparison. Each replication column uses different structures and different candidate letters. A measured effect on a score cannot establish that the model solves the whole puzzle.",
        "",
        "| Student | Selection | Layers | Attention | Positive | Repeat | Positive | Feed-forward | Positive | Repeat | Positive |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    prior = original()
    if not prior:
        return []
    output = [
        "## Why do logic decisions still fail?",
        "",
        "In each fresh pair one changed claim changes who holds a key. Offered counts answers naming one of the four choices exactly. Legal pairs require two such answers. Changed counts legal pairs where the names differed. A change can still leave one or both decisions wrong.",
        "",
        "| Model | Policy | Finished /32 | Offered /32 | Correct /32 | Legal pairs /16 | Changed | Both correct /16 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *prior,
        "",
        "The [controlled follow-up](ACTIVATIONS.md#does-a-changed-clue-matter-to-the-answer) changes one candidate in one statement. Depending on the required number of true claims, that same change should either reverse the decision or leave a third person as the answer. Each four-question group has both conditions. Each split has six independent structural groups with multiple versions of each. The alphabets are disjoint.",
        "",
        *activation_results(),
    ]
    if teacher.DONE.is_file():
        rows = []
        for split in teacher.SPLITS:
            responses = teacher.responses(split)
            if digest(responses) != read(teacher.DONE)[split]:
                raise ValueError("Changed teacher panel")
            panel = g.panel(split)
            results = teacher.metrics(panel, [r["answer"] for r in responses])
            rows.append(
                row(
                    split,
                    len(panel),
                    sum(r["finished"] for r in responses),
                    results["legal"],
                    results["right"],
                    len(panel) // 4,
                    results["flip"],
                    results["stable"],
                    len(results["both"]),
                )
            )
        output += [
            "### Does the 120B teacher solve the controls?",
            "",
            "Each generation has 768 tokens and sees one question. Flip and Stable require both answers under their condition. Complete requires all four answers.",
            "",
            "| Set | Questions | Finished | Legal | Correct | Groups | Flip | Stable | Complete |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
        ]
    return output
