"""Count changes to the same teacher successes across depth choices and interventions."""

from collections import Counter
from statistics import mean

import rule_joint_trial as t
import rule_span as span
from followups import row
from width_study import read


def costs(data, panels, k, split):
    mask = str(span.j.mask(span.layouts(data["history"])[k]))
    stages = []
    for idx in range(3 * split, 3 * split + 3):
        stages.append(span.per_task(panels[idx], data["records"][idx][mask]))
    return [mean(v.values()) for v in stages] + [span.score(stages)]


def selection():
    if not span.SCAN.exists():
        return []
    data = span.checked()
    panels = span.config()[1]
    header = []
    for name, path in data["history"].items():
        header.append(row(name, *(step["block"] for step in path)))
    scores = []
    for k in span.ARMS:
        scores.append(
            row(k, *(f"{v:.4f}" for i in range(2) for v in costs(data, panels, k, i)))
        )
    lines = [
        "### Does measuring the calculation change which blocks survive?",
        "",
        "Both paths use the [same selection examples and precision schedule](ACTIVATIONS.md#can-the-student-lose-layers-without-losing-the-calculation). Open uses only the start of a reply. Span also uses a midpoint and a decision boundary from verified training examples. The table gives the original block removed at each step, with earlier bypasses still active. Both paths keep block 14.",
        "",
        "| Selection | First | Second | Third | Fourth | Fifth | Sixth | Seventh | Eighth |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *header,
        "",
        "Each split has 22 openings, 18 midpoints and 18 decisions. The four general prompts have only openings. Tools use correct command prefixes. Logic and riddle examples use solver calculations leading to verified teacher answers. Lower cost means closer next-token distributions to the intact student. The combined cost averages positions within tasks and weights the four tasks equally. Check examples were excluded from selection.",
        "",
        "| File | Select open | Middle | Decision | Combined | Check open | Middle | Decision | Combined |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *scores,
        "",
    ]
    if t.span.DONE.exists():
        files = read(t.span.DONE)["files"]
        if read(t.span.DONE)["config"]["layouts"] != span.layouts(data["history"]):
            raise ValueError("Unexpected physical choices")
        t.span.validate(span.layouts(data["history"]), files)
        stats = t.span.results() if t.span.TEST.exists() else {}
        rows = []
        for k in ("intact", *span.ARMS):
            size = files[k]["bytes"] if k != "intact" else span.fit.PARENT_BYTES
            checks = ["–"] * 3
            if k in stats:
                n, diff, ms = stats[k]
                checks = [n, f"{diff:.3g}", f"{ms:.2f}"]
            rows.append(
                row(
                    k,
                    f"{span.fit.expected(span.ARMS.get(k, 0)):,}",
                    f"{size:,}",
                    f"{100 * (1 - size / span.fit.PARENT_BYTES):.2f}%",
                    *checks,
                )
            )
        lines.extend(
            [
                "The files contain only surviving tensors, including padding. Native replay turns off all intervention callbacks. Agreement counts the 58 check prefixes with the same predicted next token as the bypass. Difference is the largest absolute change in KL from the bypass estimate. Prefill is the median of three one-request timings per prefix, then the median over prefixes. Dashes indicate pending replay.",
                "",
                "| File | Stored parameters | Bytes | Saved | Agree /58 | Difference | Prefill ms |",
                "|---|---:|---:|---:|---:|---:|---:|",
                *rows,
                "",
            ]
        )
    return lines


def errors(data, scores):
    import rule_card_live_report as action

    e = action.live.c.g.e
    cat = read(action.live.c.g.h.x.h.SNAPSHOT)
    counts = Counter()
    for part, questions in action.panels("direct").items():
        for q, rec in zip(questions, data[part]["rows"], strict=True):
            if q["uid"] != rec["uid"]:
                raise ValueError("Unmatched choice")
            calls = rec["actions"]
            first, arg = calls[0][:2]
            need = e.NEEDS[q["need"]]
            if not need:
                counts["reading"] += first in ("facts", "web")
            elif first == need[0] and arg == e.keys(q)[first]:
                counts[action.classify(q, calls, cat, first)] += 1
    total = counts["database"] + counts["web"]
    choices = sum(counts.values()) - counts["reading"]
    a, b = scores["first"], scores["second"]
    if total != len(a["tools"]) + len(b["minimal"]) or choices != a["first"] + len(
        b["first"]
    ):
        raise ValueError("Unmatched calls")
    return choices, *(counts[k] for k in action.ERRORS), total, counts["reading"]


def comparisons(files):
    import rule_joint_report as report

    edges = [
        ("low2", "plus13"),
        ("low2", "plus17"),
        ("plus13", "low4"),
        ("plus17", "low4"),
        ("low4", "local4"),
        ("low4", "chain4"),
        ("low4", "cross010"),
        *(("open" + str(n), "span" + str(n)) for n in span.DEPTHS),
    ]
    actions = []
    stages = []
    rows = []
    for task, labels in (
        ("direct", ("All searches", "All readings")),
        ("fresh", ("All pairs", "games")),
    ):
        if not any(t.marker(b, task).exists() for _, b in edges):
            continue
        teacher = report.categories(task, t.b.teacher(task))
        arms = {}
        for name in dict.fromkeys(k for edge in edges for k in edge):
            if name not in files or not t.marker(name, task).exists():
                continue
            scores, _ = t.checked(name, task, files)
            arms[name] = report.categories(task, scores)
            if task == "direct":
                actions.append(report.opening(name, read(t.marker(name, task))["data"]))
                stages.append(
                    row(name, *errors(read(t.marker(name, task))["data"], scores))
                )
        for a, b in edges:
            if a not in arms or b not in arms:
                continue
            for label in labels:
                goal, left, right = (v[label][1] for v in (teacher, arms[a], arms[b]))
                rows.append(
                    row(
                        a,
                        b,
                        label,
                        len(left),
                        len(right),
                        len(right - left),
                        len(left - right),
                        len(goal & right),
                        len(goal - right),
                        len(goal & (right - left)),
                        len(goal & (left - right)),
                    )
                )
    if not rows:
        return []
    return [
        "### Which successes changed with each additional cut or repair?",
        "",
        "Low2 already removes blocks 8 and 19. Plus13 and Plus17 each add one removal, and Low4 adds both. Local4, Chain4 and Cross010 repair that same four-cut file. Open and Span compare the two ranking methods at the same size. Gains and losses use the first named file as the baseline. Kept and missed refer to the teacher’s successes. Teacher gains and losses count changes restricted to those successes. A pair requires both answers.",
        "",
        "| From | To | Skill | Before | After | Gained | Lost | Kept | Missed | Teacher gains | Teacher losses |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "The first action on each of 192 searches and 48 supplied readings is classified separately. A request counts even if it names the wrong source.",
        "",
        "| File | At limit | Invalid | Database | Web | Direct answer |",
        "|---|---:|---:|---:|---:|---:|",
        *actions,
        "",
        "Correct counts requests for the right tool and argument. Next means an absent or wrong required second request. Extra counts additional requests after collecting what was needed. Invalid covers malformed or unfinished final replies. Citation covers incorrect evidence references. Verdict counts wrong decisions with correct supporting values. Complete requires an exact grounded search. The last column counts requests on the 48 readings that needed no search.",
        "",
        "| File | Correct | Next | Extra | Invalid | Citation | Verdict | Complete | Reading calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *stages,
        "",
    ]
