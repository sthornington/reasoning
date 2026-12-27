"""Report comparative premise sensitivity and independent GGUF retention."""

from statistics import mean

import contrast_width as c
import live_reserve as live
import trace_deploy as t
from condition_report import interval
from followups import row
from logic_report import compare_retention, live_scores
from prefix_report import direct
from reasoning_guard_report import TITLES
from width_study import read


def paired_change(base, edited):
    if (
        len(base) != 32
        or len(edited) != 32
        or any(a[3] != b[3] for a, b in zip(base, edited, strict=True))
    ):
        raise ValueError("Unmatched sensitivity measurements")
    points = [100 * (b[0] - a[0]) for a, b in zip(base, edited, strict=True)]
    return (
        sum(v < 0 for v in points),
        f"{mean(points[:16]):+.3f}",
        f"{mean(points[16:]):+.3f}",
        f"{mean(points):+.3f}",
        interval(points),
    )


def contrasts(results, names, pairs):
    return [
        "For each matched pair, subtract the first model’s error from the second at the four most sensitive positions per prefix. Negative values favor the second model. Changes are in percentage points. The exploratory 95% intervals resample 32 complete pairs 2,000 times.",
        "",
        "| From | To | Improved /32 | Panel 1 | Panel 2 | Mean | 95% interval |",
        "|---|---|---:|---:|---:|---:|---:|",
        *(
            row(names[a], names[b], *paired_change(results[a], results[b]))
            for a, b in pairs
        ),
        "",
    ]


def head_to_head():
    tool_rows, usage, skills = [], [], []
    before, _ = live_scores("core", "reserve")
    teacher, _ = live_scores("teacher", "ordinary")
    source = direct(t.config("source"), t.tag("source"), t.MODELS["source"])
    for role, arm in live.NARROW.items():
        if not t.tool.done(t.tag(arm)).is_file():
            continue
        cfg = t.config(arm)
        actual = direct(cfg, t.tag(arm), t.MODELS[arm])
        name = t.title(arm)
        for k, original in source.items():
            new = actual[k]
            tool_rows.append(
                row(
                    name,
                    k,
                    len(original),
                    len(new),
                    len(original & new),
                    len(original - new),
                    len(new - original),
                )
            )
        if not live.path(role, "reserve").is_file():
            continue
        after, data = live_scores(role, "reserve")
        retention = compare_retention(before, after, teacher)
        for k, changes in retention.items():
            skills.append(
                row(
                    name,
                    TITLES[k],
                    len(teacher[k]),
                    len(before[k]),
                    len(after[k]),
                    *changes,
                )
            )
        solved = sum(len(v) for k, v in after.items() if k != "game")
        missing = sum(v[3] for k, v in retention.items() if k != "game")
        usage.append(
            row(
                name,
                f"{cfg['weights']['bytes']:,}",
                f"{sum(data['buffers'].values()):,.0f}",
                f"{sum(secs for _, _, secs in data['calls']):.1f}",
                solved,
                missing,
                len(after["game"]),
            )
        )
    if not tool_rows:
        return []
    out = [
        "### Can the narrower files still use tools?",
        "",
        "Compare the 3.22B source with each standalone Q4 export at 24 tokens per call. Read supplies the evidence, while each search condition requires independent tool use.",
        "",
        "| Model | Test | Source | Edited | Kept | Lost | Gained |",
        "|---|---|---:|---:|---:|---:|---:|",
        *tool_rows,
        "",
    ]
    if usage:
        out.extend(
            [
                "### What did the 2.45B files retain under a live deadline?",
                "",
                "The 120B teacher solved 95 pairs and won 24 games. The 3.22B source solved 67 pairs and won 23 games. All have a 768-token budget per reply. Students reserve room for a final answer. These are repeated development instances. Seconds sum generation calls and GPU memory sums reported model, compute and cache buffers.",
                "",
                "| Model | File bytes | GPU MiB | Seconds | Pairs /112 | Teacher pairs missed /95 | Wins /24 |",
                "|---|---:|---:|---:|---:|---:|---:|",
                *usage,
                "",
                "Kept, lost and gained track the source’s successes. Missed counts teacher successes missing in the new model. The last two columns restrict losses and gains to cases the teacher solves.",
                "",
                "| Model | Skill | Teacher | Source | Edited | Kept | Lost | Gained | Missed | Teacher lost | Teacher gained |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *skills,
                "",
            ]
        )
    return out


def regions():
    effects = {arm: c.w.validate(arm)["effects"] for arm in c.STUDIES}
    rows = []
    for arm in (c.REFERENCE, "unrelated_5120"):
        for area, values in effects["contrast_5120"].items():
            changes = [t.differences(values, effects[arm][area], i) for i in (0, 1)]
            rows.append(
                row(
                    t.title(arm),
                    area.title(),
                    *(
                        cell
                        for shift in changes
                        for cell in (f"{mean(shift):+.3f}", interval(shift))
                    ),
                    sum(a < 0 and b < 0 for a, b in zip(*changes, strict=True)),
                )
            )
    return [
        "### Does the effect depend on which layers we replace?",
        "",
        "In a separate 16-pair check, substitute layers 0–8, 9–17, 18–25 or all 26 together into the 3.22B model. Compare the resulting total variation from the original at the end of the prompt and after the supplied work. Each difference subtracts the named control from Contrast, in percentage points. Negative values favor Contrast. Both counts pairs with lower error at both positions. Intervals resample the 16 pairs.",
        "",
        "| Control | Layers | Prompt | 95% interval | Work | 95% interval | Both /16 |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not c.MARKER.is_file():
        return []
    data = c.checked(read(c.MARKER))
    scores = data["results"]
    names = {arm: t.title(arm) for arm in c.STUDIES}
    rows = []
    for key, name in names.items():
        for j in range(2):
            sub = scores[key][16 * j : 16 * (j + 1)]
            rows.append(
                row(name, j + 1, *(f"{mean(v[i] for v in sub):.5f}" for i in (2, 1, 0)))
            )
    return [
        "### Which changed activations should survive narrowing?",
        "",
        f"We [cut each feed-forward layer from 8,352 channels to 5,120](ACTIVATIONS.md#can-matched-activation-changes-guide-physical-removal). All three models have 2,447,539,200 text parameters. Mixed is the earlier fit. Contrast and Unrelated add {data['comparisons']:,} activation differences per layer with identical total weight. Only the pairing changes.",
        "",
        "Two new panels have 16 pairs each. The original student supplies partial work for both versions of the question. Distance measures total variation from its predictions. Change measures error in the response to changing the question while holding the work fixed. Focus uses the four most sensitive positions per prefix. Lower is better. Each activation substitution had to match the standalone native weights exactly, with rollback checked separately.",
        "",
        "| Edit | Panel | Distance | Change | Focus |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
        *contrasts(
            scores,
            names,
            [(c.REFERENCE, k) for k in c.w.CONTRAST]
            + [("unrelated_5120", "contrast_5120")],
        ),
        *regions(),
        *head_to_head(),
    ]
