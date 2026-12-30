"""Separate individual layer predictions from reloaded down-projection behavior."""

import dense_output_trial as trial
from followups import row
from width_study import read

t, fit, stack = trial.t, trial.fit, trial.stack
d = fit.d


def report(teacher):
    if not fit.DONE.is_file():
        return []
    data = fit.records()
    stats = fit.summary(data)
    size = data["files"][fit.STATE]["bytes"]
    lines = [
        "### Can a down projection correct the state passed to the next layer?",
        "",
        f"The [rank-eight fits](ACTIVATIONS.md#can-a-down-projection-correct-errors-arriving-from-earlier-layers) add {fit.PARAMS:,} parameters and {size:,} bytes to the {d.packed()['bytes']:,}-byte model. All four use the same input directions. State targets the full outgoing residual. Branch targets only the feed-forward contribution. Reverse changes the sign of the input correction. Permuted rearranges the output coordinates of the state fit.",
        "",
        "These estimates use each recorded compressed input separately, with all earlier layers unchanged. Add the predicted adapter displacement to the native output before computing relative squared error against the native parent. The held set has 256 histories. Change columns use differences within pairs. Each column averages 26 layer ratios. Earlier fixed-input code comparisons replay both branches in floating point, so their reference values differ slightly.",
        "",
        row("Adapter", "Target measured", *fit.fixed.metrics.GPU_KINDS),
        "|---|---|" + "---:|" * 8,
    ]
    for k, values in stats.items():
        for name, cols in zip(("Branch", "Outgoing"), values, strict=True):
            lines.append(row(k, name, *(f"{v:.6f}" for v in cols)))
    lines.append("")
    if not stack.DONE.is_file():
        return lines
    stacks = stack.records()
    if trial.marker(stack.ZERO, "tools").exists():
        lines.extend(searches(teacher, stacks))
    if trial.marker(fit.STATE, "reserve").exists():
        lines.extend(reasoning())
    return lines


def searches(teacher, stacks):
    from collections import Counter

    import dense_report

    baseline = t.checked(d.PACKED, "tools")
    source = read(t.marker(d.PACKED, "tools"))
    short, long = teacher()
    lines = [
        "### Do outgoing corrections preserve actual searches?",
        "",
        f"The combined adapter stores {stack.PARAMS:,} parameters in {stacks[stack.ZERO]['bytes']:,} bytes, including the frozen search adapter. Each student gets 24 tokens per action. The teacher completed {len(short['search'])} searches at that budget and {len(long['search'])} with deliberation. The reading control supplies the evidence. Changes compare with the zero-correction file in the same combined layout. The original and reloaded rows use only the earlier search adapter.",
        "",
        "| File | Search /192 | Gained | Lost | Missed teacher 24 | Missed teacher 768 | Read /48 | Gained | Lost | Missed teacher 768 | Seconds | MiB |",
        "|---|" + "---:|" * 11,
    ]
    zero = trial.checked(stack.ZERO, "tools")
    stages = []
    for k in ("original", *trial.PANELS["tools"]):
        if k == "original":
            score, doc = baseline, source
        else:
            if not trial.marker(k, "tools").exists():
                break
            score, doc = trial.checked(k, "tools"), read(trial.marker(k, "tools"))
        s, r = score["search"], score["reading"]
        values = doc["data"]
        reasons = dense_report.diagnostic(values, s)
        counts = Counter(reasons[z] for z in zero["search"] - s)
        if sum(counts[v] for v in dense_report.FAIL) != len(zero["search"] - s):
            raise ValueError("Incomplete breakdown")
        stages.append(row(k, *(counts[v] for v in dense_report.FAIL)))
        lines.append(
            row(
                k,
                len(s),
                len(s - zero["search"]),
                len(zero["search"] - s),
                len(short["search"] - s),
                len(long["search"] - s),
                len(r),
                len(r - zero["reading"]),
                len(zero["reading"] - r),
                len(long["reading"] - r),
                f"{sum(values[k]['seconds'] for k in ('first', 'second')):.1f}",
                f"{sum(values['buffers'].values()):,.2f}",
            )
        )
    same = t.replay(source, "direct") == t.replay(
        read(trial.marker(stack.ZERO, "tools")), "direct"
    )
    lines += [
        "",
        (
            "Repacking the tool weights with zero correction reproduced all recorded actions exactly."
            if same
            else "Repacking the tool weights with zero correction changed some recorded actions. Compare each correction with out-zero."
        ),
        "",
    ]
    if trial.marker(trial.RESET, "tools").exists():
        lines += [
            "Reloading the original search adapter reproduced all original action records exactly.",
            "",
        ]
    return [
        *lines,
        "First failure on previously successful searches lost against out-zero. Answer includes incorrect verdicts and citations after the correct requests.",
        "",
        "| File | First request | Later request | Extra request | Answer | Missing or invalid |",
        "|---|---:|---:|---:|---:|---:|",
        *stages,
        "",
    ]


def reasoning():
    teacher = t.groups(read(t.TEACHER), t.L.spec("teacher", "ordinary"))
    base = t.checked(d.PACKED, "reserve")
    lines = [
        "### Does the rank-eight edit transfer to unaided reasoning?",
        "",
        "The adapter here contains only the down correction. This is the 768-token development panel. Both variants of a question must be correct. Changes compare with the same unadapted uniform file.",
        "",
        "| File | Domain | Solved | Gained | Lost | Missed teacher | Seconds | MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in trial.PANELS["reserve"]:
        if not trial.marker(k, "reserve").exists():
            break
        score = trial.checked(k, "reserve")
        doc = read(trial.marker(k, "reserve"))
        for label in (
            "unaided",
            "balance",
            "order",
            "grid",
            "logic",
            "riddle",
            "rule",
            "evidence",
            "games",
        ):
            a = score[label]
            lines.append(
                row(
                    k,
                    label,
                    len(a),
                    len(a - base[label]),
                    len(base[label] - a),
                    len(teacher[label] - a),
                    f"{sum(x for x, _ in doc['calls']):.1f}",
                    f"{sum(doc['buffers'].values()):,.2f}",
                )
            )
    return [*lines, ""]
