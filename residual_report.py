"""Aggregate activation diagnostics, then actual matched file comparisons."""

from statistics import mean, median

import bit_cpu as cpu
import bit_cpu_report as single
import ffn_residual as r
import live_reserve as live
import residual_bench as benchmark
import residual_deploy as deploy
import residual_probe as probe
from followups import row
from logic_report import compare_retention, live_scores
from prefix_report import direct
from reasoning_guard_report import TITLES
from width_study import read


def corrections(records):
    layers = {k: v["layers"] for k, v in records.items()}
    rows = []
    for k, title in r.ARMS.items():
        items = layers[k]
        share = median(a["covered"] for a in items)
        if any(
            a["calibration"] != b["calibration"]
            or a["before"] != b["before"]
            or (k != "random" and a["selection"] != b["selection"])
            for a, b in zip(items, layers["pad"], strict=True)
        ):
            raise ValueError("Unmatched corrections")
        rows.append(
            row(
                title,
                "–" if k == "pad" else f"{share:.2%}",
                f"{median(a['gain'] for a in items):.3e}",
                sum(a["gain"] > 0 for a in items),
                *[
                    "–"
                    if arm == k
                    else sum(
                        a["gain"] > b["gain"]
                        for a, b in zip(items, layers[arm], strict=True)
                    )
                    for arm in ("random", "ranked")
                ],
            )
        )
    return rows


def paired_probe():
    from contrast_report import contrasts

    if not probe.MARKER.is_file():
        return []
    results = probe.verified(read(probe.MARKER))
    rows = []
    for k, title in r.ARMS.items():
        for i in range(len(probe.SEEDS)):
            s = slice(i * probe.NPAIR, (i + 1) * probe.NPAIR)
            sub = results[k][s]
            improved = sum(
                a[0] < b[0] for a, b in zip(sub, results["pad"][s], strict=True)
            )
            rows.append(
                row(
                    title,
                    i + 1,
                    *(f"{mean(t[j] for t in sub):.5f}" for j in (2, 1, 0)),
                    improved if k != "pad" else "–",
                )
            )
    return [
        "### Did the corrections preserve the response to a changed premise?",
        "",
        "On each panel of 16 new pairs we crossed each question with both versions of the original model’s generated work. Distance is total variation from the original on individual questions. Change measures the error in the response to a changed premise. Focus restricts it to the four most sensitive positions per prefix. Lower is better. Improved counts pairs with smaller focus error than empty slots.",
        "",
        "| File | Panel | Distance | Change | Focus | Improved /16 |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *contrasts(
            results,
            r.ARMS,
            [
                ("pad", "ranked"),
                ("random", "ranked"),
                ("random", "fit"),
                ("ranked", "fit"),
            ],
        ),
        "This probe uses weights decoded into BF16. The output interventions and physical weight changes had identical logits. We verified both rollbacks. These are controlled comparisons on supplied work. Autonomous tests use the actual files.",
        "",
    ]


def runtime():
    if not benchmark.DEST.exists():
        return []
    records = benchmark.checked(read(benchmark.DEST), benchmark.spec())
    rows = []
    for k, title in cpu.CORRECTIONS.items():
        a, b = (v for v in records if v["file"] == k)
        rows.append(
            row(
                title,
                f"{a['peak']:,.1f}",
                f"{b['peak']:,.1f}",
                f"{a['seconds']:.3f}",
                f"{b['seconds']:.3f}",
            )
        )
    return [
        "### What did the repacked files cost to run?",
        "",
        f"Each file ran twice on three GB10 CPU threads with the second pass in reverse order. Each server started fresh and warmed up once. The timed request included the same {records[0]['count']} uncached prompt tokens and {benchmark.LIMIT} generated tokens. Peak resident memory is the Linux process high-water mark and includes mapped pages. These two observations per file were taken under concurrent load.",
        "",
        "| File | First peak MiB | Second peak MiB | First seconds | Second seconds |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def depth_retention(prior, current):
    if len(prior) != 180 or [q["uid"] for q in prior] != [q["uid"] for q in current]:
        raise ValueError("Unmatched routes")

    def sets(rows):
        right = {i for i, v in enumerate(rows) if v["right"]}
        return [
            *({i for i in right if i // 3 % 3 == j} for j in range(3)),
            {j for j in range(60) if all(i in right for i in range(j * 3, j * 3 + 3))},
        ]

    return [
        (len(a & b), len(a - b), len(b - a))
        for a, b in zip(sets(prior), sets(current), strict=True)
    ]


def individual():
    totals = []
    joint = []
    changes = []
    detail = []
    for part in reversed(cpu.PARTS):
        trials = {}
        for k, title in cpu.CORRECTIONS.items():
            dest = cpu.path(k, part)
            if not dest.is_file():
                continue
            answers = cpu.checked(read(dest), cpu.plan(k, part))
            trials[k] = answers
            stats = single.counts(answers)
            totals.append(
                row(
                    part, title, *stats[1:], f"{sum(a['elapsed'] for a in answers):.1f}"
                )
            )
        joint.extend(single.joint_rows(part, trials, "repair-parent", cpu.CORRECTIONS))
        for src in ("repair-parent", "repair-pad", "repair-ranked"):
            for dst, current in trials.items():
                if (
                    src not in trials
                    or dst == "repair-parent"
                    or src == dst
                    or (src == "repair-ranked" and dst != "repair-fit")
                ):
                    continue
                changes.append(
                    row(
                        part,
                        cpu.CORRECTIONS[src],
                        cpu.CORRECTIONS[dst],
                        *single.paired(trials[src], current),
                    )
                )
                if src == "repair-parent":
                    for title, counts in zip(
                        ("Two steps", "Four steps", "Six steps", "Full triples"),
                        depth_retention(trials[src], current),
                        strict=True,
                    ):
                        detail.append(row(part, cpu.CORRECTIONS[dst], title, *counts))
    if not totals:
        return []
    out = [
        "### Which direct answers survive repacking?",
        "",
        "Fresh and repeat use the same three-token protocol and 20 families per panel as the [3.43B comparisons](#do-precision-choices-survive-a-single-user-export). The parent here is the 3.22B student. Seconds sum single-request generation times on three CPU threads during other research. These timings include contention.",
        "",
        "| Panel | File | Finished /180 | Exact /180 | Triples /60 | Two steps /60 | Four /60 | Six /60 | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *totals,
        "",
    ]
    if changes:
        out += [
            "Here we follow each original success and resample whole families for the exploratory 95% intervals.",
            "",
            "| Panel | From | To | Kept | Lost | New | Net pp | 95% interval, pp |",
            "|---|---|---|---:|---:|---:|---:|---|",
            *changes,
            "",
        ]
    if detail:
        out += [
            "The exploratory depth breakdown follows correct answers from the original 3.22B file. Full triples count groups in which all three starting letters led to correct replies.",
            "",
            "| Panel | File | Test | Kept | Lost | New |",
            "|---|---|---|---:|---:|---:|",
            *detail,
            "",
        ]
    return out + single.joint_table(
        joint, "Does repacking preserve responses to both instructions?", "3.22B Q4"
    )


def deployment():
    direct_rows = []
    long_rows = []
    skills = []
    t = deploy.trace
    parent = None
    for role, arm in deploy.ROLES.items():
        if not t.tool.done(role).is_file():
            continue
        if parent is None:
            parent = direct(t.config("source"), t.tag("source"), r.SOURCE)
        cfg = deploy.config(arm)
        measured = direct(cfg, role, r.SOURCE, r.fmt(arm))
        for task, original in parent.items():
            new = measured[task]
            direct_rows.append(
                row(
                    r.ARMS[arm],
                    task,
                    len(original),
                    len(new),
                    len(original & new),
                    len(original - new),
                    len(new - original),
                )
            )
        if not live.path(role, "reserve").is_file():
            continue
        baseline = live_scores("core", "reserve")[0]
        teacher = live_scores("teacher", "ordinary")[0]
        actual, data = live_scores(role, "reserve")
        report = compare_retention(baseline, actual, teacher)
        for skill, scores in report.items():
            skills.append(row(r.ARMS[arm], TITLES[skill], *scores))
        pairs = [sum(a[i] for k, a in report.items() if k != "game") for i in range(4)]
        long_rows.append(
            row(
                r.ARMS[arm],
                *pairs,
                *report["game"][:4],
                f"{sum(t for t, _ in data['calls']):.1f}",
                f"{sum(data['buffers'].values()):,.0f}",
            )
        )
    if not direct_rows:
        return []
    out = [
        "### Can a smaller file still use the same tools?",
        "",
        "The original 3.22B file and all corrections use the same 24-token limits. Read supplies the evidence. Search requires autonomous selection.",
        "",
        "| File | Task | Original | After | Kept | Lost | New |",
        "|---|---|---:|---:|---:|---:|---:|",
        *direct_rows,
        "",
    ]
    if long_rows:
        out += [
            "Both students use the 768-token deadline. Kept, lost and new compare against the original Q4 file. Missed counts teacher successes absent from the new file. Seconds sum generation calls. MiB sums the model, cache and compute buffers.",
            "",
            "| File | Pairs kept | Lost | New | Missed | Games kept | Lost | New | Missed | Seconds | GPU MiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *long_rows,
            "",
            "| File | Skill | Kept | Lost | New | Missed | Teacher solved and lost | Teacher solved and gained |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *skills,
            "",
        ]
    return out


def report():
    if not r.DONE.is_file():
        return []
    data = {k: r.verified(k) for k in r.ARMS}
    parent = read(r.PARENT.with_suffix(".json"))
    new = data["pad"]
    return [
        "## Can unused channel slots carry a correction?",
        "",
        "The 3.22B Q4 file uses 13 eight-bit and 13 five-bit feed-forward output projections. We [repacked these projections](ACTIVATIONS.md#can-spare-channels-correct-compression-error) using Q3_K. Each layer now has room for 96 duplicate channels. Empty slots have zero output weight. Every other tensor outside the three feed-forward matrices is byte-identical to the parent.",
        "",
        "| File | Text parameters | File bytes | Saved |",
        "|---|---:|---:|---:|",
        row("Original", f"{parent['parameters']:,}", f"{parent['bytes']:,}", "–"),
        row(
            "Each correction or control",
            f"{new['parameters']:,}",
            f"{new['bytes']:,}",
            f"{1 - new['bytes'] / parent['bytes']:.2%}",
        ),
        "",
        "The 65,536 calibration positions came from the original dense ancestor before narrowing and tuning. Share estimates how much of the activity-weighted error sits in the chosen channels, ignoring correlations. Gain is the predicted reduction in mean squared output error from adding the correction, including correlations. The table gives medians across 26 layers and counts strict wins over each control. These measurements reuse the fitting data.",
        "",
        "| File | Share | Gain | Improved /26 | Beat random | Beat ranked |",
        "|---|---:|---:|---:|---:|---:|",
        *corrections(data),
        "",
        *runtime(),
        *paired_probe(),
        *individual(),
        *deployment(),
    ]
