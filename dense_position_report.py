"""Publish aggregate results for the block 2 interventions and position controls."""

from statistics import mean

import dense_position_metrics as m
import dense_recover_report as prior
from followups import row
from width_study import read

t = m.t
n, e, f, v, p = t.n, t.e, t.f, t.v, t.p


def local():
    scores = f.files()["scores"]
    rows = []
    for k in e.LAYOUTS:
        for fit in (f.REFERENCE, f.ALL, f.ZERO):
            whole = [mean(q[fit][i] for q in scores[k]) for i in range(3)]
            rows.append(
                row(k, fit, *(f"{u:.6f}" for u in (*scores[k][2][fit], *whole)))
            )
    return [
        "### Did fitting earlier tokens change the repair?",
        "",
        "The original down projection runs at every token but learned from final positions alone. We [refitted 28 output columns](ACTIVATIONS.md#can-a-repair-trained-across-the-prompt-survive-its-own-outputs) using the same 512 histories. The context fit reconstructs the missing contribution at five earlier positions as well as the final one. The zero control targets no repair at earlier positions. All three use the same retained channels, input factors and four tool columns. Every adapter was read back and checked at the same byte count.",
        "",
        "These are squared reconstruction errors on 256 check histories with original inputs supplied to each branch. Each value is relative to the branch output at the corresponding position. Other averages four positions between the first and last. Mean averages the 25 layers that run at all positions. The last layer is unchanged.",
        "",
        "| Layout | Fit | Block 2 last | First | Other | Mean last | First | Other |",
        "|---|---|" + "---:|" * 6,
        *rows,
        "",
    ]


def residual(stage):
    data = m.checked(stage)
    probe = stage == m.PROBE
    rows = []
    for k, records in data.items():
        for arm in m.arms(stage):
            for group in m.SETS:
                recover, attention, level, paired = records[arm][group]
                cells = [k, arm, group]
                if probe:
                    cells.append(f"{recover:.2%}")
                rows.append(
                    row(*cells, *(f"{x:.5f}" for x in (attention, level, paired)))
                )
    if probe:
        verdict = "passed" if m.meets_position(data) else "failed"
        intro = [
            "### Which positions changed the next attention step?",
            "",
            "The donor runs the compact model with the block 2 repair off. The recipient runs the fully fitted compact model. We [replace the residual after block 2](ACTIVATIONS.md#does-the-block-2-error-reach-attention-through-earlier-tokens) at selected positions only. Preceding includes the first token and all interior tokens. Replacing every position reproduced the entire donor trace. Reopening without intervention reproduced the fitted trace.",
            "",
            "Recovery measures how much of the squared distance to the donor disappears at the last position immediately after the next attention step. It can be negative. Attention and both final errors use the wider parent as their reference. Check covers the 256 discovery histories. Reasoning covers 224 prompts outside fitting and discovery. Final errors average separate ratios for each history type or each skill in each draw. Changes compare matched differences within each group.",
            "",
            "| Layout | Replacement | Set | Recovery | Attention | Final levels | Final changes |",
            "|---|---|---|" + "---:|" * 4,
        ]
        note = f"The prediction that preceding positions would recover at least 75% and beat the final position alone in all four comparisons {verdict}. This diagnostic supplies hidden states from a second run."
    else:
        verdict = "passed" if m.improves(data) else "failed"
        intro = [
            "### Did the exported weights correct the full computation?",
            "",
            "These files run independently. Block2 refits only that block with the context objective. Donor disables its repair. Reopen restores the original last-position fit. Both controls reproduced their complete traces on all 480 prompts. The reference and denominators are the same as in the position intervention.",
            "",
            "| Layout | Fit | Set | Attention | Final levels | Final changes |",
            "|---|---|---|" + "---:|" * 3,
        ]
        note = f"The test requiring context to reduce both final errors against both zero and reopen in every comparison {verdict}."
    return [*intro, *rows, "", note, ""]


def evaluated(mode):
    for k in e.LAYOUTS:
        for arm in t.ARMS:
            if not t.marker(k, arm, mode).is_file():
                return
            yield k, arm


def tools(teachers):
    base = v.checked(p.BASE, v.TOOLS)
    gold = teachers()[1]
    rows = []
    costs = []
    solved = {}
    for k, arm in evaluated(v.TOOLS):
        x = t.checked(t.arm_name(k, arm), v.TOOLS)
        solved[k, arm] = len(x["search"])
        d = read(t.marker(k, arm, v.TOOLS))["data"]
        costs.append(
            row(
                k,
                arm,
                *(f"{z:,}" for z in prior.performance(k)),
                f"{sum(d['buffers'].values()):,.2f}",
                f"{sum(d[g]['seconds'] for g in ('first', 'second')):.2f}",
            )
        )
        rows.append(
            row(
                k,
                arm,
                *(
                    j
                    for name in ("search", "reading")
                    for j in (
                        len(x[name]),
                        len(x[name] - base[name]),
                        len(base[name] - x[name]),
                        len(gold[name] - x[name]),
                        len(x[name] - gold[name]),
                    )
                ),
            )
        )
    lines = [
        "### Could the new files finish searches?",
        "",
        f"The parent completed {len(base['search'])} searches and {len(base['reading'])} readings. The 120B teacher completed {len(gold['search'])} and {len(gold['reading'])}. Students have 24 tokens per action and the teacher has up to 768. Gained and lost compare with the parent. Missed and extra compare with the teacher. All models use the same local catalogs.",
        "",
        "| Layout | Fit | Search /192 | Gained | Lost | Missed | Extra | Reading /48 | Gained | Lost | Missed | Extra |",
        "|---|---|" + "---:|" * 10,
        *rows,
        "",
        "The files include the adapter. Runtime buffers are allocations. Seconds sum generation calls over the two catalogs in a single run.",
        "",
        "| Layout | Fit | Parameters | Bytes | Buffers MiB | Seconds |",
        "|---|---|" + "---:|" * 4,
        *costs,
        "",
    ]
    if len(solved) == len(e.LAYOUTS) * len(t.ARMS):
        ok = m.improves(m.checked(m.REFIT)) and all(
            solved[k, f.ALL] > solved[k, other]
            for k in e.LAYOUTS
            for other in (n.RESET, f.ZERO)
        )
        verdict = "passed" if ok else "failed"
        lines.extend(
            [
                f"The joint prediction for final residuals and completed searches {verdict}. Restoring each original fit reproduced every search and reading action.",
                "",
            ]
        )
    return lines


def reasoning():
    h = v.h
    inputs = h.dataset()
    results = {
        h.TEACHER: h.checked(h.TEACHER, inputs),
        p.BASE: v.checked(p.BASE, v.THINK, inputs=inputs),
    }
    times = []
    for k, arm in evaluated(v.THINK):
        key = t.arm_name(k, arm)
        results[key] = t.checked(key, v.THINK, inputs=inputs)
        doc = read(t.marker(k, arm, v.THINK))
        times.append(
            row(
                key,
                f"{sum(doc['buffers'].values()):,.2f}",
                f"{sum(a for a, _ in doc['calls']):.1f}",
                sum(z for _, g in doc["calls"] for z, _ in g),
            )
        )
    return [
        "### Did the position fits preserve reasoning and play?",
        "",
        "All models have 768 tokens per reply. The two draws contain 96 unaided pairs, 16 supplied evidence pairs and 24 games. Pairs require two correct answers. Gained and lost compare to the parent. Missed and extra compare to the 120B teacher. The parent and teacher rows repeat the original comparison for reference.",
        "",
        "| File | Skill | A | B | Both | Gained | Lost | Missed | Extra |",
        "|---|---|" + "---:|" * 7,
        *prior.cumulative(("unaided", *h.UNAIDED, "evidence", "games"), results),
        "",
        "| File | Buffers MiB | Generation seconds | Tokens |",
        "|---|---:|---:|---:|",
        *times,
        "",
    ]


def report(teachers):
    if not f.DONE.exists():
        return []
    lines = local()
    for stage in m.STAGES:
        if not m.file(stage).exists():
            return lines
        lines.extend(residual(stage))
    if any(evaluated(v.TOOLS)):
        lines.extend(tools(teachers))
    if any(evaluated(v.THINK)):
        lines.extend(reasoning())
    return lines
