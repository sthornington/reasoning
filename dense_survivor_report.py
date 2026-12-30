"""Aggregate the three predictive fits, their costs, and their paired losses."""

from statistics import mean

import dense_recover_report as previous
import dense_survivor_trial as u
from followups import row
from width_study import read

s, v, p = u.s, u.v, u.p


def passed(data, counts):
    return all(
        counts[u.key(k, s.LIVE)] > counts[u.key(k, other)]
        and all(
            data[u.key(k, s.LIVE)][group][1] < data[u.key(k, other)][group][1]
            for group in u.m.SETS
        )
        for k in u.LAYOUTS
        for other in (s.WIDE, s.LEVEL)
    )


def rows(mode):
    for k in u.LAYOUTS:
        for arm in u.ORDER:
            if not u.marker(k, arm, mode).exists():
                return
            yield k, arm


def report(teachers):
    if not s.DONE.exists():
        return []
    data = s.records()["losses"]
    native = u.errors() if u.DONE.exists() else {}
    scores = []
    for k in u.LAYOUTS:
        for arm in u.ORDER:
            name = u.key(k, arm)
            local = (
                [f"{mean(x[j] for x in data[s.key(k, arm)]):.5f}" for j in (0, 1)]
                if arm in s.ARMS
                else ["—"] * 2
            )
            final = (
                [f"{x:.5f}" for g in u.m.SETS for x in native[name][g]]
                if native
                else ["—"] * 4
            )
            scores.append(row(k, arm, *local, *final))
    lines = [
        "### Did the compact inputs help preserve paired differences?",
        "",
        "The [predictive fits](ACTIVATIONS.md#can-the-surviving-channels-predict-what-is-missing-on-their-own-inputs) target the same missing contribution at the same positions in 512 histories. Wide uses the surviving channels as measured in the wider parent. Live takes them from the compact file running without any repairs. Levels also uses compact inputs and omits the paired differences from fitting. Each method fits both matrices for 28 directions inside a seeded 224-dimensional input subspace using ridge regression. The original four tool factors stay fixed.",
        "",
        "Branch compares the predicted missing contribution with the actual deleted contribution on the same 256 compact histories, divided by wider branch energy and averaged over layers. These estimates use decoded weights and native inputs at the last position. Check and Reasoning use the final residual in an independent run of each complete file on those histories and the separate 224 prompts. Changes compare differences within pairs. Lower is better.",
        "",
        "| Layout | Fit | Branch | Changes | Check | Changes | Reasoning | Changes |",
        "|---|---|" + "---:|" * 6,
        *scores,
        "",
    ]
    if not native:
        return lines
    lines.extend(["Reopening each uncorrected file reproduced all 480 traces.", ""])
    if not any(rows(v.TOOLS)):
        return lines
    teacher = teachers()[1]
    parent = v.checked(p.BASE, v.TOOLS)
    counts = {}
    actions = []
    costs = []
    for k, arm in rows(v.TOOLS):
        name = u.key(k, arm)
        x = u.checked(name, v.TOOLS)
        counts[name] = len(x["search"])
        actions.append(
            row(
                name,
                *(
                    z
                    for g in ("search", "reading")
                    for z in (
                        len(x[g]),
                        len(x[g] - parent[g]),
                        len(parent[g] - x[g]),
                        len(teacher[g] - x[g]),
                        len(x[g] - teacher[g]),
                    )
                ),
            )
        )
        data = read(u.marker(k, arm, v.TOOLS))["data"]
        costs.append(
            row(
                name,
                *(f"{x:,}" for x in previous.performance(k)),
                f"{sum(data['buffers'].values()):,.2f}",
                f"{sum(data[g]['seconds'] for g in ('first', 'second')):.2f}",
            )
        )
    lines.extend(
        [
            f"The wider student solved {len(parent['search'])} searches and {len(parent['reading'])} readings. The 120B teacher solved {len(teacher['search'])} and {len(teacher['reading'])}. Gained and lost compare with the student. Missed and extra compare with the teacher. Students get 24 tokens per action and the teacher gets up to 768.",
            "",
            "| File | Search /192 | Gained | Lost | Missed | Extra | Read /48 | Gained | Lost | Missed | Extra |",
            "|---|" + "---:|" * 10,
            *actions,
            "",
            "Costs include the adapter. Allocated buffers and generation time cover one run over the two local catalogs.",
            "",
            "| File | Parameters | Bytes | Buffers MiB | Seconds |",
            "|---|" + "---:|" * 4,
            *costs,
            "",
        ]
    )
    if len(counts) == len(u.ORDER) * len(u.LAYOUTS):
        result = "passed" if passed(native, counts) else "failed"
        lines.extend(
            [
                f"The test requiring Live to beat both controls on final paired changes and searches across both layouts {result}. The reopened files reproduced all original actions.",
                "",
            ]
        )
    if not any(rows(v.THINK)):
        return lines
    inputs = v.h.dataset()
    xs = {
        v.h.TEACHER: v.h.checked(v.h.TEACHER, inputs),
        p.BASE: v.checked(p.BASE, v.THINK, inputs=inputs),
    }
    costs = []
    for k, arm in rows(v.THINK):
        name = u.key(k, arm)
        xs[name] = u.checked(name, v.THINK, inputs=inputs)
        doc = read(u.marker(k, arm, v.THINK))
        costs.append(
            row(
                name,
                f"{sum(doc['buffers'].values()):,.2f}",
                f"{sum(a for a, _ in doc['calls']):.1f}",
                sum(z for _, g in doc["calls"] for z, _ in g),
            )
        )
    lines.extend(
        [
            "Each file has 768 tokens per turn on the same 96 unaided pairs, 16 evidence pairs and 24 games. Both answers must be correct. A and B are separate draws. Gained and lost compare with the wider parent. Missed and extra compare with the teacher.",
            "",
            "| File | Skill | A | B | Both | Gained | Lost | Missed | Extra |",
            "|---|---|" + "---:|" * 7,
            *previous.cumulative(("unaided", *v.h.UNAIDED, "evidence", "games"), xs),
            "",
            "| File | Buffers MiB | Seconds | Tokens |",
            "|---|---:|---:|---:|",
            *costs,
            "",
        ]
    )
    return lines
