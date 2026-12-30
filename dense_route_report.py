"""Aggregate compact rank-four input correction, native mediation and behavior."""

from statistics import mean

import dense_recover_report as previous
import dense_route_trial as u
from followups import row
from width_study import read

a, v, f, p = u.a, u.v, u.f, u.p


def projection(data, k, arm):
    return [mean(q[j] for q in data["checks"][f.key(k, arm)]) for j in range(4)]


def wins(data, solved=None):
    return all(
        projection(data, k, f.LIVE)[1] < projection(data, k, other)[1]
        and (solved is None or solved[k, f.LIVE] > solved[k, other])
        for k in f.LAYOUTS
        for other in (f.RAW, f.WIDE, f.REVERSE)
    )


def fit_table(data):
    rows = []
    for k in f.LAYOUTS:
        for arm in f.ARMS:
            rows.append(row(k, arm, *(f"{j:.5f}" for j in projection(data, k, arm))))
    verdict = "passed" if wins(data) else "failed"
    return [
        "### Did the four search directions survive pruning?",
        "",
        f"We removed the unused slots and layers from the [search adapter](ACTIVATIONS.md#do-the-search-adapter-inputs-still-mean-the-same-thing-after-pruning). The compact deployment now stores {p.PARAMS + f.COUNT:,} parameters in {p.SIZE + data['bytes']:,} bytes. The adapter accounts for {f.COUNT:,} parameters in {data['bytes']:,} bytes. The output factors at all 16 active layers are unchanged.",
        "",
        "Restricted retains the original input rows for the channels left after the cut. Off zeros these rows. Wide refits them on the wider model’s surviving features. Live uses the compact file’s own inputs. Reverse subtracts the Live change instead of adding it. The target is the original four coordinates in the wider model. Each fit uses 512 training histories.",
        "",
        "The checks use the same uncorrected compact activations from 256 other histories. Levels and Changes compare squared errors to the energy of the wider coordinates at the final position, with equal weight for each history type. Tools counts only the 64 tool histories. Edit gives the relative norm of the change in the input weights. Each column averages 16 layers.",
        "",
        "| Cut | Fit | Levels | Changes | Tools | Edit |",
        "|---|---|" + "---:|" * 4,
        *rows,
        "",
        f"The prediction that Live would reduce paired error against all three comparison files in both layouts {verdict}.",
        "",
    ]


def probes():
    data = u.metrics()
    rows = []
    for k in f.LAYOUTS:
        for arm in a.ARMS:
            hits, gain, loss, z = data[k][arm]
            rows.append(
                row(
                    k,
                    arm,
                    hits,
                    gain,
                    loss,
                    *(
                        x
                        for r in z
                        for x in (f"{r[0]:.2%}", f"{r[1]:.5f}", f"{r[2]:.5f}")
                    ),
                )
            )
    return [
        "### Can restoring the search coordinates recover the wider computation?",
        "",
        f"Transplant borrows four activations at every evaluated position of 16 layers from the wider student. Self replaces them with the restricted file’s recorded values. The wider model reproduced all original traces. Self and Restore reproduced all restricted traces. The other rows run independently. The first token of the expected action was top ranked on {data['wide']} of 64 tool histories in the wider model. Gained and lost compare to that result. A correct first token is only part of a complete action.",
        "",
        "Recovery measures the reduction in squared distance to the wider final residual relative to Restricted, pooled across prompts. Levels and changes use separate normalization for each family. Check covers 256 histories. Reasoning covers 224 prompts from two draws.",
        "",
        "| Cut | Fit | Token /64 | Gained | Lost | Check recovery | Levels | Changes | Reasoning recovery | Levels | Changes |",
        "|---|---|" + "---:|" * 9,
        *rows,
        "",
    ]


def available(mode):
    for k in f.LAYOUTS:
        for arm in u.ORDER:
            file = u.marker(k, arm, mode)
            # The queue can prioritize matched deployments ahead of other arms.
            if file.exists():
                yield k, arm, file


def tools(teachers, data):
    parent = v.checked(p.BASE, v.TOOLS)
    teacher = teachers()[1]
    rows = []
    costs = []
    solved = {}
    for k, arm, file in available(v.TOOLS):
        key = u.key(k, arm)
        result = u.checked(key, v.TOOLS)
        solved[k, arm] = len(result["search"])
        d = read(file)["data"]
        costs.append(
            row(
                key,
                f"{sum(d['buffers'].values()):,.2f}",
                f"{sum(d[g]['seconds'] for g in ('first', 'second')):.2f}",
            )
        )
        rows.append(
            row(
                key,
                *(
                    x
                    for g in ("search", "reading")
                    for x in (
                        len(result[g]),
                        len(result[g] - parent[g]),
                        len(parent[g] - result[g]),
                        len(teacher[g] - result[g]),
                        len(result[g] - teacher[g]),
                    )
                ),
            )
        )
    lines = [
        "### Did recalibration restore independent tool use?",
        "",
        f"The wider student completed {len(parent['search'])} searches and {len(parent['reading'])} readings. The 120B teacher completed {len(teacher['search'])} and {len(teacher['reading'])}. Students have 24 tokens per action. The teacher has up to 768. Gained and lost compare with the wider student. Missed and extra compare with the teacher.",
        "",
        "| File | Search /192 | Gained | Lost | Missed | Extra | Read /48 | Gained | Lost | Missed | Extra |",
        "|---|" + "---:|" * 10,
        *rows,
        "",
        "Buffers are allocations. Seconds sum generation calls over both local catalogs once.",
        "",
        "| File | Buffers MiB | Seconds |",
        "|---|---:|---:|",
        *costs,
        "",
    ]
    if len(solved) == len(u.ORDER) * len(f.LAYOUTS):
        verdict = "passed" if wins(data, solved) else "failed"
        lines.extend(
            [
                f"The joint screen on paired coordinate errors and independent searches {verdict}. Reopening both restricted adapters reproduced every recorded action.",
                "",
            ]
        )
    return lines


def reasoning():
    h = v.h
    panel = h.dataset()
    scores = {
        h.TEACHER: h.checked(h.TEACHER, panel),
        p.BASE: v.checked(p.BASE, v.THINK, inputs=panel),
    }
    costs = []
    for k, arm, file in available(v.THINK):
        key = u.key(k, arm)
        scores[key] = u.checked(key, v.THINK, inputs=panel)
        d = read(file)
        costs.append(
            row(
                key,
                f"{sum(d['buffers'].values()):,.2f}",
                f"{sum(a for a, _ in d['calls']):.1f}",
                sum(n for _, g in d["calls"] for n, _ in g),
            )
        )
    return [
        "### Which reasoning skills survived the rank-four edit?",
        "",
        "All files use 768 tokens per turn on the same two draws with 96 unaided pairs, 16 supplied evidence pairs and 24 games. Pairs require both answers right. Gained and lost compare to the wider parent. Missed and extra compare to the teacher.",
        "",
        "| File | Skill | A | B | Both | Gained | Lost | Missed | Extra |",
        "|---|---|" + "---:|" * 7,
        *previous.cumulative(("unaided", *h.UNAIDED, "evidence", "games"), scores),
        "",
        "| File | Buffers MiB | Seconds | Tokens |",
        "|---|---:|---:|---:|",
        *costs,
        "",
    ]


def report(teachers):
    if not f.DONE.exists():
        return []
    data = f.records()
    lines = fit_table(data)
    if u.DONE.exists():
        lines.extend(probes())
    if any(available(v.TOOLS)):
        lines.extend(tools(teachers, data))
    if any(available(v.THINK)):
        lines.extend(reasoning())
    return lines
