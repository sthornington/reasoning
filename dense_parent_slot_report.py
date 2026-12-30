"""Report whether the frozen change complements Dual on complete decisions."""

import dense_parent_slot as u
import dense_turn_broad_report as broad
from followups import row
from width_study import read

h, m, b, p = u.h, u.m, u.b, u.p
TITLE = "### Does the frozen direction also work in Dual?"


def openings(data):
    u.verify_counts(data)
    return [
        "The native decoder reopens Dual after all three exports and must repeat its choices. The target is a work opening. On the remaining histories any change in the next token counts as a disturbance.",
        "",
        "| Histories | File | Cases | Target in Dual | Target after | Changed choices |",
        "|---|---|---:|---:|---:|---:|",
        *[
            row(k, arm, n, *data[k][arm])
            for k, n in u.w.SPLITS.items()
            for arm in u.ARMS
        ],
        "",
    ]


def tools(teachers):
    pairs = broad.pairs
    panels = {k: pairs.keys(k, read(pairs.g.h.x.h.SNAPSHOT)) for k in pairs.TESTS}

    def score(values):
        return {
            **values,
            **{
                k + " pairs": pairs.paired(group, values[k])
                for k, group in panels.items()
            },
        }

    reference = score(h.BASE.checked(h.BASE.key(b.K, b.DUAL), u.TOOLS))
    calls = u.v.t.replay(read(h.original()), "direct")
    targets = [score(x) for x in teachers()]
    rows, costs = [], []
    for arm in (*u.ARMS, u.RESET):
        path = u.marker(arm, u.TOOLS)
        if not path.exists():
            continue
        values = score(u.tool_results(arm))
        doc = read(path)
        changes = broad.different(calls, u.v.t.replay(doc, "direct"))
        data = doc["data"]
        times = sum(data[k]["seconds"] for k in ("first", "second"))
        costs.append(
            row(arm, changes, f"{sum(data['buffers'].values()):,.2f}", f"{times:.2f}")
        )
        if arm != u.RESET:
            for budget, gold in zip((24, 768), targets, strict=True):
                for k, hits in values.items():
                    rows.append(
                        row(
                            arm,
                            budget,
                            k,
                            *broad.earlier.overlap(gold[k], reference[k], hits),
                        )
                    )
    return [
        "Students use 24 tokens per action on the two archived catalogs. A changed sequence includes any change in a call or verdict relative to Dual. The reset must match every original action. Gains and losses count the teacher's successful tasks relative to Dual.",
        "",
        "| File | Changed sequences /240 | Buffers MiB | Seconds |",
        "|---|---:|---:|---:|",
        *costs,
        "",
        "| File | Teacher budget | Task | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def comparison(teacher, parent, donor, result):
    complement = (teacher & donor) - parent
    return [
        *broad.earlier.overlap(teacher, parent, result),
        len(complement),
        len(complement & result),
    ]


def panel():
    study = h.f.dataset()
    qs = study[0][0]
    gold = h.f.teacher(study)

    def stable(result):
        return broad.stable(result[1], result[2], qs)

    baseline = stable(h.ref.checked(b.K, b.DUAL, study))[0]
    donor = stable(u.prior.checked(m.NEW, study))[0]
    rows, timing = [], []
    for arm in u.ARMS:
        if not u.marker(arm, u.PANEL).exists():
            continue
        data = u.checked(arm, study)
        hits, unmatched, games = stable(data)
        for k in gold:
            rows.append(
                row(arm, k, *comparison(gold[k], baseline[k], donor[k], hits[k]))
            )
        for order in p.ORDERS:
            timing.append(
                row(
                    arm,
                    order,
                    unmatched,
                    games,
                    f"{data[0]['bytes']:,}",
                    *broad.r.parallel.cost(data[2][order]),
                )
            )
    return [
        "The donor is edited Self. Donor only counts teacher successes it retained and Dual missed. Recovered counts how many of those the edited parent also retains. Gains and losses use Dual as the reference. Shuffling must preserve question paths and game actions. A disagreement excludes the whole pair or game.",
        "",
        "| File | Task | Solved | Teacher | Kept | Missing | Gained | Lost | Donor only | Recovered |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "| File | Order | Changed pairs | Changed games | Bytes | Buffers MiB | Seconds | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *timing,
        "",
    ]


def report(teachers):
    lines = [
        TITLE,
        "",
        "The [transfer test](ACTIVATIONS.md#can-a-single-direction-add-the-missing-logic-to-dual) copies two frozen vectors from the final adapter of edited Self to the least active slot in Dual. The projected control copies the vectors from the earlier projection into Self's output space. Removed leaves the slot silent. All comparisons use the existing development cases. The two students share a base model.",
        "",
    ]
    if not u.PLAN.exists():
        return lines + ["The three exports are pending.", ""]
    share = u.planned()["energy"][-1]
    lines.extend(
        [
            f"Dual's last direction accounted for {100 * share:.5f}% of the squared adapter response on the 672 calibration histories. All three exports preserve Dual's 3,245,718,528 parameters and file size.",
            "",
        ]
    )
    if u.FIRST.exists():
        lines.extend(openings(u.inspected()))
    if u.marker(m.NEW, u.TOOLS).exists():
        lines.extend(tools(teachers))
    if u.marker(m.NEW, u.PANEL).exists():
        lines.extend(panel())
    return lines
